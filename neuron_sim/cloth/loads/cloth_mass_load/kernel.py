"""Lumped mass and applied loads on a static triangle mesh."""

from functools import lru_cache
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, _scale
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _edges, _norm
from neuron_sim.types import Binding


class ClothMassLoad(NamedTuple):
    mass: np.ndarray
    inv_mass: np.ndarray
    body_force: np.ndarray
    face_force: np.ndarray
    fixed_load: np.ndarray


BINDING = Binding('cloth_mass_load', ('reference', 'current', 'density', 'fixed', 'acceleration', 'traction'),
                  ClothMassLoad._fields)


def _geometry(cx, positions, faces):
    triangles = cx.temp(len(faces), 9)
    for row, face in enumerate(faces):
        for corner, vertex in enumerate(face):
            cx.issue('copy', triangles.rows(row, 1).cols(3 * corner, 3), positions.rows(vertex, 1))
    edges = _edges(cx, triangles)
    cx.release(triangles)
    return edges


def _shares(cx, faces, reference, current, density, traction):
    first, second, reference_area = _geometry(cx, reference, faces)
    threshold = _norm(cx, first)
    length = _norm(cx, second)
    _release(cx, first, second)
    cx.issue('scale', threshold, threshold, float(np.finfo(np.float32).eps))
    cx.issue('mul', threshold, threshold, length)
    valid = cx.binary('greater', reference_area, threshold)
    _release(cx, threshold, length)
    cx.issue('scale', reference_area, reference_area, 0.5)
    cx.issue('mul', reference_area, reference_area, density)
    cx.issue('scale', reference_area, reference_area, 1 / 3)
    mass = cx.select(valid, reference_area, 0.)
    cx.release(reference_area)

    first, second, current_area = _geometry(cx, current, faces)
    _release(cx, first, second)
    cx.issue('scale', current_area, current_area, 1 / 6)
    area = cx.select(valid, current_area, 0.)
    force = _scale(cx, area, traction)
    _release(cx, current_area, valid, area)
    return mass, force


def emit(cx, faces, reference, current, density, fixed, acceleration, traction):
    """Borrow resident fields and accumulate in face order, including repeated indices."""
    mass = cx.temp(reference.shape[0], 1)
    force = cx.temp(*reference.shape)
    cx.issue('fill', mass, mass, 0.)
    cx.issue('fill', force, force, 0.)
    if len(faces):
        share, load = _shares(cx, faces, reference, current, density, traction)
        for row, face in enumerate(faces):
            for vertex in face:
                for target, source in ((mass, share), (force, load)):
                    node = target.rows(vertex, 1)
                    cx.issue('add', node, node, source.rows(row, 1))
        _release(cx, share, load)

    zero = cx.binary('fill', mass, 0.)
    active = cx.binary('greater', mass, zero)
    cx.issue('copy_if', active, zero, fixed)
    inverse = emit_recip_or(cx, mass, active, 0.)
    _release(cx, zero, active)
    body = cx.temp(*reference.shape)
    fixed_load = cx.binary('fill', force, 0.)
    for axis in range(3):
        cx.issue('mul_rows', body.cols(axis), mass, acceleration.cols(axis))
        total = cx.binary('add', body.cols(axis), force.cols(axis))
        cx.issue('copy_if', fixed_load.cols(axis), total, fixed)
        cx.release(total)
    return ClothMassLoad(mass, inverse, body, force, fixed_load)


# Face and vertex blocks of a mesh that does not fit one partition whole (``_build_blocks``), tried in order.
_BLOCKS = (512, 256, 128, 64)


def _emit_blocks(cx, faces, nvertex, chunk, inputs):
    """``emit`` a block at a time, for a mesh too large for one partition. Same values, same order.

    ``inputs`` are the kernel inputs: the reference and current positions, density, fixed flags and traction as
    tables in HBM (``cloth_batch_state.Table``), the acceleration as a tile. Each block of ``chunk`` faces reads
    only the rows of the positions its corners name (one window per block) and its own density and traction rows,
    and adds its shares onto the node mass and force in face order, as ``emit`` does: the blocks do not overlap.
    The node outputs are then made ``chunk`` vertices at a time and written to HBM. Returns the five outputs, in
    binding order, as kernel outputs in HBM."""
    from neuron_sim.cloth.core.cloth_batch_state import kernel as batch

    reference, current, density, fixed, acceleration, traction = inputs
    mass = cx.temp(nvertex, 1)
    force = cx.temp(nvertex, 3)
    cx.issue('fill', mass, mass, 0.)
    cx.issue('fill', force, force, 0.)
    faces = np.asarray(faces, int).reshape(-1, 3)
    for start in range(0, len(faces), chunk):
        block = faces[start:start + chunk]
        low, high = int(block.min()), int(block.max()) + 1
        borrowed = set(range(len(cx.shapes))) - cx.free
        windows = [batch._load(cx, table, low, high - low) for table in (reference, current)]
        rows = [batch._load(cx, table, start, len(block)) for table in (density, traction)]
        share, load = _shares(cx, (block - low).tolist(), windows[0], windows[1], *rows)
        for row, face in enumerate(block.tolist()):
            for vertex in face:
                for target, source in ((mass, share), (force, load)):
                    node = target.rows(vertex, 1)
                    cx.issue('add', node, node, source.rows(row, 1))
        batch._release_except(cx, borrowed, mass, force)
    names = ClothMassLoad._fields
    outputs = {name: batch._output(cx, nvertex, 1 if name in ('mass', 'inv_mass') else 3) for name in names}
    for start, count in batch._chunks(nvertex, chunk):
        borrowed = set(range(len(cx.shapes))) - cx.free
        part, load = mass.rows(start, count), force.rows(start, count)
        flags = batch._load(cx, fixed, start, count)
        zero = cx.binary('fill', part, 0.)
        active = cx.binary('greater', part, zero)
        cx.issue('copy_if', active, zero, flags)
        inverse = emit_recip_or(cx, part, active, 0.)
        body = cx.temp(count, 3)
        fixed_load = cx.binary('fill', load, 0.)
        for axis in range(3):
            cx.issue('mul_rows', body.cols(axis), part, acceleration.cols(axis))
            total = cx.binary('add', body.cols(axis), load.cols(axis))
            cx.issue('copy_if', fixed_load.cols(axis), total, flags)
            cx.release(total)
        for name, tile in zip(names, (part, inverse, body, load, fixed_load), strict=True):
            batch._store(cx, outputs[name], start, tile)
        batch._release_except(cx, borrowed, mass, force)
    return tuple(outputs.values())


def _build_blocks(G, faces, nvertex, chunk):
    """The kernel of ``_emit_blocks``, with ``chunk`` faces (and vertices) a block."""
    from neuron_sim.cloth.core.cloth_batch_state import kernel as batch

    if G != 1:
        raise CapacityError(f'{nvertex} cloth vertices do not fit one partition with G={G}')
    cx = Context(1)
    rows = len(faces)
    shapes = ((nvertex, 3), (nvertex, 3), (rows, 1), (nvertex, 1), (1, 3), (rows, 3))
    inputs = []
    for index, (name, shape) in enumerate(zip(BINDING.reads, shapes, strict=True)):
        source = batch._hbm(cx, ('input', index))
        inputs.append(batch.Table(source, 0, *shape, integer=name == 'fixed'))
    inputs[4] = batch._load(cx, inputs[4])
    tables = _emit_blocks(cx, faces, nvertex, chunk, inputs)
    entries, ops = tuple(cx.hbm), tuple(cx.ops)
    slot_shapes, dtypes = tuple(cx.shapes), tuple(cx.dtypes)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'cloth_mass_load: {cx.slot_bytes} bytes per partition exceed {CAPACITY}')

    @nki.jit
    def kernel(reference, current, density, fixed, acceleration, traction):
        tensors = batch._hbm_tensors(entries, (reference, current, density, fixed, acceleration, traction))
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(slot_shapes)]
        batch._execute_ops(slots, ops, tensors)
        return tuple(tensors[table.source] for table in tables)

    types = tuple(np.int32 if name == 'fixed' else np.float32 for name in BINDING.reads)
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, 1, cx.instructions, cx.slot_bytes, kernel,
                  tuple((128, 1, *shape) for shape in shapes), input_dtypes=types)


def build(m=None, G=1, *, faces, nvertex):
    """The kernel of one static mesh: whole in one partition when it fits, else a block of faces and vertices at
    a time (``_emit_blocks``, the same values) with the largest block of ``_BLOCKS`` that fits."""
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if faces.size and (faces.min() < 0 or faces.max() >= nvertex):
        raise IndexError('face vertex out of bounds')
    if m is not None:
        key = (__name__, G, nvertex, tuple(map(tuple, faces.tolist())))
        return m.cache(key, lambda: build(G=G, faces=faces, nvertex=nvertex))
    try:
        return _build_whole(G, faces, nvertex)
    except CapacityError as error:
        if not len(faces):
            raise
        failure = error
    for chunk in _BLOCKS:
        try:
            return _build_blocks(G, faces, nvertex, chunk)
        except CapacityError as error:
            failure = error
    raise CapacityError(f'{failure} ({_BLOCKS[-1]} faces at a time, the fewest cloth_mass_load tries)') from failure


def _build_whole(G, faces, nvertex):
    cx = Context(G)
    rows = max(1, len(faces))
    inputs = (cx.temp(nvertex, 3), cx.temp(nvertex, 3), cx.temp(rows, 1), cx.temp(nvertex, 1, nl.int32),
              cx.temp(1, 3), cx.temp(rows, 3))
    indices = tuple(tile.slot for tile in emit(cx, faces.tolist(), *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(indices)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'cloth_mass_load: {cx.slot_bytes} bytes per partition exceed {CAPACITY}')

    @nki.jit
    def kernel(reference, current, density, fixed, acceleration, traction):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((reference, current, density, fixed, acceleration, traction)):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    types = tuple(np.int32 if name == 'fixed' else np.float32 for name in BINDING.reads)
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:len(inputs)], input_dtypes=types)


@lru_cache(maxsize=32)
def _built(G, nvertex, shape, dtype, data):
    """``build`` of one mesh, made once: the cloth weight term launches this operator every step, and a kernel
    built anew is a new kernel function, which the device compiled again on every call (about 5.7 s a step for an
    11 x 11 sheet on a chip). The same kernel object gives the same program and the same bits."""
    return build(G=G, faces=np.frombuffer(data, dtype).reshape(shape), nvertex=nvertex)


def cloth_mass_load(reference, current, faces, density, fixed, acceleration, traction, *, G=1):
    """Simulate float32 (environment, vertex, xyz) positions and broadcast loads."""
    if current.ndim != 3 or current.shape[-1] != 3 or reference.shape not in (current.shape, current.shape[1:]):
        raise ValueError('expected matching vertex positions')
    if reference.dtype != np.float32 or current.dtype != np.float32:
        raise TypeError('expected float32 vertices')
    nenv, nvertex = current.shape[:2]
    faces = np.ascontiguousarray(faces)
    program = _built(G, nvertex, faces.shape, faces.dtype.str, faces.tobytes())
    fixed = np.broadcast_to(fixed, (nenv, nvertex))
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed flags')
    density = np.broadcast_to(np.asarray(density, np.float32), (nenv, len(faces)))
    if (density < 0).any():
        raise ValueError('expected nonnegative area density')
    traction = np.broadcast_to(traction, (nenv, len(faces), 3))
    if not len(faces):
        density = np.zeros((nenv, 1), np.float32)
        traction = np.zeros((nenv, 1, 3), np.float32)
    data = SimpleNamespace(nenv=nenv, reference=np.broadcast_to(reference, current.shape), current=current,
                           density=density, fixed=fixed, acceleration=np.broadcast_to(acceleration, (nenv, 3)),
                           traction=traction)
    outputs = ClothMassLoad(*(np.empty(shape, np.float32) for shape in (current.shape[:2],) * 2 + (current.shape,) * 3))
    if nvertex:
        for batch, args in enumerate(program.batches(data)):
            start = batch * 128 * G
            for target, tile in zip(outputs, program.simulate_batch(*args), strict=True):
                chunk = target[start:start + 128 * G]
                chunk[:] = tile.reshape(128 * G, *target.shape[1:])[:len(chunk)]
    return outputs
