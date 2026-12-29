"""Tetrahedral mass and consistent body loads on a static reference mesh."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import _release, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('fem_mass_load', ('density', 'acceleration', 'valid', 'fixed'),
                  ('volume', 'element_mass', 'nodal_mass', 'inv_mass', 'element_load', 'nodal_load',
                   'element_valid', 'bad_env'))


def _volume(cx, vertices, count):
    base = vertices.rows(0, count)
    first, second, third = [cx.binary('sub', vertices.rows(corner * count, count), base) for corner in (1, 2, 3)]
    normal = emit_cross(cx, second, third)
    _release(cx, second, third)
    signed = emit_dot3(cx, first, normal)
    _release(cx, first, normal)
    volume = cx.binary('abs', signed)
    cx.release(signed)
    cx.issue('scale', volume, volume, 1. / 6.)
    return volume


def _fold_rows(cx, column, op):
    """Combine the rows of a one-column tile into its first row by halving; return that row.

    Each step combines the first half with the last half, so an (r, 1) tile takes ceil(log2 r)
    instructions, not r. Used on 0/1 flags and small integer counts only, where 'mul' and 'add' are
    exact in any order: the result has the same bits as a row-by-row loop.
    """
    length = column.shape[0]
    while length > 1:
        half = length // 2
        head = column.rows(0, half)
        cx.issue(op, head, head, column.rows(length - half, half))
        length -= half
    return column.rows(0, 1)


def _bad_env(cx, fields):
    """1 when any field holds a NaN or an infinity, else 0.

    Allocates and releases the same tiles as the row loop it replaces, so the live peak is unchanged;
    the rows of each field fold by halving (ceil(log2 rows) instructions instead of rows).
    """
    healthy = cx.temp(1, 1)
    cx.issue('fill', healthy, healthy, 1.)
    for field in fields:
        magnitude = cx.binary('abs', field)
        finite = cx.binary('lt', magnitude, float('inf'))
        cx.release(magnitude)
        rows = cx.temp(field.shape[0], 1)
        cx.issue('min_cols', rows, finite)
        cx.release(finite)
        cx.issue('mul', healthy, healthy, _fold_rows(cx, rows, 'mul'))
        cx.release(rows)
    bad = cx.temp(1, 1, nl.int32)
    cx.issue('lt', bad, healthy, 1.)
    cx.release(healthy)
    return bad


def emit(cx, tets, vertices, density, acceleration, valid, fixed, *, done=None, diagnostics=True):
    """Borrow corner-major reference coordinates and dynamic inputs; return resident outputs.

    done, when given, is called with vertices, density and acceleration as soon as each is read for the
    last time, so the caller may release them. diagnostics=False skips the element_valid and bad_env
    tiles and returns None in their places. Neither option changes an operation on the six outputs.
    """
    count = len(tets)
    volume = _volume(cx, vertices, count)
    if done is not None:
        done(vertices)
    zero = cx.binary('fill', volume, 0.)
    positive = cx.binary('greater', volume, zero)
    active = cx.select(valid, positive, 0.)
    cx.release(positive)
    bits = None
    if diagnostics:
        bits = cx.temp(count, 1, nl.int32)
        cx.issue('copy', bits, active)
    mass = cx.select(active, density, 0.)
    if done is not None:
        done(density)
    cx.issue('mul', mass, mass, volume)
    quarter = cx.binary('scale', mass, .25)
    local = [conv.gather_static(cx, acceleration, indices) for indices in tets.T]
    if done is not None:
        done(acceleration)
    inactive = cx.binary('lt', active, 1.)
    for corner in local:
        for axis in range(3):
            cx.issue('copy_if', corner.cols(axis), zero, inactive)
    _release(cx, inactive, active, zero)
    total = cx.binary('add', local[0], local[1])
    for corner in local[2:]:
        cx.issue('add', total, total, corner)
    for corner in local:
        cx.issue('add', corner, total, corner)
        cx.issue('scale', corner, corner, .2)
        for axis in range(3):
            component = corner.cols(axis)
            cx.issue('mul', component, component, quarter)
    cx.release(total)
    load = cx.temp(4 * count, 3)
    nodal_mass = cx.temp(*fixed.shape)
    nodal_load = cx.temp(*acceleration.shape)
    for field in (nodal_mass, nodal_load):
        cx.issue('fill', field, field, 0.)
    for elem, nodes in enumerate(tets.tolist()):
        for corner, node in enumerate(nodes):
            target = nodal_mass.rows(node, 1)
            cx.issue('add', target, target, quarter.rows(elem, 1))
            cx.issue('copy', load.rows(4 * elem + corner, 1), local[corner].rows(elem, 1))
    _release(cx, *local, quarter)
    conv.scatter_add_static(cx, nodal_load, tets.ravel(), load)
    zero = cx.binary('fill', nodal_mass, 0.)
    movable = cx.binary('greater', nodal_mass, zero)
    cx.issue('copy_if', movable, zero, fixed)
    inverse = emit_recip_or(cx, nodal_mass, movable, 0.)
    _release(cx, zero, movable)
    outputs = volume, mass, nodal_mass, inverse, load, nodal_load
    return *outputs, bits, _bad_env(cx, outputs) if diagnostics else None


class MassLoadKernel(conv.Kernel):
    def bind(self, density, acceleration, valid, fixed):
        if acceleration.ndim != 3 or acceleration.shape[1:] != self.shapes[1][2:]:
            raise ValueError('expected acceleration (env, node, 3)')
        if acceleration.dtype != np.float32:
            raise TypeError('expected float32 acceleration')
        shape = (len(acceleration), self.shapes[0][2])
        valid = np.broadcast_to(valid, shape)
        fixed = np.broadcast_to(fixed, acceleration.shape[:2])
        if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
            raise TypeError('expected boolean valid and fixed masks')
        density = np.broadcast_to(np.asarray(density, np.float32), shape)
        if (density[valid] < 0).any() or not np.isfinite(density[valid]).all():
            raise ValueError('expected finite nonnegative active density')
        return SimpleNamespace(nenv=len(acceleration), density=density, acceleration=acceleration,
                               valid=valid, fixed=fixed)

    def run(self, density, acceleration, valid, fixed):
        """Simulate and unpack the six physical quantities in reference order."""
        data = self.bind(density, acceleration, valid, fixed)
        count, nodes = data.valid.shape[1], data.fixed.shape[1]
        shapes = ((count,), (nodes,), (nodes,), (count, 4, 3), (nodes, 3))
        result = [np.empty((data.nenv, *shape), np.float32) for shape in shapes]
        if not data.nenv:
            data = self.bind(0., np.zeros((1, nodes, 3), np.float32), False, False)
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            volumes, *fields, bits, _ = self.simulate_batch(*args)
            volume = volumes[0, 0, :, 0].copy()
            if not np.isfinite(volume).all() or not np.array_equal(bits, args[2]):
                raise ValueError('zero active or non-finite reference volume')
            for target, field in zip(result, fields, strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = field.reshape(width, *target.shape[1:])[:len(chunk)]
        return volume, *result


def build(reference, tets, G=1):
    """Bind only static topology and coordinates. Masks are int32 physical ports."""
    if reference.ndim != 2 or reference.shape[1] != 3 or reference.dtype != np.float32:
        raise ValueError('expected float32 reference (node, 3)')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu' or not len(tets):
        raise ValueError('expected nonempty integer tetrahedron indices (tet, 4)')
    if (tets < 0).any() or (tets >= len(reference)).any():
        raise IndexError('tetrahedron node index out of bounds')
    cx = conv.Context(G)
    inputs = (cx.temp(len(tets), 1), cx.temp(len(reference), 3),
              cx.temp(len(tets), 1, nl.int32), cx.temp(len(reference), 1, nl.int32))
    vertices = cx.temp(4 * len(tets), 3)
    coordinates = np.broadcast_to(reference[tets.T.ravel()], cx.shapes[vertices.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets, vertices, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(density, acceleration, valid, fixed):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((density, acceleration, valid, fixed, conv.shared_constant(coordinates))):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return MassLoadKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                          kernel, shapes[:len(inputs)], (np.float32, np.float32, np.int32, np.int32))
