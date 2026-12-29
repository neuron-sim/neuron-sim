"""Resident tensile plasticity and force assembly on a static UV mesh."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _products, _release
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.cloth.core.surface_tangent_green_strain import emit as emit_strain
from neuron_sim.types import Binding


class ClothPlasticMetric(NamedTuple):
    strain: np.ndarray
    plastic_stretch: np.ndarray
    elastic_strain: np.ndarray
    stress: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    valid: np.ndarray


BINDING = Binding('cloth_plastic_metric', ('current', 'warp', 'weft', 'shear', 'warp_yield', 'weft_yield',
                                           'plastic_stretch', 'enabled'), ClothPlasticMetric._fields)


def _corners(reference, faces, vertices):
    if reference.dtype != np.float32:
        raise TypeError('expected float32 UVs')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if any(not 0 <= index < vertices for index in faces.flat):
        raise IndexError('face vertex out of bounds')
    if reference.shape == (vertices, 2):
        reference = reference[faces]
    if reference.shape != (len(faces), 3, 2):
        raise ValueError('expected material coordinates per vertex or face corner')
    return reference.reshape(len(faces), 6)


def _geometry(cx, reference):
    rows = reference.shape[0]
    edges = []
    for offset in (2, 4):
        edge = cx.temp(rows, 3)
        cx.issue('sub', edge.cols(0, 2), reference.cols(offset, 2), reference.cols(0, 2))
        cx.issue('fill', edge.cols(2), edge.cols(2), 0.)
        edges.append(edge)
    first, second = edges
    det = cx.binary('mul', first.cols(0), second.cols(1))
    cross = cx.binary('mul', first.cols(1), second.cols(0))
    cx.issue('sub', det, det, cross)
    cx.release(cross)
    area = cx.binary('abs', det)
    threshold, length = _norm(cx, first), _norm(cx, second)
    cx.issue('mul', threshold, threshold, length)
    cx.issue('scale', threshold, threshold, float(np.finfo(np.float32).eps))
    valid = cx.binary('greater', area, threshold)
    _release(cx, threshold, length)
    reciprocal = emit_recip_or(cx, det, valid, 0.)
    geometry = cx.temp(rows, 5)
    for index, component in enumerate((second.cols(1), second.cols(0), first.cols(1), first.cols(0))):
        target = geometry.cols(index)
        cx.issue('mul', target, component, reciprocal)
        if index in (1, 2):
            cx.issue('neg', target, target)
    cx.issue('scale', geometry.cols(4), area, -0.5)
    _release(cx, first, second, det, area, reciprocal)
    return geometry, valid


def _flow(cx, gradient, limits, history, enabled, valid):
    square = cx.temp(*history.shape)
    _products(cx, square, ((gradient.cols(col, 2), gradient.cols(col, 2)) for col in (0, 2, 4)))
    denom = cx.binary('scale', limits, 2.)
    cx.issue('offset', denom, denom, 1.)
    inverse = emit_recip(cx, denom)
    cx.issue('mul', square, square, inverse)
    _release(cx, denom, inverse)
    positive = cx.binary('ge', square, 1.)
    safe = cx.select(positive, square, 1.)
    factor = emit_rsqrt(cx, safe)
    cx.issue('mul', square, square, factor)
    _release(cx, positive, safe, factor)
    grow = cx.binary('greater', square, history)
    active = cx.binary('mul', valid, enabled)
    for axis in range(2):
        cx.issue('mul', grow.cols(axis), grow.cols(axis), active)
    updated = cx.select(grow, square, history)
    _release(cx, active, grow, square)
    return updated


def emit(cx, faces, reference, current, warp, weft, shear, warp_yield, weft_yield, history, enabled):
    """Borrow resident fields; return seven owned tiles in Binding order."""
    rows = len(faces)
    geometry, valid = _geometry(cx, reference)
    corners = []
    for indices in faces.T:
        vertex = gather_static(cx, current, indices)
        masked = cx.binary('fill', vertex, 0.)
        for coord in range(3):
            cx.issue('copy_if', masked.cols(coord), vertex.cols(coord), valid)
        cx.release(vertex)
        corners.append(masked)
    origin, first, second = corners
    for edge in (first, second):
        cx.issue('sub', edge, edge, origin)
    cx.release(origin)
    gradient = cx.temp(rows, 6)
    for coord in range(3):
        for axis in range(2):
            _products(cx, gradient.cols(2 * coord + axis), ((first.cols(coord), geometry.cols(axis)),
                                                           (second.cols(coord), geometry.cols(2 + axis))))
    _release(cx, first, second)
    strain = emit_strain(cx, gradient, valid)
    limits = cx.temp(rows, 2)
    cx.issue('copy', limits.cols(0), warp_yield)
    cx.issue('copy', limits.cols(1), weft_yield)
    updated = _flow(cx, gradient, limits, history, enabled, valid)
    cx.release(limits)
    inverse = emit_recip(cx, updated)
    for col in (0, 2, 4):
        pair = gradient.cols(col, 2)
        cx.issue('mul', pair, pair, inverse)
    elastic = emit_strain(cx, gradient, valid)
    stress = cx.temp(rows, 4)
    cx.issue('mul', stress.cols(0), elastic.cols(0), warp)
    cx.issue('mul', stress.cols(3), elastic.cols(3), weft)
    cx.issue('mul', stress.cols(1), elastic.cols(1), shear)
    cx.issue('scale', stress.cols(1), stress.cols(1), 2.)
    cx.issue('copy', stress.cols(2), stress.cols(1))

    forces = cx.temp(rows, 9)
    piola = cx.temp(rows, 2)
    for coord in range(3):
        for axis in range(2):
            _products(cx, piola.cols(axis), ((gradient.cols(2 * coord + inner), stress.cols(2 * inner + axis))
                                              for inner in range(2)))
        cx.issue('mul', piola, piola, inverse)
        for edge in range(2):
            target = forces.cols(3 + 3 * edge + coord)
            _products(cx, target, ((geometry.cols(2 * edge + axis), piola.cols(axis)) for axis in range(2)))
            cx.issue('mul', target, target, geometry.cols(4))
    _release(cx, gradient, inverse, piola, geometry)
    cx.issue('add', forces.cols(0, 3), forces.cols(3, 3), forces.cols(6, 3))
    cx.issue('neg', forces.cols(0, 3), forces.cols(0, 3))
    nodes = cx.binary('fill', current, 0.)
    for corner, indices in enumerate(faces.T):
        scatter_add_static(cx, nodes, indices, forces.cols(3 * corner, 3))
    return strain, updated, elastic, stress, forces, nodes, valid


def build(m=None, G=1, *, reference, faces, vertices):
    table = _corners(reference, faces, vertices)
    if m is not None:
        key = (__name__, G, vertices, tuple(map(tuple, faces)), table.tobytes())
        return m.cache(key, lambda: build(G=G, reference=reference, faces=faces, vertices=vertices))
    cx = Context(G)
    fields = [cx.temp(vertices, 3)] + [cx.temp(len(faces), width) for width in (1, 1, 1, 1, 1, 2, 1)]
    corners = cx.temp(len(faces), 6)
    values = np.broadcast_to(table, cx.shapes[corners.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, faces, corners, *fields))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(fields) + 1 + len(outputs)

    @nki.jit
    def kernel(current, warp, weft, shear, warp_yield, weft_yield, plastic_stretch, enabled):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((current, warp, weft, shear, warp_yield, weft_yield, plastic_stretch, enabled)):
            nisa.dma_copy(dst=slots[index], src=field)
        nisa.dma_copy(dst=slots[8], src=_conv.shared_constant(values))
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(fields)])


def cloth_plastic_metric(reference, current, faces, warp, weft, shear, warp_yield, weft_yield,
                         plastic_stretch=1, enabled=True, *, G=1):
    """Simulate one float32 step, retaining the caller's previous history."""
    if current.ndim != 3 or current.shape[-1] != 3:
        raise ValueError('expected positions (env, vertex, 3)')
    if current.dtype != np.float32:
        raise TypeError('expected float32 positions')
    nenv, vertices = current.shape[:2]
    shape = (nenv, len(faces))
    enabled = np.broadcast_to(enabled, shape)
    if enabled.dtype != np.bool_:
        raise TypeError('expected boolean plasticity switch')
    data = SimpleNamespace(nenv=nenv, current=current, enabled=enabled)
    materials = warp, weft, shear, warp_yield, weft_yield, plastic_stretch
    for name, value in zip(BINDING.reads[1:7], materials, strict=True):
        history = name == 'plastic_stretch'
        field = np.broadcast_to(np.asarray(value, np.float32), (*shape, 2) if history else shape)
        if not (np.isfinite(field) & (field >= int(history))).all():
            raise ValueError('expected finite nonnegative material and permanent ratios >= 1')
        setattr(data, name, field)
    matrix = (*shape, 2, 2)
    sizes = (matrix, (*shape, 2), matrix, matrix, (*shape, 3, 3), current.shape)
    result = ClothPlasticMetric(*(np.zeros(size, np.float32) for size in sizes), np.empty(shape, bool))
    if not len(faces):
        _corners(reference, faces, vertices)
        return result
    program = build(G=G, reference=reference, faces=faces, vertices=vertices)
    for batch, args in enumerate(program.batches(data)):
        start = batch * 128 * G
        for dest, raw in zip(result, program.simulate_batch(*args), strict=True):
            chunk = dest[start:start + 128 * G]
            chunk[:] = raw.reshape(128 * G, *dest.shape[1:])[:len(chunk)]
    return result
