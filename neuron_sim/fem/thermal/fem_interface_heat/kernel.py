"""Paired boundary quadrature and conservative two-mesh heat transfer on NKI."""

from collections import Counter, namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _release, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

FemInterfaceHeat = namedtuple('FemInterfaceHeat', (
    'point_temperature_a', 'point_temperature_b', 'effective_area', 'pair_heat',
    'nodal_heat_a', 'nodal_heat_b', 'temperature_a', 'temperature_b',
))
BINDING = Binding('fem_interface_heat', (
    'position_a', 'temperature_a', 'capacity_a', 'position_b', 'temperature_b', 'capacity_b',
    'resistance', 'dt', 'active',
), FemInterfaceHeat._fields)


def _reference_cross(left, right):
    return np.stack([left[..., head] * right[..., tail] - left[..., tail] * right[..., head]
                     for head, tail in ((1, 2), (2, 0), (0, 1))], axis=-1)


def _boundary(reference, tets):
    if reference.ndim != 2 or reference.shape[1] != 3 or not np.isfinite(reference).all():
        raise ValueError('expected finite reference (node, 3)')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tets (tet, 4)')
    if (tets < 0).any() or (tets >= len(reference)).any():
        raise IndexError('tetrahedron index out of bounds')
    ordered = tets.copy()
    ordered.sort(axis=1)
    vertices = reference[ordered]
    first, second, third = (vertices[:, 1:] - vertices[:, :1]).transpose(1, 0, 2)
    regular = np.flatnonzero((first * _reference_cross(second, third)).sum(axis=1) != 0)
    owners = {}
    for element in regular:
        nodes = ordered[element].tolist()
        for corner in range(4):
            key = tuple(nodes[:corner] + nodes[corner + 1:])
            owners[key] = None if key in owners else (element, nodes[corner])
    return [(key, owners[key]) for key in sorted(owners) if owners[key] is not None]


def _geometry(side):
    """Resolve reference face IDs, winding and local tet weights once, without a frame."""
    reference, points, face = side.reference, side.points, side.face
    if reference.dtype != np.float32 or points.dtype != np.float32:
        raise TypeError('expected float32 reference and points')
    boundary = _boundary(reference, side.tets)
    if face.ndim != 1 or face.dtype.kind not in 'iu' or points.shape != (len(face), 3):
        raise ValueError('expected integer face (pair,) and points (pair, 3)')
    if (face < 0).any() or (face >= len(boundary)).any():
        raise IndexError('boundary face out of bounds')
    triangles = np.array([boundary[index][0] for index in face], int).reshape(-1, 3)
    owner, opposite = np.array([boundary[index][1] for index in face], int).reshape(-1, 2).T
    start, middle, end = reference[triangles].transpose(1, 0, 2)
    inward = (_reference_cross(middle - start, end - start) * (reference[opposite] - start)).sum(axis=1) > 0
    triangles[inward] = triangles[inward, ::-1]
    nodes = side.tets[owner]
    vertices = reference[nodes]
    edges = vertices[:, 1:] - vertices[:, :1]
    normals = _reference_cross(edges[:, [1, 2, 0]], edges[:, [2, 0, 1]])
    determinant = (edges[:, 0] * normals[:, 0]).sum(axis=1)
    tol = 8 * np.finfo(np.float32).eps
    valid = (abs(determinant) > tol * abs(edges).max(axis=2).prod(axis=1)) & np.isfinite(points).all(axis=1)
    offset = points - vertices[:, 0]
    offset[~valid] = 0
    determinant[~valid] = 1
    tail = (normals * offset[:, None]).sum(axis=2) / determinant[:, None]
    weights = np.concatenate((1 - tail.sum(axis=1, keepdims=True), tail), axis=1)
    valid &= ((weights >= -tol) & (weights <= 1 + tol)).all(axis=1)
    weights = weights.clip(0, 1)
    weights /= weights.sum(axis=1, keepdims=True)
    off_face = nodes == opposite[:, None]
    valid &= weights[off_face] <= tol
    weights[off_face | ~valid[:, None]] = 0
    weights[valid] /= weights[valid].sum(axis=1, keepdims=True)
    if side.fraction is None:
        counts = Counter(face[valid].tolist())
        fraction = 1 / np.array([max(counts[index], 1) for index in face], np.float32)
    else:
        fraction = np.broadcast_to(np.asarray(side.fraction, np.float32), face.shape)
        if not ((fraction >= 0) & (fraction <= 1)).all():
            raise ValueError('expected face fractions in [0, 1]')
    return triangles, nodes, np.concatenate((weights, (fraction * valid)[:, None], valid[:, None]), axis=1)


def _sample(cx, position, temperature, geometry, coeff):
    triangles, nodes = geometry
    origin = gather_static(cx, position, triangles[:, 0].tolist())
    edges = []
    for column in (1, 2):
        edge = gather_static(cx, position, triangles[:, column].tolist())
        cx.issue('sub', edge, edge, origin)
        edges.append(edge)
    normal = emit_cross(cx, *edges)
    _release(cx, origin, *edges)
    square = emit_dot3(cx, normal, normal)
    cx.release(normal)
    collapsed = cx.binary('le', square, 0.)
    one = cx.binary('fill', square, 1.)
    safe = cx.select(collapsed, one, square)
    inverse = emit_rsqrt(cx, safe, seed=lambda ctx, value: ctx.binary('rsqrt_exact', value), steps=0)
    area = cx.binary('mul', square, inverse)
    _release(cx, collapsed, one, safe, square, inverse)
    cx.issue('scale', area, area, .5)
    cx.issue('mul', area, area, coeff.cols(4))
    base = gather_static(cx, temperature, triangles[:, 0].tolist())
    delta = cx.binary('fill', base, 0.)
    for column in range(4):
        term = gather_static(cx, temperature, nodes[:, column].tolist())
        cx.issue('sub', term, term, base)
        cx.issue('mul', term, term, coeff.cols(column))
        cx.issue('add', delta, delta, term)
        cx.release(term)
    cx.issue('add', delta, base, delta)
    point = cx.select(coeff.cols(5), delta, 0.)
    _release(cx, base, delta)
    return point, area


def _divide(cx, numerator, denominator):
    return emit_div(cx, numerator, denominator, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)


def _commit(cx, temperature, capacity, nodes, coeff, heat):
    nodal = cx.binary('fill', temperature, 0.)
    terms = cx.temp(len(nodes), 4)
    for column in range(4):
        cx.issue('mul', terms.cols(column), heat, coeff.cols(column))
    for pair, row in enumerate(nodes.tolist()):
        for column, node in enumerate(row):
            target = nodal.rows(node, 1)
            cx.issue('add', target, target, terms.rows(pair, 1).cols(column))
    cx.release(terms)
    magnitude = cx.binary('abs', nodal)
    unchanged = cx.binary('le', magnitude, 0.)
    zero = cx.binary('le', capacity, 0.)
    one = cx.binary('fill', capacity, 1.)
    safe = cx.select(zero, one, capacity)
    _release(cx, zero, one)
    updated = _divide(cx, nodal, safe)
    cx.issue('add', updated, temperature, updated)
    cx.issue('copy_if', updated, temperature, unchanged)
    _release(cx, magnitude, unchanged, safe)
    return nodal, updated


def emit(cx, inputs, geometry, constants):
    """Sample both beginning-of-step fields before either mesh is updated."""
    pos_a, temp_a, cap_a, pos_b, temp_b, cap_b, resistance, dt, active = inputs
    point_a, area_a = _sample(cx, pos_a, temp_a, geometry[0], constants[0])
    point_b, area_b = _sample(cx, pos_b, temp_b, geometry[1], constants[1])
    larger = cx.binary('greater', area_a, area_b)
    cx.issue('copy_if', area_a, area_b, larger)
    area = cx.select(active, area_a, 0.)
    _release(cx, area_a, area_b, larger)
    jump = cx.binary('sub', point_a, point_b)
    numerator = cx.binary('mul_rows', area, dt)
    cx.issue('mul', numerator, numerator, jump)
    heat = _divide(cx, numerator, resistance)
    _release(cx, jump, numerator)
    outgoing = cx.binary('neg', heat)
    nodal_a, updated_a = _commit(cx, temp_a, cap_a, geometry[0][1], constants[0], outgoing)
    cx.release(outgoing)
    nodal_b, updated_b = _commit(cx, temp_b, cap_b, geometry[1][1], constants[1], heat)
    return FemInterfaceHeat(point_a, point_b, area, heat, nodal_a, nodal_b, updated_a, updated_b)


class HeatKernel(Kernel):
    def frame(self, side_a, side_b, resistance, dt, *, active=True):
        nenv = len(side_a.temperature)
        data = SimpleNamespace(nenv=nenv)
        for offset, side in ((0, side_a), (3, side_b)):
            shape = (nenv, self.shapes[offset][2])
            if side.position.shape != (*shape, 3) or side.temperature.shape != shape:
                raise ValueError('expected matching position and temperature fields')
            if side.position.dtype != np.float32 or side.temperature.dtype != np.float32:
                raise TypeError('expected float32 position and temperature')
            capacity = np.broadcast_to(np.asarray(side.capacity, np.float32), shape)
            if not np.isfinite(side.position).all() or not np.isfinite(side.temperature).all():
                raise ValueError('expected finite position and temperature')
            if not (np.isfinite(capacity) & (capacity >= 0)).all():
                raise ValueError('expected finite nonnegative capacity')
            for index, value in enumerate((side.position, side.temperature, capacity)):
                setattr(data, self.reads[offset + index], value)
        shape = (nenv, self.shapes[6][2])
        data.active = np.broadcast_to(active, shape)
        if data.active.dtype != np.bool_:
            raise TypeError('expected boolean active')
        data.resistance = np.broadcast_to(np.asarray(resistance, np.float32), shape)
        data.dt = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
        if not (data.resistance > 0).all() or not (np.isfinite(data.dt) & (data.dt >= 0)).all():
            raise ValueError('expected positive resistance and finite nonnegative dt')
        return data

    def run(self, side_a, side_b, resistance, dt, *, active=True):
        """Reuse the built reference meshes, bindings and fractions across frames."""
        data = self.frame(side_a, side_b, resistance, dt, active=active)
        result = FemInterfaceHeat(*(np.empty_like(field) for field in (
            *([data.resistance] * 4), data.temperature_a, data.temperature_b, data.temperature_a, data.temperature_b,
        )))
        if not data.resistance.size:
            result.nodal_heat_a.fill(0)
            result.nodal_heat_b.fill(0)
            result.temperature_a[:] = data.temperature_a
            result.temperature_b[:] = data.temperature_b
            return result
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            for target, values in zip(result, self.simulate_batch(*args), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = values.reshape(width, -1)[:len(chunk)]
        for capacity, heat in ((data.capacity_a, result.nodal_heat_a), (data.capacity_b, result.nodal_heat_b)):
            if ((capacity == 0) & (heat != 0)).any():
                raise ValueError('expected positive nodal capacity wherever heat is exchanged')
        return result


def build(side_a, side_b, G=1):
    """Specialize solely to the two reference meshes and their paired material points."""
    geometry = [_geometry(side) for side in (side_a, side_b)]
    pairs = len(side_a.face)
    if pairs != len(side_b.face):
        raise ValueError('expected matching pair counts')
    cx = Context(G)
    inputs = []
    for side in (side_a, side_b):
        inputs.extend(cx.temp(len(side.reference), width) for width in (3, 1, 1))
    inputs.extend((cx.temp(pairs, 1), cx.temp(1, 1), cx.temp(pairs, 1, nl.int32)))
    constants = [cx.temp(pairs, 6) for side in geometry]
    values = tuple(np.broadcast_to(item[2], cx.shapes[tile.slot]).copy()
                   for item, tile in zip(geometry, constants, strict=True))
    outputs = tuple(tile.slot for tile in emit(cx, inputs, [item[:2] for item in geometry], constants))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(constants) + len(outputs)

    @nki.jit
    def kernel(position_a, temperature_a, capacity_a, position_b, temperature_b, capacity_b, resistance, dt, active):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        fields = (position_a, temperature_a, capacity_a, position_b, temperature_b, capacity_b, resistance, dt, active)
        for index, field in enumerate(fields):
            nisa.dma_copy(dst=slots[index], src=field)
        for index, value in enumerate(values):
            nisa.dma_copy(dst=slots[len(fields) + index], src=_conv.shared_constant(value))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return HeatKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                      kernel, shapes[:len(inputs)], (np.float32,) * 8 + (np.int32,))


def fem_interface_heat(side_a, side_b, resistance, dt, *, active=True, G=1):
    return build(side_a, side_b, G).run(side_a, side_b, resistance, dt, active=active)
