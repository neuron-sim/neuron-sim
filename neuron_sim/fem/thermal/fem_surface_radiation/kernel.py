"""Radiation on the exterior of a static tetrahedral topology with moving vertices."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _release, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class FemSurfaceRadiation(NamedTuple):
    invalid_tets: np.ndarray
    faces: np.ndarray
    area: np.ndarray
    nodal_capacity: np.ndarray
    face_heat: np.ndarray
    nodal_heat: np.ndarray
    fixed_heat: np.ndarray
    environment_heat: np.ndarray
    boundary_heat: np.ndarray
    temperature: np.ndarray


BINDING = Binding('fem_surface_radiation',
                  ('current', 'heat_capacity', 'temperature', 'dt', 'emissivity', 'ambient', 'fixed', 'valid'),
                  FemSurfaceRadiation._fields[2:])


def _triple(first, second, third):
    return sum(first[axis] * (second[head] * third[tail] - second[tail] * third[head])
               for axis, head, tail in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))


def _topology(reference, tets):
    if reference.ndim != 2 or reference.shape[1] != 3 or not np.isfinite(reference).all():
        raise ValueError('expected finite reference (node, 3)')
    if reference.dtype != np.float32:
        raise TypeError('expected float32 reference')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tets (tet, 4)')
    if (tets < 0).any() or (tets >= len(reference)).any():
        raise IndexError('tetrahedron node index out of bounds')
    nodes = np.asarray([sorted(row) for row in tets], dtype=tets.dtype).reshape(-1, 4)
    volume = np.zeros(len(nodes), np.float32)
    owners = {}
    for index, tet in enumerate(nodes.tolist()):
        if len(set(tet)) < 4:
            continue
        start, second, third, fourth = reference[tet]
        volume[index] = abs(_triple(second - start, third - start, fourth - start))
        if volume[index] == 0:
            continue
        for corner, opposite in enumerate(tet):
            key = tuple(tet[:corner] + tet[corner + 1:])
            owners[key] = opposite if key not in owners else None
    exterior = []
    for key, opposite in sorted(owners.items()):
        if opposite is not None:
            start, middle, end = reference[list(key)]
            inward = _triple(reference[opposite] - start, middle - start, end - start) > 0
            exterior.append(key[::-1] if inward else key)
    return nodes, volume == 0, volume / 6, np.asarray(exterior, dtype=tets.dtype).reshape(-1, 3)


def _area(cx, current, faces):
    start, middle, end = (gather_static(cx, current, indices) for indices in faces.T)
    cx.issue('sub', middle, middle, start)
    cx.issue('sub', end, end, start)
    normal = emit_cross(cx, middle, end)
    _release(cx, start, middle, end)
    square = emit_dot3(cx, normal, normal)
    cx.release(normal)
    zero = cx.binary('fill', square, 0.)
    positive = cx.binary('greater', square, zero)
    safe = cx.select(positive, square, 1.)
    _release(cx, zero, positive)
    inverse = emit_rsqrt(cx, safe)
    cx.issue('mul', square, square, inverse)
    cx.issue('scale', square, square, .5)
    _release(cx, safe, inverse)
    return square


def _interpolate(cx, values, basis):
    result = cx.binary('scale', values[0], basis[0])
    for value, coefficient in zip(values[1:], basis[1:], strict=True):
        term = cx.binary('scale', value, coefficient)
        cx.issue('add', result, result, term)
        cx.release(term)
    return result


def _quadrature():
    yield (1 / 3,) * 3, .225
    for repeated, weight in ((.4701420641051151, .13239415278850618), (.10128650732345634, .12593918054482715)):
        distinct = float(np.float32(repeated) + np.float32(1 - 3 * repeated))
        for corner in range(3):
            yield tuple(distinct if index == corner else repeated for index in range(3)), weight


def _integrate(cx, temperature, faces, ambient):
    """Degree-five triangle rule; interpolate the difference before multiplying the other factors."""
    local = [gather_static(cx, temperature, indices) for indices in faces.T]
    delta = [cx.binary('sub', ambient, value) for value in local]
    ambient2 = cx.binary('mul', ambient)
    loads = [cx.binary('fill', ambient, 0.) for _ in local]
    for basis, weight in _quadrature():
        surface = _interpolate(cx, local, basis)
        flux = _interpolate(cx, delta, basis)
        square = cx.binary('mul', surface)
        cx.issue('add', square, square, ambient2)
        cx.issue('add', surface, surface, ambient)
        cx.issue('mul', flux, flux, surface)
        cx.issue('mul', flux, flux, square)
        _release(cx, surface, square)
        cx.issue('scale', flux, flux, weight)
        for load, coefficient in zip(loads, basis, strict=True):
            term = cx.binary('scale', flux, coefficient)
            cx.issue('add', load, load, term)
            cx.release(term)
        cx.release(flux)
    _release(cx, ambient2, *local, *delta)
    return loads


def _total(cx, values):
    total = cx.binary('copy', values.rows(0, 1))
    for index in range(1, values.shape[0]):
        cx.issue('add', total, total, values.rows(index, 1))
    return total


def emit(cx, nodes, faces, volume):
    """Consume resident inputs and reference volumes, returning eight dynamic fields."""
    current, heat_capacity, temperature, dt, emissivity, ambient, fixed, valid = (
        cx.fields[name] for name in BINDING.reads)
    capacity = cx.binary('fill', temperature, 0.)
    lump = cx.binary('mul', heat_capacity, volume)
    cx.issue('scale', lump, lump, .25)
    for indices in nodes.T:
        scatter_add_static(cx, capacity, indices, lump)
    cx.release(lump)
    area = _area(cx, current, faces)
    factor = cx.select(valid, emissivity, 0.)
    cx.issue('scale', factor, factor, 5.670374419e-8)
    cx.issue('mul', factor, factor, area)
    cx.issue('mul_rows', factor, factor, dt)
    loads = _integrate(cx, temperature, faces, ambient)
    nodal = cx.binary('fill', temperature, 0.)
    face_heat = cx.binary('fill', area, 0.)
    for load, indices in zip(loads, faces.T, strict=True):
        cx.issue('mul', load, load, factor)
        cx.issue('add', face_heat, face_heat, load)
        scatter_add_static(cx, nodal, indices, load)
        cx.release(load)
    cx.release(factor)
    environment = _total(cx, face_heat)
    cx.issue('neg', environment, environment)
    negative = cx.binary('neg', nodal)
    reaction = cx.select(fixed, negative, 0.)
    cx.release(negative)
    retained = cx.binary('add', nodal, reaction)
    boundary = _total(cx, retained)
    zero = cx.binary('fill', capacity, 0.)
    active = cx.binary('greater', capacity, zero)
    safe = cx.select(active, capacity, 1.)
    change = emit_div(cx, retained, safe)
    cx.issue('add', change, temperature, change)
    magnitude = cx.binary('abs', retained)
    cx.issue('greater', magnitude, magnitude, zero)
    cx.issue('mul', active, active, magnitude)
    updated = cx.select(active, change, temperature)
    _release(cx, zero, active, safe, retained, change, magnitude)
    return area, capacity, face_heat, nodal, reaction, environment, boundary, updated


@dataclass(kw_only=True)
class RadiationKernel(Kernel):
    faces: np.ndarray
    invalid_tets: np.ndarray
    node_count: int

    def run(self, current, heat_capacity, temperature, dt, *, emissivity, ambient, fixed=False, valid=True):
        """Use valid=False to suppress exchange without changing the geometric area."""
        count = len(current)
        if current.shape != (count, self.node_count, 3) or temperature.shape != current.shape[:2]:
            raise ValueError('expected current (env, node, 3) and temperature (env, node)')
        if current.dtype != np.float32 or temperature.dtype != np.float32:
            raise TypeError('expected float32 current and temperature')
        if not np.isfinite(current).all():
            raise ValueError('expected finite coordinates')
        face_shape = (count, len(self.faces))
        fixed = np.broadcast_to(fixed, temperature.shape)
        valid = np.broadcast_to(valid, face_shape)
        if fixed.dtype != np.bool_ or valid.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        capacity = np.broadcast_to(np.asarray(heat_capacity, np.float32), (count, len(self.invalid_tets)))
        capacity = capacity[:, ~self.invalid_tets]
        ambient = np.broadcast_to(np.asarray(ambient, np.float32), face_shape)
        emissivity = np.broadcast_to(np.asarray(emissivity, np.float32), face_shape)
        dt = np.broadcast_to(np.asarray(dt, np.float32), (count,))
        for value in (temperature, capacity, ambient, emissivity, dt):
            if not np.isfinite(value).all() or (value < 0).any():
                raise ValueError('expected finite nonnegative thermal inputs')
        if (capacity == 0).any() or (emissivity > 1).any():
            raise ValueError('expected positive capacity and emissivity <= 1')

        def padded(value):
            return value if value.shape[1] else np.zeros((count, 1, *value.shape[2:]), value.dtype)

        data = SimpleNamespace(nenv=count, current=padded(current), heat_capacity=padded(capacity),
                               temperature=padded(temperature), dt=dt, emissivity=padded(emissivity),
                               ambient=padded(ambient), fixed=padded(fixed), valid=padded(valid))
        sizes = (len(self.faces), self.node_count) * 2 + (self.node_count, None, None, self.node_count)
        outputs = [np.empty((count, size) if size is not None else (count,), np.float32) for size in sizes]
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            for target, result in zip(outputs, self.simulate_batch(*args), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                columns = target.shape[1] if target.ndim == 2 else 1
                chunk[:] = result.reshape(width, -1)[:len(chunk), :columns].reshape(chunk.shape)
        return FemSurfaceRadiation(self.invalid_tets.copy(), self.faces.copy(), *outputs)


def build(reference, tets, G=1):
    nodes, invalid, volume, faces = _topology(reference, tets)
    cx = Context(G)
    node_count = max(1, len(reference))
    face_count = max(1, len(faces))
    active = nodes[~invalid]
    rows = (node_count, max(1, len(active)), node_count, 1, face_count, face_count, node_count, face_count)
    types = (np.float32,) * 6 + (np.int32,) * 2
    for name, size, dtype in zip(BINDING.reads, rows, types, strict=True):
        cx.fields[name] = cx.temp(size, 3 if name == 'current' else 1, nl.int32 if dtype == np.int32 else nl.float32)
    geometry = cx.temp(rows[1], 1)
    values = volume[~invalid, None] if len(active) else np.zeros((1, 1), np.float32)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    triangles = faces if len(faces) else np.zeros((1, 3), np.int32)
    outputs = tuple(tile.slot for tile in emit(cx, active, triangles, geometry))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(types) + 1 + len(outputs)

    @nki.jit
    def kernel(current, heat_capacity, temperature, dt, emissivity, ambient, fixed, valid):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (current, heat_capacity, temperature, dt, emissivity, ambient, fixed, valid)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        nisa.dma_copy(dst=slots[8], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return RadiationKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                           kernel, shapes[:8], types, faces=faces, invalid_tets=invalid, node_count=len(reference))


def fem_surface_radiation(reference, tets, current, heat_capacity, temperature, dt, *, emissivity, ambient,
                          fixed=False, valid=True, G=1):
    return build(reference, tets, G).run(current, heat_capacity, temperature, dt, emissivity=emissivity,
                                         ambient=ambient, fixed=fixed, valid=valid)
