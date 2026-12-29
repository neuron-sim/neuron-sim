"""Explicit tetrahedral heat balance with resident element and surface assembly."""

from dataclasses import dataclass
from math import sqrt
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import emit_mat_t_vec, emit_mat_vec
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding


class FemHeatTransfer(NamedTuple):
    invalid_tets: np.ndarray
    faces: np.ndarray
    element_power: np.ndarray
    nodal_capacity: np.ndarray
    face_power: np.ndarray
    nodal_power: np.ndarray
    fixed_power: np.ndarray
    boundary_power: np.ndarray
    temperature: np.ndarray


BINDING = Binding('fem_heat_transfer',
                  ('conductivity', 'heat_capacity', 'temperature', 'dt', 'heat_flux', 'convection', 'ambient', 'fixed'),
                  FemHeatTransfer._fields[2:])


def _cross(left, right):
    return np.stack([left[:, head] * right[:, tail] - left[:, tail] * right[:, head]
                     for head, tail in ((1, 2), (2, 0), (0, 1))], axis=1)


def _mesh(reference, tets):
    if reference.dtype != np.float32:
        raise TypeError('expected float32 coordinates')
    if reference.ndim != 2 or reference.shape[1] != 3 or not np.isfinite(reference).all():
        raise ValueError('expected finite reference (node, 3)')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedra (tet, 4)')
    if (tets < 0).any() or (tets >= len(reference)).any():
        raise IndexError('node index out of bounds')
    order = tets.argsort(axis=1)
    nodes = tets[np.arange(len(tets))[:, None], order]
    points = reference[nodes]
    first, second, third = (points[:, 1:] - points[:, :1]).transpose(1, 0, 2)
    normals = np.stack((_cross(second, third), _cross(third, first), _cross(first, second)), axis=1)
    determinant = (first * normals[:, 0]).sum(axis=-1)
    invalid = (determinant == 0) | (nodes[:, 1:] == nodes[:, :-1]).any(axis=1)
    nodes = nodes[~invalid]
    det = determinant[~invalid]
    gradients = normals[~invalid] / det[:, None, None]
    geometry = np.concatenate((gradients.reshape(len(nodes), 9), abs(det[:, None]) / 6), axis=1)

    triples = nodes[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]].reshape(-1, 3)
    faces, indices, counts = np.unique(triples, axis=0, return_index=True, return_counts=True)
    faces = faces[counts == 1]
    opposite = nodes.ravel()[indices[counts == 1]]
    start, middle, end = reference[faces].transpose(1, 0, 2)
    inward = (_cross(middle - start, end - start) * (reference[opposite] - start)).sum(axis=1) > 0
    faces[inward] = faces[inward, ::-1]
    start, middle, end = reference[faces].transpose(1, 0, 2)
    normal = _cross(middle - start, end - start)
    area = np.array([sqrt(value) for value in (normal * normal).sum(axis=1)], np.float32) / 2
    return invalid, nodes, order[~invalid], geometry, faces, area[:, None]


def _sum_rows(cx, tile):
    count = tile.shape[0]
    if count == 1:
        return tile
    half = count // 2
    pairs = cx.binary('add', tile.rows(0, half), tile.rows(half, half))
    total = _sum_rows(cx, pairs)
    if count % 2:
        cx.issue('add', total, total, tile.rows(count - 1, 1))
    return total


def _conduct(cx, temperature, conductivity, heat_capacity, nodes, geometry):
    delta = cx.temp(len(nodes), 3)
    base = gather_static(cx, temperature, nodes[:, 0])
    for axis in range(3):
        other = gather_static(cx, temperature, nodes[:, axis + 1])
        cx.issue('sub', delta.cols(axis), other, base)
        cx.release(other)
    gradients = geometry.cols(0, 9)
    gradient = emit_mat_t_vec(cx, gradients, delta)
    power = emit_mat_vec(cx, gradients, gradient)
    factor = cx.binary('mul', conductivity, geometry.cols(9))
    cx.issue('neg', factor, factor)
    for axis in range(3):
        cx.issue('mul', power.cols(axis), power.cols(axis), factor)
    first = cx.binary('add', power.cols(0), power.cols(1))
    cx.issue('add', first, first, power.cols(2))
    cx.issue('neg', first, first)
    capacity = cx.binary('mul', heat_capacity, geometry.cols(9))
    cx.issue('scale', capacity, capacity, 0.25)
    return (first, power.cols(0), power.cols(1), power.cols(2)), capacity


def _surface(cx, temperature, heat_flux, convection, ambient, faces, area):
    differences = []
    for indices in faces.T:
        value = gather_static(cx, temperature, indices)
        cx.issue('sub', value, ambient, value)
        differences.append(value)
    total = cx.binary('add', differences[0], differences[1])
    cx.issue('add', total, total, differences[2])
    flux = cx.binary('scale', heat_flux, 1 / 3)
    for load in differences:
        cx.issue('add', load, load, total)
        cx.issue('mul', load, load, convection)
        cx.issue('scale', load, load, 1 / 12)
        cx.issue('add', load, load, flux)
        cx.issue('mul', load, load, area)
    return differences


def emit(cx, inputs, invalid, nodes, order, faces, geometry, area):
    conductivity, heat_capacity, temperature, dt, heat_flux, convection, ambient, fixed = inputs
    element = cx.temp(max(1, len(invalid)), 4)
    capacity = cx.temp(*temperature.shape)
    nodal = cx.temp(*temperature.shape)
    surface = cx.temp(max(1, len(faces)), 1)
    for field in (element, capacity, nodal, surface):
        cx.issue('fill', field, field, 0.)
    if len(nodes):
        powers, lump = _conduct(cx, temperature, conductivity, heat_capacity, nodes, geometry)
        for row, original in enumerate(np.flatnonzero(~invalid)):
            for corner, node in enumerate(nodes[row]):
                local = powers[corner].rows(row, 1)
                cx.issue('copy', element.rows(int(original), 1).cols(int(order[row, corner])), local)
                target = nodal.rows(int(node), 1)
                cx.issue('add', target, target, local)
                target = capacity.rows(int(node), 1)
                cx.issue('add', target, target, lump.rows(row, 1))
    if len(faces):
        loads = _surface(cx, temperature, heat_flux, convection, ambient, faces, area)
        for load in loads:
            cx.issue('add', surface, surface, load)
        for row, face in enumerate(faces):
            for corner, node in enumerate(face):
                target = nodal.rows(int(node), 1)
                cx.issue('add', target, target, loads[corner].rows(row, 1))

    reaction = cx.select(fixed, cx.binary('neg', nodal), 0.)
    boundary = cx.binary('add', _sum_rows(cx, surface), _sum_rows(cx, reaction))
    active = cx.binary('lt', cx.binary('neg', capacity), 0.)
    denominator = cx.select(active, capacity, 1.)
    increment = emit_div(cx, cx.binary('mul_rows', nodal, dt), denominator,
                         seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    updated = cx.binary('add', temperature, increment)
    enabled = cx.binary('mul_rows', active, cx.binary('lt', cx.binary('neg', dt), 0.))
    result = cx.select(enabled, updated, temperature)
    cx.issue('copy_if', result, temperature, fixed)
    return element, capacity, surface, nodal, reaction, boundary, result


@dataclass(kw_only=True)
class HeatKernel(Kernel):
    invalid_tets: np.ndarray
    faces: np.ndarray
    node_count: int

    def run(self, conductivity, heat_capacity, temperature, dt, *, heat_flux=0, convection=0, ambient=0,
            fixed=False, launch=None):
        """Advance one frame; launch defaults to the NKI simulator."""
        if temperature.ndim != 2 or temperature.shape[1] != self.node_count:
            raise ValueError('expected temperature (env, node)')
        if temperature.dtype != np.float32:
            raise TypeError('expected float32 temperature')
        fixed = np.broadcast_to(fixed, temperature.shape)
        if fixed.dtype != np.bool_:
            raise TypeError('expected boolean fixed mask')
        count = len(temperature)
        ntet, nface = len(self.invalid_tets), len(self.faces)

        def field(value, size):
            return np.broadcast_to(np.asarray(value, np.float32), (count, size))

        conductivity = field(conductivity, ntet)[:, ~self.invalid_tets]
        heat_capacity = field(heat_capacity, ntet)[:, ~self.invalid_tets]
        heat_flux, convection, ambient = (field(value, nface) for value in (heat_flux, convection, ambient))
        dt = np.broadcast_to(np.asarray(dt, np.float32), (count,))
        values = conductivity, heat_capacity, temperature, dt, heat_flux, convection, ambient
        if not all(np.isfinite(value).all() for value in values):
            raise ValueError('expected finite thermal inputs')
        if (heat_capacity <= 0).any() or any((value < 0).any() for value in (conductivity, convection, dt)):
            raise ValueError('invalid thermal coefficient or step')
        data = SimpleNamespace(nenv=count)
        for name, value in zip(self.reads, (*values, fixed), strict=True):
            setattr(data, name, value if value.size else np.zeros((count, 1), value.dtype))
        nodal = (self.node_count,)
        sizes = ((ntet, 4), nodal, (nface,), nodal, nodal, (), nodal)
        outputs = [np.empty((count, *shape), np.float32) for shape in sizes]
        width = 128 * self.G
        execute = self.simulate_batch if launch is None else launch
        for batch, args in enumerate(self.batches(data)):
            for dst, src in zip(outputs, execute(*args), strict=True):
                chunk = dst[batch * width:(batch + 1) * width]
                if chunk.size:
                    chunk[:] = src.reshape(width, *dst.shape[1:])[:len(chunk)]
        return FemHeatTransfer(self.invalid_tets.copy(), self.faces.copy(), *outputs)


def build(reference, tets, G=1):
    invalid, nodes, order, values, faces, areas = _mesh(reference, tets)
    cx = Context(G)
    elements, vertices, triangles = max(1, len(nodes)), max(1, len(reference)), max(1, len(faces))
    sizes = (elements, elements, vertices, 1, triangles, triangles, triangles)
    inputs = tuple(cx.temp(size, 1) for size in sizes) + (cx.temp(vertices, 1, nl.int32),)
    geometry = cx.temp(elements, 10)
    area = cx.temp(triangles, 1)
    constants = np.broadcast_to(values if len(nodes) else np.float32(0), cx.shapes[geometry.slot]).copy()
    weights = np.broadcast_to(areas if len(faces) else np.float32(0), cx.shapes[area.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, inputs, invalid, nodes, order, faces, geometry, area))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 2 + len(outputs)

    @nki.jit
    def kernel(conductivity, heat_capacity, temperature, dt, heat_flux, convection, ambient, fixed):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        args = (conductivity, heat_capacity, temperature, dt, heat_flux, convection, ambient, fixed)
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        nisa.dma_copy(dst=slots[8], src=_conv.shared_constant(constants))
        nisa.dma_copy(dst=slots[9], src=_conv.shared_constant(weights))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return HeatKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                      kernel, shapes[:8], (np.float32,) * 7 + (np.int32,), invalid_tets=invalid,
                      faces=faces, node_count=len(reference))


def fem_heat_transfer(reference, tets, conductivity, heat_capacity, temperature, dt, *, G=1, **boundary):
    return build(reference, tets, G).run(conductivity, heat_capacity, temperature, dt, **boundary)
