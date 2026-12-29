"""Float32 tetrahedral conduction with a static reference mesh and runtime materials."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import (
    _join,
    _release,
    _scale,
    emit_cross,
    emit_dot3,
    emit_mat_mat,
    emit_mat_t,
    emit_mat_t_vec,
    emit_mat_vec,
)
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding


class FemAnisoConduction(NamedTuple):
    invalid_tets: np.ndarray
    reference_tensor: np.ndarray
    current_tensor: np.ndarray
    temperature_gradient: np.ndarray
    heat_flux: np.ndarray
    element_heat: np.ndarray
    nodal_heat: np.ndarray
    fixed_heat: np.ndarray
    temperature: np.ndarray


BINDING = Binding('fem_aniso_conduction',
                  ('current', 'axes', 'conductivity', 'nodal_capacity', 'temperature', 'dt', 'fixed'),
                  FemAnisoConduction._fields)


def _reference(reference, tets):
    if reference.ndim != 2 or reference.shape[1:] != (3,) or not np.isfinite(reference).all():
        raise ValueError('expected finite reference (node, 3)')
    if reference.dtype != np.float32:
        raise TypeError('expected float32 coordinates')
    if tets.ndim != 2 or tets.shape[1:] != (4,) or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tets (tet, 4)')
    if (tets < 0).any() or (tets >= len(reference)).any():
        raise IndexError('tetrahedron node index out of bounds')
    order = np.argsort(tets, axis=1)
    nodes = tets[np.arange(len(tets))[:, None], order]
    base, first, second, third = reference[nodes.T]
    first, second, third = first - base, second - base, third - base

    def cross(left, right):
        return np.stack([left[:, head] * right[:, tail] - left[:, tail] * right[:, head]
                         for head, tail in ((1, 2), (2, 0), (0, 1))], axis=1)

    normal = cross(second, third)
    determinant = (first * normal).sum(axis=1, keepdims=True)
    adjugate = np.concatenate((normal, cross(third, first), cross(first, second)), axis=1)
    inverse = adjugate / (determinant + (determinant == 0))
    orientation = (determinant > 0).astype(np.float32) - (determinant < 0)
    return nodes, order, np.concatenate((inverse, determinant, orientation), axis=1)


def _inverse(cx, value, valid):
    return emit_recip_or(cx, value, valid, 0., seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)


def _kinematics(cx, current, temperature, nodes, geometry):
    positions = gather_static(cx, current, nodes[:, 0])
    base = gather_static(cx, temperature, nodes[:, 0])
    edges = []
    delta = cx.temp(len(nodes), 3)
    for col in range(3):
        indices = nodes[:, col + 1]
        edge = gather_static(cx, current, indices)
        cx.issue('sub', edge, edge, positions)
        edges.append(edge)
        local = gather_static(cx, temperature, indices)
        cx.issue('sub', delta.cols(col), local, base)
        cx.release(local)
    _release(cx, positions, base)
    stacked = _join(cx, *edges)
    moved = emit_mat_t(cx, stacked)
    deformation = emit_mat_mat(cx, moved, geometry.cols(0, 9))
    _release(cx, stacked, moved)
    first, second, third = edges
    normal = emit_cross(cx, second, third)
    determinant = emit_dot3(cx, first, normal)
    oriented = cx.binary('mul', determinant, geometry.cols(10))
    invalid = cx.temp(len(nodes), 1, nl.int32)
    cx.issue('le', invalid, oriented, 0.)
    valid = cx.binary('lt', invalid, 1.)
    cx.release(oriented)
    reciprocal = _inverse(cx, determinant, valid)
    ratio = cx.binary('mul', geometry.cols(9), reciprocal)
    cofactors = normal, emit_cross(cx, third, first), emit_cross(cx, first, second)
    adjugate = _join(cx, *cofactors)
    _release(cx, *edges, *cofactors)
    gradients = _scale(cx, reciprocal, adjugate)
    _release(cx, reciprocal, adjugate)
    gradient = emit_mat_t_vec(cx, gradients, delta)
    cx.release(delta)
    return invalid, valid, deformation, ratio, determinant, gradients, gradient


def _tensors(cx, axes, conductivity, valid, deformation, ratio):
    weighted = cx.temp(*axes.shape)
    for row in range(3):
        cx.issue('mul', weighted.cols(3 * row, 3), axes.cols(3 * row, 3), conductivity)
    transpose = emit_mat_t(cx, axes)
    raw = emit_mat_mat(cx, weighted, transpose)
    _release(cx, weighted, transpose)
    material = _scale(cx, valid, raw)
    cx.release(raw)
    pushed = emit_mat_mat(cx, deformation, material)
    transpose = emit_mat_t(cx, deformation)
    product = emit_mat_mat(cx, pushed, transpose)
    _release(cx, pushed, transpose)
    spatial = _scale(cx, ratio, product)
    cx.release(product)
    return material, spatial


def _assemble(cx, nodes, order, heat, count):
    element = cx.temp(len(nodes), 4)
    nodal = cx.temp(count, 1)
    cx.issue('fill', nodal, nodal, 0.)
    for row, corners in enumerate(order.tolist()):
        for col, corner in enumerate(corners):
            cx.issue('copy', element.rows(row, 1).cols(corner), heat.rows(row, 1).cols(col))
            scatter_add_static(cx, nodal, nodes[row, col:col + 1], heat.rows(row, 1).cols(col))
    return element, nodal


def emit(cx, current, axes, conductivity, capacity, temperature, dt, fixed, nodes, order, geometry):
    """Borrow runtime and reference tiles; return resident outputs in binding order."""
    invalid, valid, deformation, ratio, determinant, gradients, gradient = _kinematics(
        cx, current, temperature, nodes, geometry)
    material, spatial = _tensors(cx, axes, conductivity, valid, deformation, ratio)
    _release(cx, valid, deformation, ratio)
    flux = emit_mat_vec(cx, spatial, gradient)
    cx.issue('neg', flux, flux)
    rates = emit_mat_vec(cx, gradients, flux)
    cx.release(gradients)
    weight = cx.binary('abs', determinant)
    cx.release(determinant)
    cx.issue('mul_rows', weight, weight, dt)
    cx.issue('scale', weight, weight, 1 / 6)
    tail = _scale(cx, weight, rates)
    _release(cx, weight, rates)
    head = cx.binary('add', tail.cols(0), tail.cols(1))
    cx.issue('add', head, head, tail.cols(2))
    cx.issue('neg', head, head)
    heat = _join(cx, head, tail)
    _release(cx, head, tail)
    element, nodal = _assemble(cx, nodes, order, heat, temperature.shape[0])
    cx.release(heat)
    negative = cx.binary('neg', nodal)
    reaction = cx.select(fixed, negative, 0.)
    cx.release(negative)
    zero = cx.binary('fill', capacity, 0.)
    free = cx.binary('greater', capacity, zero)
    cx.issue('copy_if', free, zero, fixed)
    magnitude = cx.binary('abs', nodal)
    active = cx.binary('greater', magnitude, zero)
    cx.issue('mul', free, free, active)
    _release(cx, magnitude, active, zero)
    change = _inverse(cx, capacity, free)
    cx.issue('mul', change, change, nodal)
    cx.issue('add', change, temperature, change)
    updated = cx.select(free, change, temperature)
    _release(cx, free, change)
    return invalid, material, spatial, gradient, flux, element, nodal, reaction, updated


class ConductionKernel(Kernel):
    def inputs(self, current, axes, conductivity, nodal_capacity, temperature, dt, *, fixed=False):
        nenv, count = len(current), self.shapes[0][2]
        if current.shape != (nenv, count, 3) or temperature.shape != (nenv, count):
            raise ValueError('expected current (env, node, 3) and temperature (env, node)')
        if current.dtype != np.float32 or temperature.dtype != np.float32:
            raise TypeError('expected float32 coordinates and temperatures')

        def field(value, shape):
            return np.broadcast_to(np.asarray(value, np.float32), shape)

        batch = nenv, self.shapes[1][2]
        axes = field(axes, (*batch, 3, 3))
        conductivity = field(conductivity, (*batch, 3))
        capacity = field(nodal_capacity, temperature.shape)
        dt = field(dt, (nenv,))
        fixed = np.broadcast_to(fixed, temperature.shape)
        if fixed.dtype != np.bool_:
            raise TypeError('expected boolean fixed mask')
        if not all(np.isfinite(value).all() for value in (current, axes, conductivity, capacity, temperature, dt)):
            raise ValueError('expected finite inputs')
        if any((value < 0).any() for value in (conductivity, capacity, dt)):
            raise ValueError('expected nonnegative conductivity, capacity and dt')
        identity = np.asarray(((1, 0, 0), (0, 1, 0), (0, 0, 1)), np.float32)
        if (abs(axes.swapaxes(-1, -2) @ axes - identity) > 16 * np.finfo(np.float32).eps).any():
            raise ValueError('expected orthonormal material axes')
        return SimpleNamespace(nenv=nenv, current=current, axes=axes, conductivity=conductivity,
                               nodal_capacity=capacity, temperature=temperature, dt=dt, fixed=fixed)

    def run(self, *args, **kwargs):
        data = self.inputs(*args, **kwargs)
        batch = data.nenv, self.shapes[1][2]
        matrix = (*batch, 3, 3)
        vector = (*batch, 3)
        result = FemAnisoConduction(np.empty(batch, bool), np.empty(matrix, np.float32), np.empty(matrix, np.float32),
                                   np.empty(vector, np.float32), np.empty(vector, np.float32),
                                   np.empty((*batch, 4), np.float32), np.zeros_like(data.temperature),
                                   np.zeros_like(data.temperature), data.temperature.copy())
        width = 128 * self.G
        if batch[1]:
            for index, inputs in enumerate(self.batches(data)):
                for target, value in zip(result, self.simulate_batch(*inputs), strict=True):
                    chunk = target[index * width:(index + 1) * width]
                    chunk[:] = value.reshape(width, *target.shape[1:])[:len(chunk)]
        return result


def build(reference, tets, G=1):
    nodes, order, values = _reference(reference, tets)
    cx = Context(G)
    count, rows = len(reference), len(tets)
    inputs = (cx.temp(count, 3), cx.temp(rows, 9), cx.temp(rows, 3), cx.temp(count, 1),
              cx.temp(count, 1), cx.temp(1, 1), cx.temp(count, 1, nl.int32))
    geometry = cx.temp(rows, 11)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, nodes, order, geometry))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(current, axes, conductivity, nodal_capacity, temperature, dt, fixed):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate((current, axes, conductivity, nodal_capacity, temperature, dt, fixed)):
            nisa.dma_copy(dst=slots[index], src=value)
        nisa.dma_copy(dst=slots[7], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return ConductionKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                            kernel, shapes[:7], (np.float32,) * 6 + (np.int32,))


def fem_aniso_conduction(reference, tets, current, axes, conductivity, nodal_capacity, temperature, dt,
                         *, fixed=False, G=1):
    return build(reference, tets, G).run(current, axes, conductivity, nodal_capacity, temperature, dt, fixed=fixed)
