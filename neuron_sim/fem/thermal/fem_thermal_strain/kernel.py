"""Fused tetrahedral thermoelasticity and constrained nodal assembly."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.fem.material.fem_element_force import kernel as fem_element_force
from neuron_sim.fem.core.fem_green_strain import kernel as fem_green_strain
from neuron_sim.fem.material import fem_piola_transform
from neuron_sim.fem.material.fem_stvk_stress import kernel as fem_stvk_stress
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import emit_mat_mat, emit_mat_t
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.types import Binding


class FemThermalStrain(NamedTuple):
    element_temperature: np.ndarray
    thermal_strain: np.ndarray
    elastic_strain: np.ndarray
    second_piola: np.ndarray
    first_piola: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray
    reaction: np.ndarray


BINDING = Binding('fem_thermal_strain', (
    'current', 'temperature', 'reference_temperature', 'alpha', 'lame_lambda', 'lame_mu', 'fixed', 'valid',
), FemThermalStrain._fields)


def _gradient(cx, current, tets, geometry):
    edges = cx.temp(len(tets), 9)
    base = gather_static(cx, current, tets[:, 0])
    for axis in range(3):
        corner = gather_static(cx, current, tets[:, axis + 1])
        cx.issue('sub', edges.cols(3 * axis, 3), corner, base)
        cx.release(corner)
    cx.release(base)
    moved = emit_mat_t(cx, edges)
    cx.release(edges)
    gradient = emit_mat_mat(cx, moved, geometry.cols(3, 9))
    cx.release(moved)
    return gradient


def emit(cx, tets, geometry, current, temperature, reference_temperature, alpha, lame_lambda, lame_mu, fixed, valid):
    """Borrow inputs and [grad N0..3, -V] and return eight resident tiles in binding order."""
    total = gather_static(cx, temperature, tets[:, 0])
    for nodes in tets.T[1:]:
        corner = gather_static(cx, temperature, nodes)
        cx.issue('add', total, total, corner)
        cx.release(corner)
    cx.issue('scale', total, total, 0.25)
    centroid = cx.select(valid, total, 0.)
    cx.release(total)
    expansion = cx.binary('sub', centroid, reference_temperature)
    cx.issue('mul', expansion, expansion, alpha)
    thermal = cx.temp(len(tets), 9)
    cx.issue('fill', thermal, thermal, 0.)
    for diagonal in (0, 4, 8):
        cx.issue('copy_if', thermal.cols(diagonal), expansion, valid)
    cx.release(expansion)

    gradient = _gradient(cx, current, tets, geometry)
    elastic = fem_green_strain.emit(cx, gradient, valid)
    cx.issue('sub', elastic, elastic, thermal)
    second = fem_stvk_stress.emit(cx, elastic, lame_lambda, lame_mu, valid)
    first = fem_piola_transform.emit(cx, gradient, second, valid)
    cx.release(gradient)
    local = fem_element_force.emit(cx, first, valid, geometry)

    nodal = cx.temp(*current.shape)
    cx.issue('fill', nodal, nodal, 0.)
    for element, nodes in enumerate(tets.tolist()):
        for corner, node in enumerate(nodes):
            target = nodal.rows(node, 1)
            cx.issue('add', target, target, local.rows(element, 1).cols(3 * corner, 3))
    opposite = cx.binary('neg', nodal)
    reaction = cx.temp(*current.shape)
    cx.issue('fill', reaction, reaction, 0.)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), opposite.cols(axis), fixed)
    cx.release(opposite)
    return centroid, thermal, elastic, second, first, local, nodal, reaction


class ThermalKernel(Kernel):
    def run(self, current, temperature, reference_temperature, alpha, lame_lambda, lame_mu, fixed, valid=True):
        """Simulate a frame. Invalid element slots contribute zero even at shared nodes."""
        nodes, count = self.shapes[0][2], self.shapes[2][2]
        if current.ndim != 3 or current.shape[1:] != (nodes, 3) or temperature.shape != current.shape[:2]:
            raise ValueError('expected current (env, node, 3) and temperature (env, node)')
        parameters = reference_temperature, alpha, lame_lambda, lame_mu
        if any(value.shape != (count,) for value in parameters):
            raise ValueError('expected material fields (tet,)')
        if any(value.dtype != np.float32 for value in (current, temperature, *parameters)):
            raise TypeError('expected float32 coordinates, temperatures and materials')
        elements = (len(current), count)
        fixed = np.broadcast_to(fixed, temperature.shape)
        valid = np.broadcast_to(valid, elements)
        if fixed.dtype != np.bool_ or valid.dtype != np.bool_:
            raise TypeError('expected boolean fixed and valid masks')
        fields = current, temperature, *(np.broadcast_to(value, elements) for value in parameters), fixed, valid
        data = SimpleNamespace(nenv=len(current), **dict(zip(self.reads, fields, strict=True)))
        matrix = (*elements, 3, 3)
        shapes = (elements, matrix, matrix, matrix, matrix, (*elements, 4, 3), current.shape, current.shape)
        result = FemThermalStrain(*(np.empty(shape, np.float32) for shape in shapes))
        if not count:
            result.nodal_force.fill(0)
            result.reaction.fill(0)
            return result
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            for target, output in zip(result, self.simulate_batch(*args), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = output.reshape(width, *target.shape[1:])[:len(chunk)]
        return result


def build(reference, tets, G=1):
    """Specialize only to topology and nondegenerate reference coordinates."""
    volume, inverse = _reference(reference, tets)
    gradients = inverse[:, :9]
    base = -gradients.reshape(len(tets), 3, 3).sum(axis=1)
    values = np.concatenate((base, gradients, -volume[:, None]), axis=1)
    cx = Context(G)
    inputs = (cx.temp(len(reference), 3), cx.temp(len(reference), 1),
              *(cx.temp(len(tets), 1) for _ in range(4)),
              cx.temp(len(reference), 1, nl.int32), cx.temp(len(tets), 1, nl.int32))
    geometry = cx.temp(len(tets), 13)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets, geometry, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    ninputs = len(inputs)
    cx.instructions['DMA'] = ninputs + 1 + len(outputs)

    @nki.jit
    def kernel(current, temperature, reference_temperature, alpha, lame_lambda, lame_mu, fixed, valid):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        fields = (current, temperature, reference_temperature, alpha, lame_lambda, lame_mu, fixed, valid)
        for index in range(ninputs):
            nisa.dma_copy(dst=slots[index], src=fields[index])
        nisa.dma_copy(dst=slots[ninputs], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return ThermalKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                         kernel, shapes[:ninputs], (np.float32,) * 6 + (np.int32,) * 2)


def fem_thermal_strain(reference, tets, current, temperature, reference_temperature, alpha, lame_lambda, lame_mu,
                       fixed, valid=True, *, G=1):
    return build(reference, tets, G).run(current, temperature, reference_temperature, alpha, lame_lambda, lame_mu,
                                         fixed, valid)
