"""Fused multiplicative prestrain and nodal preload on a fixed tetrahedral mesh."""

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
from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3, emit_mat_mat, emit_mat_t
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding


class FemPrestrain(NamedTuple):
    valid: np.ndarray
    elastic_gradient: np.ndarray
    elastic_strain: np.ndarray
    energy: np.ndarray
    second_piola: np.ndarray
    first_piola: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray
    reaction: np.ndarray


BINDING = Binding('fem_prestrain', ('current', 'prestrain', 'lame_lambda', 'lame_mu', 'fixed'), FemPrestrain._fields)


def _finite(cx, values):
    exponent = cx.binary('mask_bits', values, 0x7f800000)
    cx.issue('lt', exponent, exponent, float('inf'))
    return exponent


def _inverse(cx, mapping):
    rows = mapping.shape[0]
    finite = _finite(cx, mapping)
    whole = cx.temp(rows, 1)
    cx.issue('min_cols', whole, finite)
    safe = cx.select(finite, mapping, 0.)
    cx.release(finite)
    columns = emit_mat_t(cx, safe)
    cx.release(safe)
    first, second, third = (columns.cols(offset, 3) for offset in (0, 3, 6))
    normals = (emit_cross(cx, second, third), emit_cross(cx, third, first), emit_cross(cx, first, second))
    determinant = emit_dot3(cx, first, normals[0])
    cx.release(columns)
    good = _finite(cx, determinant)
    cx.issue('mul', good, good, whole)
    cx.issue('fill', whole, whole, 0.)
    positive = cx.binary('greater', determinant, whole)
    valid = cx.temp(rows, 1, nl.int32)
    cx.issue('mul', valid, good, positive)
    _release(cx, good, positive, whole)
    reciprocal = emit_recip_or(cx, determinant, valid, 0., seed=lambda ctx, value: ctx.binary('recip_exact', value),
                               steps=0)
    cx.release(determinant)
    adjugate = cx.temp(rows, 9)
    cx.issue('fill', adjugate, adjugate, 0.)
    for axis, normal in enumerate(normals):
        for component in range(3):
            cx.issue('copy_if', adjugate.cols(3 * axis + component), normal.cols(component), valid)
    _release(cx, *normals)
    inverse = _scale(cx, reciprocal, adjugate)
    _release(cx, reciprocal, adjugate)
    return valid, inverse


def emit(cx, tets, geometry, current, prestrain, lame_lambda, lame_mu, fixed):
    """Borrow input tiles and [grad N0..3, -V0]; return resident fields in binding order."""
    edges = cx.temp(len(tets), 9)
    for row, (base, *nodes) in enumerate(tets.tolist()):
        for axis, node in enumerate(nodes):
            cx.issue('sub', edges.rows(row, 1).cols(3 * axis, 3), current.rows(node, 1), current.rows(base, 1))
    moved = emit_mat_t(cx, edges)
    cx.release(edges)
    gradient = emit_mat_mat(cx, moved, geometry.cols(3, 9))
    cx.release(moved)
    valid, inverse = _inverse(cx, prestrain)
    elastic = emit_mat_mat(cx, gradient, inverse)
    cx.release(gradient)
    strain = fem_green_strain.emit(cx, elastic, valid)
    stress = fem_stvk_stress.emit(cx, strain, lame_lambda, lame_mu, valid)
    products = cx.binary('mul', strain, stress)
    energy = cx.temp(len(tets), 1)
    cx.issue('sum_cols', energy, products)
    cx.release(products)
    cx.issue('mul', energy, energy, geometry.cols(12))
    cx.issue('scale', energy, energy, -0.5)
    intermediate = fem_piola_transform.emit(cx, elastic, stress, valid)
    transpose = emit_mat_t(cx, inverse)
    cx.release(inverse)
    piola = emit_mat_mat(cx, intermediate, transpose)
    _release(cx, intermediate, transpose)
    local = fem_element_force.emit(cx, piola, valid, geometry)
    nodal = cx.temp(*current.shape)
    cx.issue('fill', nodal, nodal, 0.)
    for row, nodes in enumerate(tets.tolist()):
        for vertex, node in enumerate(nodes):
            target = nodal.rows(node, 1)
            cx.issue('add', target, target, local.rows(row, 1).cols(3 * vertex, 3))
    negative = cx.binary('neg', nodal)
    reaction = cx.select(fixed, negative, 0.)
    cx.release(negative)
    return valid, elastic, strain, energy, stress, piola, local, nodal, reaction


class PrestrainKernel(Kernel):
    def run(self, current, prestrain, lame_lambda, lame_mu, fixed, *, launch=None):
        """Broadcast material inputs, launch physical batches and restore the shapes."""
        nodes, rows = self.shapes[0][2], self.shapes[1][2]
        if current.ndim != 3 or current.shape[1:] != (nodes, 3):
            raise ValueError('expected current (env, node, 3)')
        if prestrain.shape != (rows, 3, 3) or lame_lambda.shape != (rows,) or lame_mu.shape != (rows,):
            raise ValueError('expected prestrain (tet, 3, 3) and Lamé parameters (tet,)')
        if any(value.dtype != np.float32 for value in (current, prestrain, lame_lambda, lame_mu)):
            raise TypeError('expected float32 coordinates, prestrain and Lamé parameters')
        fixed = np.asarray(fixed)
        if fixed.dtype != np.bool_:
            raise TypeError('expected boolean fixed mask')
        if fixed.ndim < 3:
            fixed = np.broadcast_to(fixed, current.shape[:2])[..., None]
        count = len(current)
        data = SimpleNamespace(nenv=count, current=current, fixed=np.broadcast_to(fixed, current.shape))
        for name, value in zip(self.reads[1:4], (prestrain, lame_lambda, lame_mu), strict=True):
            setattr(data, name, np.broadcast_to(value, (count, *value.shape)))
        matrix = (count, rows, 3, 3)
        shapes = (matrix, matrix, (count, rows), matrix, matrix, (count, rows, 4, 3), current.shape, current.shape)
        result = FemPrestrain(np.empty(rows, bool), *(np.zeros(shape, np.float32) for shape in shapes))
        if not rows:
            return result
        width = 128 * self.G
        if not count:
            empty = np.zeros((1, nodes, 3), np.float32)
            result.valid[:] = self.run(empty, prestrain, lame_lambda, lame_mu, False, launch=launch).valid
            return result
        for batch, args in enumerate(self.batches(data)):
            valid, *outputs = (launch or self.simulate_batch)(*args)
            result.valid[:] = valid[0, 0, :, 0]
            for target, output in zip(result[1:], outputs, strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = output.reshape(width, *target.shape[1:])[:len(chunk)]
        return result


def build(reference, tets, G=1):
    """Specialize only connectivity and original reference geometry."""
    volume, rest = _reference(reference, tets)
    gradients = rest[:, :9]
    base = -gradients.reshape(len(tets), 3, 3).sum(axis=1)
    values = np.concatenate((base, gradients, -volume[:, None]), axis=1)
    cx = Context(G)
    inputs = (cx.temp(len(reference), 3), cx.temp(len(tets), 9), cx.temp(len(tets), 1), cx.temp(len(tets), 1),
              cx.temp(len(reference), 3, nl.int32))
    geometry = cx.temp(len(tets), 13)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets, geometry, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(current, prestrain, lame_lambda, lame_mu, fixed):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((current, prestrain, lame_lambda, lame_mu, fixed)):
            nisa.dma_copy(dst=slots[index], src=source)
        nisa.dma_copy(dst=slots[5], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return PrestrainKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                           kernel, shapes[:5], (np.float32,) * 4 + (np.int32,))


def fem_prestrain(reference, tets, current, prestrain, lame_lambda, lame_mu, fixed, *, G=1):
    return build(reference, tets, G).run(current, prestrain, lame_lambda, lame_mu, fixed)
