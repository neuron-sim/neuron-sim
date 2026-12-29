"""Fused small-strain tetrahedral J2 update and force assembly."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _release, emit_mat_mat, emit_mat_t
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.fem.material.fem_element_force.kernel import emit as emit_force
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class FemPlasticity(NamedTuple):
    strain: np.ndarray
    trial_stress: np.ndarray
    trial_equivalent: np.ndarray
    yielded: np.ndarray
    plastic_increment: np.ndarray
    stress: np.ndarray
    plastic_strain: np.ndarray
    equivalent_plastic_strain: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray


BINDING = Binding('fem_plasticity', ('displacement', 'bulk', 'shear', 'yield_stress', 'hardening',
                                     'plastic_strain', 'equivalent_plastic_strain', 'valid'), FemPlasticity._fields)


def _strain(cx, displacement, tets, geometry, valid):
    def vertex(indices):
        raw = gather_static(cx, displacement, indices)
        masked = cx.binary('fill', raw, 0.)
        for axis in range(3):
            cx.issue('copy_if', masked.cols(axis), raw.cols(axis), valid)
        cx.release(raw)
        return masked

    edges = cx.temp(len(tets), 9)
    base = vertex(tets[:, 0])
    for axis, indices in enumerate(tets.T[1:]):
        moved = vertex(indices)
        cx.issue('sub', edges.cols(3 * axis, 3), moved, base)
        cx.release(moved)
    cx.release(base)
    columns = emit_mat_t(cx, edges)
    cx.release(edges)
    gradient = emit_mat_mat(cx, columns, geometry.cols(3, 9))
    cx.release(columns)
    strain = emit_mat_t(cx, gradient)
    cx.issue('add', strain, strain, gradient)
    cx.release(gradient)
    cx.issue('scale', strain, strain, .5)
    return strain


def _trial(cx, strain, plastic, bulk, twice_shear, valid):
    trace = cx.binary('add', strain.cols(0), strain.cols(4))
    cx.issue('add', trace, trace, strain.cols(8))
    mean = cx.binary('scale', trace, 1 / 3)
    pressure = cx.binary('mul', trace, bulk)
    cx.release(trace)
    dev = cx.binary('copy', strain)
    for index in (0, 4, 8):
        cx.issue('sub', dev.cols(index), dev.cols(index), mean)
    cx.release(mean)
    cx.issue('sub', dev, dev, plastic)
    trial = cx.binary('fill', strain, 0.)
    for index in range(9):
        part = dev.cols(index)
        cx.issue('mul', part, part, twice_shear)
        cx.issue('copy_if', trial.cols(index), part, valid)
    cx.issue('copy', dev, trial)
    for index in (0, 4, 8):
        cx.issue('add', trial.cols(index), trial.cols(index), pressure)
    cx.release(pressure)
    squares = cx.binary('mul', dev, dev)
    norm = cx.temp(strain.shape[0], 1)
    cx.issue('sum_cols', norm, squares)
    cx.release(squares)
    cx.issue('scale', norm, norm, 1.5)
    zero = cx.binary('fill', norm, 0.)
    positive = cx.binary('greater', norm, zero)
    cx.release(zero)
    safe = cx.select(positive, norm, 1.)
    inverse = emit_rsqrt(cx, safe)
    equivalent = cx.binary('mul', norm, inverse)
    _release(cx, positive, safe, inverse, norm)
    return dev, trial, equivalent


def emit(cx, displacement, bulk, shear, yield_stress, hardening, plastic, history, valid, geometry, tets):
    """Borrow runtime tiles and static shape gradients; return ten resident outputs."""
    strain = _strain(cx, displacement, tets, geometry, valid)
    modulus = cx.select(valid, bulk, 0.)
    rigidity = cx.select(valid, shear, 1.)
    twice = cx.binary('scale', rigidity, 2.)
    dev, trial, equivalent = _trial(cx, strain, plastic, modulus, twice, valid)
    cx.release(modulus)

    slope = cx.select(valid, hardening, 0.)
    strength = cx.select(valid, history, 0.)
    cx.issue('mul', strength, slope, strength)
    cx.issue('add', strength, strength, yield_stress)
    limit = cx.select(valid, strength, 0.)
    cx.release(strength)
    yielded = cx.temp(len(tets), 1, nl.int32)
    cx.issue('greater', yielded, equivalent, limit)
    excess = cx.binary('sub', equivalent, limit)
    cx.release(limit)
    denominator = cx.binary('scale', rigidity, 3.)
    cx.issue('add', denominator, denominator, slope)
    _release(cx, rigidity, slope)
    delta = emit_div(cx, excess, denominator)
    increment = cx.select(yielded, delta, 0.)
    _release(cx, excess, denominator, delta)
    total = cx.binary('add', history, increment)
    accumulated = cx.select(yielded, total, history)
    cx.release(total)
    numerator = cx.binary('scale', increment, 1.5)
    safe = cx.select(yielded, equivalent, 1.)
    factor = emit_div(cx, numerator, safe)
    _release(cx, numerator, safe)
    for index in range(9):
        cx.issue('mul', dev.cols(index), dev.cols(index), factor)
    cx.release(factor)
    updated = cx.binary('copy', plastic)
    stress = cx.binary('copy', trial)
    candidate = cx.temp(len(tets), 1)
    for index in range(9):
        correction = dev.cols(index)
        cx.issue('add', candidate, plastic.cols(index), correction)
        cx.issue('copy_if', updated.cols(index), candidate, yielded)
        cx.issue('mul', candidate, correction, twice)
        cx.issue('sub', candidate, trial.cols(index), candidate)
        cx.issue('copy_if', stress.cols(index), candidate, yielded)
    _release(cx, dev, twice, candidate)
    local = emit_force(cx, stress, valid, geometry)
    nodal = cx.binary('fill', displacement, 0.)
    for row, nodes in enumerate(tets.tolist()):
        for corner, node in enumerate(nodes):
            target = nodal.rows(node, 1)
            cx.issue('add', target, target, local.rows(row, 1).cols(3 * corner, 3))
    return strain, trial, equivalent, yielded, increment, stress, updated, accumulated, local, nodal


class PlasticityKernel(Kernel):
    def run(self, displacement, bulk, shear, yield_stress, hardening, plastic_strain,
            equivalent_plastic_strain, valid=True):
        count, rows = len(displacement), self.shapes[1][2]
        shape = (count, rows)
        if displacement.shape != (count, *self.shapes[0][2:]):
            raise ValueError('expected displacement (env, node, 3)')
        if plastic_strain.shape != (*shape, 3, 3) or equivalent_plastic_strain.shape != shape:
            raise ValueError('invalid history shape')
        materials = bulk, shear, yield_stress, hardening
        if any(field.shape != (rows,) for field in materials):
            raise ValueError('expected one material value per tetrahedron')
        if any(field.dtype != np.float32 for field in (*materials, displacement, plastic_strain,
                                                        equivalent_plastic_strain)):
            raise TypeError('expected float32 inputs')
        valid = np.broadcast_to(valid, shape)
        if valid.dtype != np.bool_:
            raise TypeError('expected boolean validity')
        fields = [np.broadcast_to(field, shape) for field in materials]
        for field in (*fields, equivalent_plastic_strain):
            active = field[valid]
            if not np.isfinite(active).all() or (active < 0).any():
                raise ValueError('expected finite nonnegative parameters and history')
        if (fields[1][valid] == 0).any():
            raise ValueError('expected positive shear modulus')
        values = displacement, *fields, plastic_strain, equivalent_plastic_strain, valid
        data = SimpleNamespace(nenv=count, **dict(zip(self.reads, values, strict=True)))
        matrix = (*shape, 3, 3)
        sizes = matrix, matrix, shape, shape, shape, matrix, matrix, shape, (*shape, 4, 3), displacement.shape
        result = FemPlasticity(*(np.zeros(size, bool if name == 'yielded' else np.float32)
                                 for name, size in zip(self.writes, sizes, strict=True)))
        if rows:
            width = 128 * self.G
            for batch, args in enumerate(self.batches(data)):
                for target, tile in zip(result, self.simulate_batch(*args), strict=True):
                    chunk = target[batch * width:(batch + 1) * width]
                    chunk[:] = tile.reshape(width, *target.shape[1:])[:len(chunk)]
        return result


def build(reference, tets, G=1):
    volume, inverse = _reference(reference, tets)
    rows = len(tets)
    gradients = inverse[:, :9]
    first = -gradients.reshape(rows, 3, 3).sum(axis=1)
    values = np.concatenate((first, gradients, -volume[:, None]), axis=1)
    cx = Context(G)
    inputs = (cx.temp(len(reference), 3), *(cx.temp(rows, 1) for _ in range(4)),
              cx.temp(rows, 9), cx.temp(rows, 1), cx.temp(rows, 1, nl.int32))
    geometry = cx.temp(rows, 13)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, geometry, tets))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(displacement, bulk, shear, yield_stress, hardening, plastic_strain, equivalent_plastic_strain, valid):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        ports = (displacement, bulk, shear, yield_stress, hardening, plastic_strain, equivalent_plastic_strain, valid)
        for index, port in enumerate(ports):
            nisa.dma_copy(dst=slots[index], src=port)
        nisa.dma_copy(dst=slots[8], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return PlasticityKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                            kernel, shapes[:8], (np.float32,) * 7 + (np.int32,))


def fem_plasticity(reference, tets, displacement, bulk, shear, yield_stress, hardening, plastic_strain,
                   equivalent_plastic_strain, valid=True, *, G=1):
    return build(reference, tets, G).run(displacement, bulk, shear, yield_stress, hardening, plastic_strain,
                                         equivalent_plastic_strain, valid)
