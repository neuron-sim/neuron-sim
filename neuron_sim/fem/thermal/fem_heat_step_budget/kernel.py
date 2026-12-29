"""Standalone explicit heat budget for a static tetrahedral reference mesh."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3, emit_mat_t_vec
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding


class FemHeatStepBudget(NamedTuple):
    invalid_tets: np.ndarray
    element_matrix: np.ndarray
    row_abs_sum: np.ndarray
    spectral_bound: np.ndarray
    stable_dt: np.ndarray
    required_substeps: np.ndarray
    substeps: np.ndarray
    substep_dt: np.ndarray
    insufficient: np.ndarray


BINDING = Binding('fem_heat_step_budget', ('axes', 'conductivity', 'nodal_capacity', 'dt', 'max_substeps', 'fixed'),
                  FemHeatStepBudget._fields[1:])
RADIX = 1 << 21


def _geometry(reference, tets):
    if reference.ndim != 2 or reference.shape[1] != 3 or not np.isfinite(reference).all():
        raise ValueError('expected finite reference (node, 3)')
    if reference.dtype != np.float32:
        raise TypeError('expected float32 reference')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tets (tet, 4)')
    if (tets < 0).any() or (tets >= len(reference)).any():
        raise IndexError('tetrahedron node index out of bounds')
    edges = reference[tets[:, 1:]] - reference[tets[:, :1]]
    left, right = edges[:, [1, 2, 0]], edges[:, [2, 0, 1]]
    cofactors = np.stack([left[..., head] * right[..., tail] - left[..., tail] * right[..., head]
                          for head, tail in ((1, 2), (2, 0), (0, 1))], axis=-1)
    determinant = (edges[:, 0] * cofactors[:, 0]).sum(axis=1)
    invalid = determinant == 0
    inverse = cofactors / (determinant + invalid)[:, None, None]
    inverse[invalid] = 0
    geometry = np.zeros((max(1, len(tets)), 13), np.float32)
    geometry[:len(tets), :3] = -inverse.sum(axis=1)
    geometry[:len(tets), 3:12] = inverse.reshape(len(tets), 9)
    geometry[:len(tets), 12] = abs(determinant) / 6
    return geometry, invalid


def _elements(cx, geometry, axes, conductivity):
    projected = [emit_mat_t_vec(cx, axes, geometry.cols(3 * node, 3)) for node in range(4)]
    matrix = cx.temp(axes.shape[0], 16)
    for row, gradient in enumerate(projected):
        weighted = cx.binary('mul', gradient, conductivity)
        for column, other in enumerate(projected):
            entry = emit_dot3(cx, weighted, other)
            cx.issue('mul', matrix.cols(4 * row + column), entry, geometry.cols(12))
            cx.release(entry)
        cx.release(weighted)
    _release(cx, *projected)
    return matrix


def _inverse(cx, value, active, default=0.):
    return emit_recip_or(cx, value, active, default, seed=lambda ctx, src: ctx.binary('recip_exact', src), steps=0)


def _rows(cx, tets, matrix, capacity, fixed):
    """Group static node pairs, summing dynamic signed terms before taking magnitudes."""
    pairs = {}
    for tet, nodes in enumerate(tets.tolist()):
        local = matrix.rows(tet, 1)
        for row, node in enumerate(nodes):
            for column, neighbor in enumerate(nodes):
                pairs.setdefault((node, neighbor), []).append(local.cols(4 * row + column))
    total = cx.binary('fill', capacity, 0.)
    free = cx.binary('greater', capacity, total)
    cx.issue('copy_if', free, total, fixed)
    for (node, neighbor), terms in sorted(pairs.items()):
        entry = cx.binary('copy', terms[0])
        for term in terms[1:]:
            cx.issue('add', entry, entry, term)
        cx.issue('abs', entry, entry)
        contribution = cx.select(free.cols(neighbor), entry, 0.)
        target = total.cols(node)
        cx.issue('add', target, target, contribution)
        _release(cx, entry, contribution)
    inverse = _inverse(cx, capacity, free)
    cx.issue('mul', total, total, inverse)
    rows = cx.select(free, total, 0.)
    _release(cx, inverse, total, free)
    return rows


def _round(cx, value, up):
    integer = cx.temp(1, 1, nl.int32)
    cx.issue('copy', integer, value)
    rounded = cx.binary('copy', integer)
    cx.release(integer)
    if up:
        correction = cx.binary('greater', value, rounded)
        cx.issue('add', rounded, rounded, correction)
    else:
        correction = cx.binary('greater', rounded, value)
        cx.issue('sub', rounded, rounded, correction)
    cx.release(correction)
    return rounded


def _allocate(cx, required, budget):
    """Compare three base-2**21 digits so even large int64 limits remain exact."""
    digits = cx.temp(1, 3)
    remainder = cx.binary('copy', required)
    for index, weight in enumerate((RADIX**2, RADIX)):
        scaled = cx.binary('scale', remainder, 1. / weight)
        digit = _round(cx, scaled, False)
        cx.issue('copy', digits.cols(index), digit)
        cx.issue('scale', scaled, digit, float(weight))
        cx.issue('sub', remainder, remainder, scaled)
        _release(cx, scaled, digit)
    cx.issue('copy', digits.cols(2), remainder)
    cx.release(remainder)
    short = cx.binary('fill', required, 0.)
    for index in (2, 1, 0):
        need, limit = digits.cols(index), budget.cols(index)
        less = cx.binary('greater', limit, need)
        more = cx.binary('greater', need, limit)
        cx.issue('copy_if', short, more, less)
        cx.issue('copy_if', short, more, more)
        _release(cx, less, more)
    for index in range(3):
        cx.issue('copy_if', digits.cols(index), budget.cols(index), short)
    active = cx.temp(1, 1)
    cx.issue('sum_cols', active, digits)
    cx.issue('ge', active, active, 1.)
    return digits, short, active


def emit(cx, tets, geometry, axes, conductivity, capacity, dt, budget, fixed):
    matrix = _elements(cx, geometry, axes, conductivity)
    rows = _rows(cx, tets, matrix, capacity, fixed)
    negative = cx.binary('neg', rows)
    bound = cx.temp(1, 1)
    cx.issue('min_cols', bound, negative)
    cx.issue('neg', bound, bound)
    cx.release(negative)
    zero = cx.binary('fill', dt, 0.)
    limited = cx.binary('greater', bound, zero)
    stable = _inverse(cx, bound, limited, float('inf'))
    cx.issue('scale', stable, stable, 2.)
    ratio = cx.binary('scale', bound, .5)
    cx.issue('mul', ratio, ratio, dt)
    rounded = _round(cx, ratio, True)
    large = cx.binary('ge', ratio, 2.**23)
    cx.issue('copy_if', rounded, ratio, large)
    positive = cx.binary('greater', dt, zero)
    missing = cx.binary('greater', positive, rounded)
    cx.issue('copy_if', rounded, positive, missing)
    _release(cx, zero, limited, large, positive, missing, ratio)
    allocated, short, active = _allocate(cx, rounded, budget)
    step = _inverse(cx, rounded, active)
    cx.issue('mul', step, step, dt)
    cx.release(active)
    return matrix, rows, bound, stable, rounded, allocated, step, short


@dataclass(kw_only=True)
class HeatKernel(Kernel):
    invalid_tets: np.ndarray
    nodes: int

    def run(self, axes, conductivity, nodal_capacity, dt, max_substeps, *, fixed=False, launch=None):
        """Pack independent frames, launch physical batches and restore logical shapes."""
        if nodal_capacity.ndim != 2 or nodal_capacity.shape[1] != self.nodes:
            raise ValueError('expected nodal_capacity (env, node)')
        if nodal_capacity.dtype != np.float32:
            raise TypeError('expected float32 capacity')
        envs, count = len(nodal_capacity), len(self.invalid_tets)
        axes = np.broadcast_to(np.asarray(axes, np.float32), (envs, count, 3, 3))
        conductivity = np.broadcast_to(np.asarray(conductivity, np.float32), (envs, count, 3))
        dt = np.broadcast_to(np.asarray(dt, np.float32), (envs,))
        fixed = np.broadcast_to(fixed, nodal_capacity.shape)
        budget = np.broadcast_to(max_substeps, (envs,))
        if fixed.dtype != np.bool_ or budget.dtype.kind not in 'iu':
            raise TypeError('expected boolean fixed and integer max_substeps')
        if not all(np.isfinite(field).all() for field in (axes, conductivity, nodal_capacity, dt)):
            raise ValueError('expected finite inputs')
        if any((field < 0).any() for field in (conductivity, nodal_capacity, dt, budget)):
            raise ValueError('expected nonnegative conductivity, capacity, dt and budget')
        for column in range(3):
            for other in range(column + 1):
                dot = (axes[..., column] * axes[..., other]).sum(axis=-1)
                if (abs(dot - (column == other)) > 16 * np.finfo(np.float32).eps).any():
                    raise ValueError('expected orthonormal material axes')
        budget = budget.clip(max=2**63 - 1).astype(np.int64)
        digits = np.stack([budget // weight % RADIX for weight in (RADIX**2, RADIX, 1)], axis=1)
        if not count:
            axes, conductivity = np.zeros((envs, 1, 9), np.float32), np.zeros((envs, 1, 3), np.float32)
        if not self.nodes:
            nodal_capacity, fixed = np.zeros((envs, 1), np.float32), np.ones((envs, 1), bool)
        data = SimpleNamespace(nenv=envs, axes=axes, conductivity=conductivity, nodal_capacity=nodal_capacity,
                               dt=dt, max_substeps=digits, fixed=fixed)
        outputs = [np.empty((envs, width), np.float32) for width in (16 * max(count, 1), max(self.nodes, 1),
                                                                    1, 1, 1, 3, 1, 1)]
        width = 128 * self.G
        for index, args in enumerate(self.batches(data)):
            batch = (launch or self.simulate_batch)(*args)
            for output, value in zip(outputs, batch, strict=True):
                chunk = output[index * width:(index + 1) * width]
                chunk[:] = value.reshape(width, -1)[:len(chunk)]
        matrix, rows, bound, stable, required, allocated, step, short = outputs
        if not np.isfinite(required).all() or (required >= 2**63).any():
            raise OverflowError('required substeps exceed int64 range')
        high, middle, low = allocated.astype(np.int64).T
        return FemHeatStepBudget(self.invalid_tets.copy(), matrix[:, :16 * count].reshape(envs, count, 4, 4),
                                 rows[:, :self.nodes], bound[:, 0], stable[:, 0], required[:, 0].astype(np.int64),
                                 (high * RADIX + middle) * RADIX + low, step[:, 0], short[:, 0].astype(bool))


def build(reference, tets, G=1):
    values, invalid = _geometry(reference, tets)
    cx = Context(G)
    count, nodes = len(values), max(1, len(reference))
    inputs = (cx.temp(count, 9), cx.temp(count, 3), cx.temp(1, nodes), cx.temp(1, 1), cx.temp(1, 3),
              cx.temp(1, nodes, nl.int32))
    geometry = cx.temp(count, 13)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets, geometry, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + 1 + len(outputs)

    @nki.jit
    def kernel(axes, conductivity, nodal_capacity, dt, max_substeps, fixed):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((axes, conductivity, nodal_capacity, dt, max_substeps, fixed)):
            nisa.dma_copy(dst=slots[index], src=source)
        nisa.dma_copy(dst=slots[6], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    return HeatKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                      kernel, shapes[:6], (np.float32,) * 5 + (np.int32,), invalid_tets=invalid, nodes=len(reference))


def fem_heat_step_budget(reference, tets, axes, conductivity, nodal_capacity, dt, max_substeps, *, fixed=False, G=1):
    return build(reference, tets, G).run(axes, conductivity, nodal_capacity, dt, max_substeps, fixed=fixed)
