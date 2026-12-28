"""Resident Jacobi XPBD projection for angles between directed particle pairs, each row scaled by its particles'
row count."""

from math import isfinite, pi
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as pbd_velocity_recovery
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding


class VectorAngleLimits(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    angle: np.ndarray
    violation: np.ndarray
    solvable: np.ndarray


BINDING = Binding('pbd_vector_angle_limits',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'lower', 'upper',
                   'compliance', 'valid', 'constraint_valid'), VectorAngleLimits._fields)


def _predict(cx):
    fields = cx.fields
    mass = fields['inv_mass']
    zero = cx.binary('fill', mass, 0.)
    positive = cx.binary('greater', mass, zero)
    cx.release(zero)
    dynamic = cx.select(fields['valid'], positive, 0.)
    cx.release(positive)
    step = fields['timestep']
    work = cx.binary('mul_rows', fields['acceleration'], step)
    cx.issue('add', work, fields['velocity'], work)
    cx.issue('mul_rows', work, work, step)
    cx.issue('add', work, fields['position'], work)
    predicted = fields['predicted_position']
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), fields['position'].cols(axis), fields['valid'])
        cx.issue('copy_if', predicted.cols(axis), work.cols(axis), dynamic)
    cx.release(dynamic)
    cx.release(work)


def _scale(cx, vector, factor):
    for axis in range(3):
        cx.issue('mul', vector.cols(axis), vector.cols(axis), factor)


def _geometry(cx, position, nodes):
    start, first, origin, second = [conv.gather_static(cx, position, indices) for indices in nodes.T]
    cx.issue('sub', first, first, start)
    cx.issue('sub', second, second, origin)
    cx.release(start)
    cx.release(origin)
    normal = emit_cross(cx, first, second)
    squared = emit_dot3(cx, normal, normal)
    zero = cx.binary('fill', squared, 0.)
    regular = cx.binary('greater', squared, zero)
    cx.release(zero)
    safe = cx.select(regular, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    _scale(cx, normal, inverse)
    sine = cx.binary('mul', squared, inverse)
    cx.release(squared)
    cx.release(inverse)
    cosine = emit_dot3(cx, first, second)
    cx.issue('offset', cosine, cosine, 0.)
    angle = emit_atan2(cx, sine, cosine)
    cx.release(sine)
    cx.release(cosine)
    gradients = []
    for edge, derivative in ((first, emit_cross(cx, first, normal)), (second, emit_cross(cx, normal, second))):
        length2 = emit_dot3(cx, edge, edge)
        cx.release(edge)
        safe = cx.select(regular, length2, 1.)
        cx.release(length2)
        factor = emit_recip(cx, safe, exact=True)
        cx.release(safe)
        cx.issue('mul', factor, factor, regular)
        _scale(cx, derivative, factor)
        cx.release(factor)
        gradients.extend((cx.binary('neg', derivative), derivative))
    cx.release(regular)
    cx.release(normal)
    for row, endpoints in enumerate(nodes):
        for right in (2, 3):
            for left in (0, 1):
                if endpoints[left] == endpoints[right]:
                    dst, src = gradients[left].rows(row, 1), gradients[right].rows(row, 1)
                    cx.issue('add', dst, dst, src)
                    cx.issue('fill', src, src, 0.)
                    break
    return angle, gradients


def _residual(cx, value, lower, upper):
    below = cx.binary('greater', lower, value)
    above = cx.binary('greater', value, upper)
    clipped = cx.select(below, lower, value)
    cx.issue('copy_if', clipped, upper, above)
    cx.release(below)
    cx.release(above)
    cx.issue('sub', clipped, value, clipped)
    return clipped


def _row_scale(cx, position, nodes, solvable):
    """Scale of each row: one over the largest count of solvable rows among its particles; a slot of the second pair
    that repeats a particle of the first pair is not counted again, as in the reference."""
    count = cx.binary('fill', position.cols(0), 0.)
    slots = [[int(node) for index, node in enumerate(row) if index < 2 or node not in row[:2]] for row in nodes]
    emit_count(cx, count, solvable, slots)
    scale = emit_row_scale(cx, count, nodes)
    cx.release(count)
    return scale


def _commit(cx, position, nodes, gradients, weights, delta):
    """Move each particle by the sum of its rows' (already scaled) corrections."""
    total = cx.binary('fill', position, 0.)
    for gradient, weight in zip(gradients, weights, strict=True):
        factor = cx.binary('mul', weight, delta)
        _scale(cx, gradient, factor)
        cx.release(factor)
    for row, endpoints in enumerate(nodes):
        for node, gradient in zip(endpoints, gradients, strict=True):
            target = total.rows(int(node), 1)
            cx.issue('add', target, target, gradient.rows(row, 1))
    updated = cx.binary('add', position, total)
    magnitude = cx.binary('abs', total)
    cx.issue('fill', total, total, 0.)
    changed = cx.binary('greater', magnitude, total)
    cx.issue('copy_if', position, updated, changed)
    for tile in (total, magnitude, updated, changed):
        cx.release(tile)


def _project(cx, nodes, iterations):
    fields = cx.fields
    position, multiplier = fields['position'], fields['multiplier']
    active = cx.binary('copy', fields['constraint_valid'])
    for indices in nodes.T:
        valid = conv.gather_static(cx, fields['valid'], indices)
        cx.issue('mul', active, active, valid)
        cx.release(valid)
    weights = []
    for indices in nodes.T:
        mass = conv.gather_static(cx, fields['inv_mass'], indices)
        weights.append(cx.select(active, mass, 0.))
        cx.release(mass)
    lower, upper, soft = [cx.select(active, fields[name], 0.) for name in ('lower', 'upper', 'compliance')]
    step = fields['timestep'].cols(0)
    squared = cx.binary('mul', step, step)
    denominator = cx.binary('fill', soft, 1.)
    cx.issue('mul_rows', denominator, denominator, squared)
    alpha = emit_div(cx, soft, denominator, exact=True)
    for tile in (squared, denominator, soft):
        cx.release(tile)
    cx.issue('fill', multiplier, multiplier, 0.)
    for iteration in range(iterations + 1):
        angle, gradients = _geometry(cx, position, nodes)
        response = cx.binary('fill', angle, 0.)
        for gradient, weight in zip(gradients, weights, strict=True):
            term = emit_dot3(cx, gradient, gradient)
            cx.issue('mul', term, term, weight)
            cx.issue('add', response, response, term)
            cx.release(term)
        zero = cx.binary('fill', response, 0.)
        solvable = cx.binary('greater', response, zero)
        cx.release(zero)
        if iteration == iterations:
            residual = _residual(cx, angle, lower, upper)
            for name, source in (('angle', angle), ('violation', residual)):
                cx.issue('fill', fields[name], fields[name], 0.)
                cx.issue('copy_if', fields[name], source, active)
            cx.issue('copy', fields['solvable'], solvable)
            cx.release(residual)
        else:
            free = cx.binary('mul', response, multiplier)
            cx.issue('sub', free, angle, free)
            cx.issue('add', response, response, alpha)
            safe = cx.select(solvable, response, 1.)
            # A row's change toward each bound is scaled by the reciprocal of the largest solvable-row count among its
            # particles before the sign clamp, for the multiplier and the motion alike.
            scale = _row_scale(cx, position, nodes, solvable)
            trials = []
            for bound in (lower, upper):
                gap = cx.binary('sub', bound, free)
                trial = emit_div(cx, gap, safe, exact=True)
                cx.release(gap)
                cx.issue('sub', trial, trial, multiplier)
                cx.issue('mul', trial, trial, scale)
                cx.issue('add', trial, trial, multiplier)
                trials.append(trial)
            for tile in (free, safe, scale):
                cx.release(tile)
            low, high = trials
            zero = cx.binary('fill', low, 0.)
            pushing = cx.binary('greater', low, zero)
            updated = cx.select(pushing, low, 0.)
            cx.issue('greater', pushing, zero, high)
            pulling = cx.select(pushing, high, 0.)
            cx.issue('add', updated, updated, pulling)
            for tile in (zero, pushing, pulling, low, high):
                cx.release(tile)
            gated = cx.select(solvable, updated, 0.)
            cx.release(updated)
            delta = cx.binary('sub', gated, multiplier)
            cx.issue('copy', multiplier, gated)
            cx.release(gated)
            _commit(cx, position, nodes, gradients, weights, delta)
            cx.release(delta)
        for tile in (angle, response, solvable, *gradients):
            cx.release(tile)
    for tile in (active, lower, upper, alpha, *weights):
        cx.release(tile)


def emit(cx, nodes, iterations):
    fields = cx.fields
    _predict(cx)
    fields['original_position'] = fields['position']
    fields['position'] = cx.binary('copy', fields['predicted_position'])
    _project(cx, nodes, iterations)
    fields['projected_position'] = fields['position']
    fields['velocity'] = cx.temp(*fields['position'].shape)
    pbd_velocity_recovery.emit(cx, None, ())


def _topology(endpoints, nparticle, iterations):
    nodes = np.asarray(endpoints)
    if (nodes.ndim != 2 or nodes.shape[1] != 4 or nodes.dtype.kind not in 'iu'
            or any(not 0 <= int(node) < nparticle for node in nodes.flat)):
        raise ValueError('expected four in-range particle indices per constraint')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    return nodes


def build(endpoints, nparticle, iterations, G=1):
    """Specialize a nonempty physical batch; the launcher pads empty constraint sets."""
    nodes = _topology(endpoints, nparticle, iterations)
    if not len(nodes):
        raise ValueError('physical kernel requires at least one constraint slot')
    cx = conv.Context(G)
    for name in (*BINDING.reads, 'predicted_position', *BINDING.writes[3:]):
        rows = nparticle if name in ('position', 'velocity', 'acceleration', 'inv_mass', 'valid',
                                     'predicted_position') else len(nodes)
        width = 3 if name in ('timestep', 'position', 'velocity', 'acceleration', 'predicted_position') else 1
        dtype = nl.int32 if name in ('valid', 'constraint_valid', 'solvable') else nl.float32
        cx.fields[name] = cx.temp(1 if name == 'timestep' else rows, width, dtype)
    emit(cx, nodes, int(iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def angle_kernel(timestep, position, velocity, acceleration, inv_mass, lower, upper, compliance,
                     valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, lower, upper,
                                       compliance, valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       angle_kernel, shapes[:count], (np.float32,) * 8 + (np.int32,) * 2)


def pbd_vector_angle_limits(timestep, position, velocity, acceleration, inv_mass, lower, upper, compliance,
                            endpoints, valid, constraint_valid, iterations):
    """Validate and batch float32 particle state without precomputing constraint physics."""
    nenv, particles = valid.shape
    nodes = _topology(endpoints, particles, iterations)
    count = len(nodes)
    step = np.asarray(timestep, np.float32)
    if step.ndim or not isfinite(step) or step <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if (any(field.shape != (nenv, particles, 3) for field in (position, velocity, acceleration))
            or inv_mass.shape != valid.shape
            or any(field.shape != (nenv, count) for field in (lower, upper, compliance, constraint_valid))):
        raise ValueError('inconsistent particle or constraint shapes')
    if (valid.dtype != bool or constraint_valid.dtype != bool or any(field.dtype != np.float32 for field in
            (position, velocity, acceleration, inv_mass, lower, upper, compliance))):
        raise TypeError('expected float32 inputs and boolean masks')
    if any(not isfinite(mass) or mass < 0 for mass in inv_mass[valid]):
        raise ValueError('expected finite nonnegative inverse masses')
    for env, row in zip(*constraint_valid.nonzero(), strict=True):
        if valid[env, nodes[row]].all() and not (0 <= lower[env, row] <= upper[env, row] <= np.float32(pi)
                                                and 0 <= compliance[env, row] < float('inf')):
            raise ValueError('expected ordered angle limits and finite nonnegative compliance')
    if not nenv or not particles:
        return VectorAngleLimits(position.copy(), position.copy(), velocity.copy(), lower.copy(), lower.copy(),
                                 lower.copy(), constraint_valid.copy())
    if not count:
        nodes = np.zeros((1, 4), np.int32)
        lower = upper = compliance = np.zeros((nenv, 1), np.float32)
        constraint_valid = np.zeros((nenv, 1), bool)
    kernel = build(nodes, particles, iterations)
    data = SimpleNamespace(nenv=nenv, timestep=np.broadcast_to(step, (nenv, 3)), position=position,
                           velocity=velocity, acceleration=acceleration, inv_mass=inv_mass, lower=lower,
                           upper=upper, compliance=compliance, valid=valid, constraint_valid=constraint_valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    arrays = [np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:nenv] for parts in zip(*batches, strict=True)]
    return VectorAngleLimits(*arrays[:3], *(field[:, :count, 0] for field in arrays[3:6]),
                             arrays[6][:, :count, 0].astype(bool))
