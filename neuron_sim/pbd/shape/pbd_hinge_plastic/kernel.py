"""Resident Jacobi bending sweeps, each hinge scaled by its nodes' hinge count, with continuous angles and plastic
memory."""

from math import pi, tau
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.pbd.core.pbd_predict import kernel as pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as pbd_velocity_recovery
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding

BINDING = Binding('pbd_hinge_plastic',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid', 'rest_angle',
                   'yield_min', 'yield_max', 'compliance', 'constraint_valid', 'identity', 'old_identity',
                   'old_active', 'old_angle', 'old_rest', 'reset'),
                  ('predicted_position', 'projected_position', 'new_velocity', 'multiplier', 'plastic_increment',
                   'responsive', 'active', 'angle', 'target'))


class HingeHistory(NamedTuple):
    hinge_id: np.ndarray
    hinges: np.ndarray
    active: np.ndarray
    angle: np.ndarray
    rest_angle: np.ndarray


class PlasticHingeStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    plastic_increment: np.ndarray
    responsive: np.ndarray
    history: HingeHistory


def _release(cx, *tiles):
    for tile in tiles:
        cx.release(tile)


def _scaled(cx, vector, factor):
    result = cx.temp(*vector.shape)
    for axis in range(3):
        cx.issue('mul', result.cols(axis), vector.cols(axis), factor)
    return result


def _lift(cx, principal, previous):
    """Undo nearest-even cast rounding before applying the half-open seam rule."""
    delta = cx.binary('sub', principal, previous)
    magnitude = cx.binary('abs', delta)
    cx.issue('scale', magnitude, magnitude, 1 / tau)
    integer = cx.temp(*delta.shape, nl.int32)
    cx.issue('copy', integer, magnitude)
    estimate = cx.binary('copy', integer)
    overshoot = cx.binary('greater', estimate, magnitude)
    cx.issue('sub', estimate, estimate, overshoot)
    reverse = cx.binary('lt', delta, 0.)
    signed = cx.binary('neg', estimate)
    cx.issue('copy_if', estimate, signed, reverse)
    _release(cx, magnitude, overshoot, signed, reverse, integer)
    removed = cx.binary('scale', estimate, tau)
    cx.issue('sub', delta, delta, removed)
    positive = cx.binary('ge', delta, pi)
    negative = cx.binary('lt', delta, -pi)
    cx.issue('add', estimate, estimate, positive)
    cx.issue('sub', estimate, estimate, negative)
    cx.issue('scale', removed, estimate, tau)
    cx.issue('sub', principal, principal, removed)
    _release(cx, delta, estimate, removed, positive, negative)


def _geometry(cx, nodes, weights, enabled):
    fields = cx.fields
    origin, edge, left, right = [conv.gather_static(cx, fields['projected_position'], ids) for ids in nodes.T]
    for arm in (edge, left, right):
        cx.issue('sub', arm, arm, origin)
    cx.release(origin)
    normals = emit_cross(cx, edge, left), emit_cross(cx, right, edge)
    squares = [emit_dot3(cx, vector, vector) for vector in (edge, *normals)]
    zero = cx.binary('fill', enabled, 0.)
    valid = cx.binary('copy', enabled)
    for square in squares:
        positive = cx.binary('greater', square, zero)
        finite = cx.binary('lt', square, float('inf'))
        cx.issue('mul', valid, valid, positive)
        cx.issue('mul', valid, valid, finite)
        _release(cx, positive, finite)
    length_sq, *areas = [cx.select(valid, square, 1.) for square in squares]
    _release(cx, *squares)
    inverse = emit_rsqrt(cx, length_sq)
    length = cx.binary('mul', length_sq, inverse)
    cross = emit_cross(cx, *normals)
    sine = emit_dot3(cx, cross, edge)
    cx.issue('mul', sine, sine, inverse)
    cosine = emit_dot3(cx, *normals)
    principal = emit_atan2(cx, sine, cosine)
    _release(cx, inverse, cross, sine, cosine)
    _lift(cx, principal, fields['angle'])

    cx.issue('neg', length, length)
    reciprocal = emit_recip(cx, length_sq)
    start, end = (cx.binary('fill', edge, 0.) for _ in range(2))
    tips = []
    for arm, normal, area in zip((left, right), normals, areas, strict=True):
        factor = emit_div(cx, length, area)
        tip = _scaled(cx, normal, factor)
        tips.append(tip)
        fraction = emit_dot3(cx, arm, edge)
        cx.issue('mul', fraction, fraction, reciprocal)
        term = _scaled(cx, tip, fraction)
        cx.issue('sub', end, end, term)
        cx.release(term)
        cx.issue('offset', fraction, fraction, -1.)
        term = _scaled(cx, tip, fraction)
        cx.issue('add', start, start, term)
        _release(cx, arm, normal, area, factor, fraction, term)
    _release(cx, length, reciprocal, length_sq, edge)
    gradients = (start, end, *tips)
    response = cx.binary('fill', valid, 0.)
    for weight, gradient in zip(weights, gradients, strict=True):
        term = emit_dot3(cx, gradient, gradient)
        cx.issue('mul', term, term, weight)
        cx.issue('add', response, response, term)
        cx.release(term)
    usable = cx.binary('greater', response, zero)
    cx.issue('mul', usable, usable, valid)
    cx.issue('copy_if', fields['angle'], principal, usable)
    _release(cx, valid, principal, zero)
    return usable, gradients, response


def _yield(cx, usable):
    fields = cx.fields
    cx.issue('copy', fields['responsive'], usable)
    trial = cx.binary('sub', fields['angle'], fields['target'])
    clipped = cx.binary('copy', trial)
    low = cx.binary('greater', fields['yield_min'], trial)
    high = cx.binary('greater', trial, fields['yield_max'])
    cx.issue('copy_if', clipped, fields['yield_min'], low)
    cx.issue('copy_if', clipped, fields['yield_max'], high)
    cx.issue('sub', trial, trial, clipped)
    increment = fields['plastic_increment']
    cx.issue('fill', increment, increment, 0.)
    cx.issue('copy_if', increment, trial, usable)
    cx.issue('add', trial, fields['target'], increment)
    cx.issue('copy_if', fields['target'], trial, usable)
    _release(cx, trial, clipped, low, high)


def _project(cx, nodes, weights, alpha, solve, gradients, response):
    fields = cx.fields
    accumulated = fields['multiplier']
    residual = cx.binary('sub', fields['target'], fields['angle'])
    elastic = cx.binary('mul', alpha, accumulated)
    cx.issue('sub', residual, residual, elastic)
    cx.issue('add', response, response, alpha)
    safe = cx.select(solve, response, 1.)
    quotient = emit_div(cx, residual, safe)
    change = cx.select(solve, quotient, 0.)
    # A hinge's change is scaled by the reciprocal of the largest solved-hinge count among its nodes, for the
    # multiplier and the motion alike: a plain sum over-shoots by up to a node's hinge count, a divergent iteration.
    count = cx.binary('fill', fields['inv_mass'], 0.)
    emit_count(cx, count, solve, nodes)
    factor = emit_row_scale(cx, count, nodes)
    cx.release(count)
    cx.issue('mul', change, change, factor)
    cx.release(factor)
    cx.issue('add', accumulated, accumulated, change)
    _release(cx, residual, elastic, response, safe, quotient)
    position = fields['projected_position']
    total = cx.binary('fill', position, 0.)
    moves = []
    for gradient, weight in zip(gradients, weights, strict=True):
        scale = cx.binary('mul', weight, change)
        move = _scaled(cx, gradient, scale)
        cx.issue('fill', gradient, gradient, 0.)
        for axis in range(3):
            cx.issue('copy_if', gradient.cols(axis), move.cols(axis), solve)
        moves.append(gradient)
        _release(cx, move, scale)
    for slot, ends in enumerate(nodes):
        for node, move in zip(ends, moves, strict=True):
            row = total.rows(int(node), 1)
            cx.issue('add', row, row, move.rows(slot, 1))
    updated = cx.binary('add', position, total)
    magnitude = cx.binary('abs', total)
    zero = cx.binary('fill', total, 0.)
    changed = cx.binary('greater', magnitude, zero)
    cx.issue('copy_if', position, updated, changed)
    _release(cx, *moves, total, change, updated, magnitude, zero, changed)


def _initialize(cx, nodes):
    fields = cx.fields
    active = fields['active']
    cx.issue('copy', active, fields['constraint_valid'])
    weights = []
    for indices in nodes.T:
        mask = conv.gather_static(cx, fields['valid'], indices)
        cx.issue('mul', active, active, mask)
        cx.release(mask)
        weights.append(conv.gather_static(cx, fields['inv_mass'], indices))
    difference = cx.binary('sub', fields['identity'], fields['old_identity'])
    cx.issue('abs', difference, difference)
    distance = cx.temp(len(nodes), 1)
    cx.issue('sum_cols', distance, difference)
    keep = cx.binary('le', distance, 0.)
    for mask in (active, fields['old_active']):
        retained = cx.select(mask, keep, 0.)
        cx.release(keep)
        keep = retained
    clear = cx.binary('fill', keep, 0.)
    cx.issue('copy_if', keep, clear, fields['reset'])
    for name, old in (('angle', 'old_angle'), ('target', 'old_rest')):
        cx.issue('copy', fields[name], fields['rest_angle'])
        cx.issue('copy_if', fields[name], fields[old], keep)
    _release(cx, difference, distance, keep, clear)
    return weights


def emit(cx, model, constants):
    particles, nodes, iterations, substeps = model
    fields = cx.fields
    weights = _initialize(cx, nodes)
    count = cx.binary('fill', fields['timestep'], float(substeps))
    step = emit_div(cx, fields['timestep'], count)
    square = cx.binary('mul', step, step)
    divisor = cx.binary('fill', fields['compliance'], 1.)
    cx.issue('mul_rows', divisor, divisor, square.cols(0))
    compliance = cx.select(fields['active'], fields['compliance'], 0.)
    alpha = emit_div(cx, compliance, divisor)
    _release(cx, count, square, divisor, compliance)
    zero = cx.binary('fill', fields['inv_mass'], 0.)
    unit = cx.binary('greater', fields['inv_mass'], zero)
    cx.release(zero)
    gravity = cx.binary('fill', step, 0.)
    original, speed = cx.temp(particles, 3), cx.temp(particles, 3)
    dynamic, fixed = cx.temp(particles, 1, nl.int32), cx.temp(particles, 1, nl.int32)
    position, velocity = fields['position'], fields['velocity']
    for _ in range(substeps):
        cx.fields = dict(fields, timestep=step, position=position, velocity=velocity, inv_mass=unit,
                         force=fields['acceleration'], gravity=gravity, original_position=original,
                         predicted_velocity=speed, dynamic=dynamic, fixed=fixed)
        pbd_predict.emit(cx, particles, ())
        cx.fields = fields
        position, velocity = fields['projected_position'], fields['new_velocity']
        cx.issue('copy', position, fields['predicted_position'])
        cx.issue('fill', fields['multiplier'], fields['multiplier'], 0.)
        for sweep in range(iterations + 1):
            enabled = fields['active'] if sweep == 0 else fields['responsive']
            solve, gradients, response = _geometry(cx, nodes, weights, enabled)
            if sweep == 0:
                _yield(cx, solve)
            if sweep < iterations:
                _project(cx, nodes, weights, alpha, solve, gradients, response)
            else:
                _release(cx, *gradients, response)
            cx.release(solve)
        cx.fields = dict(fields, timestep=step, original_position=original, velocity=velocity)
        pbd_velocity_recovery.emit(cx, particles, ())
        cx.fields = fields
    _release(cx, *weights, step, alpha, unit, gravity, original, speed, dynamic, fixed)


def build(m, G=1):
    """Specialize only particle count, ordered topology, sweep and substep counts."""
    particles, nodes, iterations, substeps = m
    if nodes.ndim != 2 or nodes.shape[1] != 4 or nodes.dtype.kind not in 'iu':
        raise ValueError('expected integer hinge quadruples')
    if (nodes < 0).any() or (nodes >= particles).any():
        raise ValueError('particle index out of range')
    for count, minimum in ((iterations, 0), (substeps, 1)):
        if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < minimum:
            raise ValueError('invalid sweep or substep count')
    cx = conv.Context(G)
    vectors = ('position', 'velocity', 'acceleration', *BINDING.writes[:3])
    integers = ('valid', 'constraint_valid', 'identity', 'old_identity', 'old_active', 'reset', 'responsive', 'active')
    for name in (*BINDING.reads, *BINDING.writes):
        if name == 'timestep':
            shape = (1, 3)
        elif name in vectors:
            shape = (particles, 3)
        elif name in ('valid', 'inv_mass'):
            shape = (particles, 1)
        else:
            shape = (len(nodes), 8 if name in ('identity', 'old_identity') else 1)
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integers else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def hinge_kernel(timestep, position, velocity, acceleration, inv_mass, valid, rest_angle, yield_min,
                     yield_max, compliance, constraint_valid, identity, old_identity, old_active, old_angle,
                     old_rest, reset):
        args = (timestep, position, velocity, acceleration, inv_mass, valid, rest_angle, yield_min, yield_max,
                compliance, constraint_valid, identity, old_identity, old_active, old_angle, old_rest, reset)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return tuple(result)

    input_types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       hinge_kernel, shapes[:inputs], input_types)


def _identity(ids, nodes):
    words = np.ascontiguousarray(ids, dtype=np.uint64).view(np.uint16).reshape(*ids.shape, 4)
    return np.concatenate((words, np.broadcast_to(nodes, words.shape)), axis=-1).astype(np.int32)


def pbd_hinge_plastic(timestep, position, velocity, acceleration, inv_mass, rest_angle, yield_min, yield_max,
                      compliance, hinges, valid, constraint_valid, iterations, substeps, hinge_id, *, history=None,
                      reset=False, kernel=None, launch=None):
    """Pack one frame; a supplied kernel must match (P, hinges, iterations, substeps)."""
    envs, particles, width = position.shape
    shape = envs, len(hinges)
    if width != 3 or velocity.shape != position.shape or acceleration.shape != position.shape:
        raise ValueError('expected matching particle vectors')
    if inv_mass.shape != position.shape[:2] or valid.shape != inv_mass.shape or valid.dtype != np.bool_:
        raise ValueError('expected per-particle mass and validity')
    if constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected boolean constraint mask')
    materials = rest_angle, yield_min, yield_max, compliance
    if any(field.shape != shape for field in materials):
        raise ValueError('expected per-hinge materials')
    if any(field.dtype != np.float32 for field in (position, velocity, acceleration, inv_mass, *materials)):
        raise TypeError('kernel simulation requires float32')
    if hinge_id.dtype.kind not in 'iu' or hinge_id.shape not in ((len(hinges),), shape):
        raise ValueError('expected shared or batched integer IDs')
    reset = np.asarray(reset)
    if reset.dtype != np.bool_ or reset.shape not in ((), (envs,)):
        raise ValueError('expected scalar or per-environment boolean reset')
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected finite positive scalar timestep')
    if kernel is None:
        kernel = build((particles, hinges, iterations, substeps))
    ids = np.broadcast_to(hinge_id, shape)
    identity = _identity(ids, hinges)
    if history is None or history.hinge_id.shape != shape:
        history = HingeHistory(ids, hinges, np.zeros(shape, bool), rest_angle, rest_angle)
    if any(field.shape != shape or field.dtype != np.float32 for field in (history.angle, history.rest_angle)):
        raise ValueError('incompatible hinge history')
    data = SimpleNamespace(nenv=envs, timestep=np.broadcast_to(step, (envs, 3)), position=position, velocity=velocity,
                           acceleration=acceleration, inv_mass=inv_mass, valid=valid, rest_angle=rest_angle,
                           yield_min=yield_min, yield_max=yield_max, compliance=compliance,
                           constraint_valid=constraint_valid, identity=identity,
                           old_identity=_identity(history.hinge_id, history.hinges), old_active=history.active,
                           old_angle=history.angle, old_rest=history.rest_angle,
                           reset=np.broadcast_to(reset[..., None], shape))
    run = kernel.simulate_batch if launch is None else launch
    batches = [run(*args) for args in kernel.batches(data)]
    arrays = [np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:envs] for parts in zip(*batches, strict=True)]
    multiplier, increment, responsive, active, angle, target = [array[..., 0] for array in arrays[3:]]
    snapshot = HingeHistory(ids.copy(), hinges.copy(), active.astype(bool), angle, target)
    return PlasticHingeStep(*arrays[:3], multiplier, increment, responsive.astype(bool), snapshot)
