"""Resident Jacobi XPBD projection of distributed material normals, each group scaled by its nodes' group count."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.pbd.core.pbd_distance import kernel as pbd_distance
from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as pbd_velocity_recovery
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding

BINDING = Binding('pbd_orientation_anchor',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'weights',
                   'target_axis', 'compliance', 'valid', 'constraint_valid'),
                  ('predicted_position', 'position', 'velocity', 'multiplier', 'correction',
                   'reaction_torque', 'regular'))
EPS = 2. ** -23


def _scale(cx, vector, factor):
    result = cx.temp(*vector.shape)
    for col in range(3):
        cx.issue('mul', result.cols(col), vector.cols(col), factor)
    return result


def _unit(cx, vector):
    square = emit_dot3(cx, vector, vector)
    zero = cx.binary('le', square, 0.)
    one = cx.binary('fill', square, 1.)
    safe = cx.select(zero, one, square)
    inverse = emit_rsqrt(cx, safe)
    unit = _scale(cx, vector, inverse)
    length = cx.binary('mul', square, inverse)
    for tile in (square, zero, one, safe, inverse):
        cx.release(tile)
    return unit, length


def _predict(cx):
    fields = cx.fields
    mass, valid = fields['inv_mass'], fields['valid']
    zero = cx.binary('fill', mass, 0.)
    positive = cx.binary('greater', mass, zero)
    moving = cx.select(valid, positive, 0.)
    cx.release(zero)
    cx.release(positive)
    predicted = fields['predicted_position']
    cx.issue('fill', predicted, predicted, 0.)
    speed = cx.binary('fill', predicted, 0.)
    step = cx.binary('fill', predicted, 0.)
    for col in range(3):
        cx.issue('copy_if', predicted.cols(col), fields['position'].cols(col), valid)
        cx.issue('copy_if', speed.cols(col), fields['velocity'].cols(col), moving)
        cx.issue('copy_if', step.cols(col), fields['acceleration'].cols(col), moving)
    cx.issue('mul_rows', step, step, fields['timestep'])
    cx.issue('add', step, speed, step)
    cx.issue('mul_rows', step, step, fields['timestep'])
    cx.issue('add', step, predicted, step)
    for col in range(3):
        cx.issue('copy_if', predicted.cols(col), step.cols(col), moving)
    cx.release(speed)
    cx.release(step)
    return moving


def _material(cx, nodes):
    fields = cx.fields
    enabled = cx.binary('copy', fields['constraint_valid'])
    for indices in nodes.T:
        valid = conv.gather_static(cx, fields['valid'], indices)
        cx.issue('mul', enabled, enabled, valid)
        cx.release(valid)
    target = cx.temp(len(nodes), 3)
    cx.issue('fill', target, target, 0.)
    for col in range(3):
        cx.issue('copy_if', target.cols(col), fields['target_axis'].cols(col), enabled)
    length = pbd_distance._normalize(cx, target)
    cx.release(length)
    weights = fields['weights']
    count = nodes.shape[1]
    coefficients, masses = [], []
    for index, indices in enumerate(nodes.T):
        mass = conv.gather_static(cx, fields['inv_mass'], indices)
        masses.append(cx.select(enabled, mass, 0.))
        cx.release(mass)
        origin = cx.select(enabled, weights.cols(index), 0.)
        pair = []
        for offset in (count, 2 * count):
            weight = cx.select(enabled, weights.cols(index + offset), 0.)
            cx.issue('sub', weight, weight, origin)
            pair.append(weight)
        coefficients.append(pair)
        cx.release(origin)
    compliance = cx.select(enabled, fields['compliance'], 0.)
    cx.release(enabled)
    return target, coefficients, masses, compliance


def _normal(cx, first, second, target):
    normal = emit_cross(cx, first, second)
    axis, area = _unit(cx, normal)
    cx.release(normal)
    left = emit_dot3(cx, first, first)
    right = emit_dot3(cx, second, second)
    threshold = cx.binary('scale', left, EPS ** 2)
    cx.issue('mul', threshold, threshold, right)
    square = cx.binary('mul', area, area)
    regular = cx.binary('greater', square, threshold)
    cx.issue('copy', cx.fields['regular'], regular)
    cx.release(square)
    cx.release(threshold)
    swing = emit_cross(cx, axis, target)
    cosine = emit_dot3(cx, axis, target)
    turn, sine = _unit(cx, swing)
    cx.release(swing)
    small = cx.binary('le', sine, EPS)
    negative = cx.binary('lt', cosine, 0.)
    reverse = cx.binary('mul', small, negative)
    longer = cx.binary('greater', right, left)
    tangent = cx.binary('copy', first)
    for col in range(3):
        cx.issue('copy_if', tangent.cols(col), second.cols(col), longer)
    fallback, length = _unit(cx, tangent)
    for col in range(3):
        cx.issue('copy_if', turn.cols(col), fallback.cols(col), reverse)
    angle = emit_atan2(cx, sine, cosine)
    active = cx.select(small, negative, 1.)
    cx.issue('mul', active, active, regular)
    safe = cx.select(active, area, 1.)
    inverse = emit_recip(cx, safe)
    cx.issue('mul', inverse, inverse, active)
    for tile in (area, left, right, regular, cosine, sine, small, negative, reverse, longer,
                 tangent, fallback, length, active, safe):
        cx.release(tile)
    return axis, angle, turn, inverse


def _project(cx, nodes, target, coefficients, masses, alpha):
    fields = cx.fields
    edges = [cx.binary('fill', target, 0.) for _ in range(2)]
    arms = []
    origin = conv.gather_static(cx, fields['position'], nodes[:, 0])
    for indices, pair in zip(nodes.T, coefficients, strict=True):
        arm = conv.gather_static(cx, fields['position'], indices)
        cx.issue('sub', arm, arm, origin)
        arms.append(arm)
        for edge, weight in zip(edges, pair, strict=True):
            term = _scale(cx, arm, weight)
            cx.issue('add', edge, edge, term)
            cx.release(term)
    cx.release(origin)
    first, second = edges
    axis, angle, turn, inverse = _normal(cx, first, second, target)
    dual_first = emit_dot3(cx, second, turn)
    dual_second = emit_dot3(cx, first, turn)
    for tile in (first, second, turn):
        cx.release(tile)
    gradients = []
    response = cx.binary('fill', angle, 0.)
    for (left, right), mass in zip(coefficients, masses, strict=True):
        factor = cx.binary('mul', left, dual_first)
        term = cx.binary('mul', right, dual_second)
        cx.issue('sub', factor, factor, term)
        cx.issue('mul', factor, factor, inverse)
        gradient = _scale(cx, axis, factor)
        gradients.append(gradient)
        square = emit_dot3(cx, gradient, gradient)
        cx.issue('mul', square, square, mass)
        cx.issue('add', response, response, square)
        for tile in (factor, term, square):
            cx.release(tile)
    for tile in (dual_first, dual_second, inverse, axis):
        cx.release(tile)
    multiplier = fields['multiplier']
    zero = cx.binary('fill', response, 0.)
    active = cx.binary('greater', response, zero)
    count = cx.binary('fill', fields['inv_mass'], 0.)
    emit_count(cx, count, active, nodes)
    cx.issue('add', response, response, alpha)
    safe = cx.select(active, response, 1.)
    residual = cx.binary('mul', alpha, multiplier)
    cx.issue('add', residual, angle, residual)
    cx.issue('neg', residual, residual)
    numerator = cx.select(active, residual, 0.)
    change = emit_div(cx, numerator, safe)
    # A group's change is scaled by the reciprocal of the largest solved-group count among its nodes, for the
    # multiplier, the correction, the reaction and the motion alike.
    scale = emit_row_scale(cx, count, nodes)
    cx.release(count)
    cx.issue('mul', change, change, scale)
    cx.release(scale)
    cx.issue('add', multiplier, multiplier, change)
    for tile in (zero, active, response, safe, residual, angle, numerator):
        cx.release(tile)
    total = cx.binary('fill', fields['position'], 0.)
    moment = cx.binary('fill', target, 0.)
    for index, (arm, gradient, mass) in enumerate(zip(arms, gradients, masses, strict=True)):
        impulse = _scale(cx, gradient, change)
        torque = emit_cross(cx, arm, impulse)
        cx.issue('add', moment, moment, torque)
        delta = _scale(cx, impulse, mass)
        correction = fields['correction'].cols(3 * index, 3)
        cx.issue('add', correction, correction, delta)
        conv.scatter_add_static(cx, total, nodes[:, index], delta)
        for tile in (arm, gradient, impulse, torque, delta):
            cx.release(tile)
    torque = fields['reaction_torque']
    cx.issue('sub', torque, torque, moment)
    cx.release(moment)
    cx.release(change)
    return total


def emit(cx, model, constants):
    nodes, iterations = model
    fields = cx.fields
    moving = _predict(cx)
    original = cx.binary('copy', fields['position'])
    position = fields['position']
    cx.issue('copy', position, fields['predicted_position'])
    for name in BINDING.writes[3:]:
        cx.issue('fill', fields[name], fields[name], 0)
    if iterations:
        target, coefficients, masses, alpha = _material(cx, nodes)
        dt = fields['timestep']
        squared = cx.binary('mul', dt, dt)
        inverse = emit_recip(cx, squared)
        cx.release(squared)
        cx.issue('mul_rows', alpha, alpha, inverse.cols(0))
        for _ in range(iterations):
            total = _project(cx, nodes, target, coefficients, masses, alpha)
            cx.issue('add', total, position, total)
            for col in range(3):
                cx.issue('copy_if', position.cols(col), total.cols(col), moving)
            cx.release(total)
        torque = fields['reaction_torque']
        cx.issue('mul_rows', torque, torque, inverse)
        for tile in (inverse, target, alpha, *masses, *[item for pair in coefficients for item in pair]):
            cx.release(tile)
    cx.release(moving)
    cx.fields = dict(fields, original_position=original, projected_position=position)
    pbd_velocity_recovery.emit(cx, model, constants)
    cx.fields = fields
    cx.release(original)


def build(nodes, nparticle, iterations, G=1):
    """Specialize only the incidence table, particle count and Jacobi round count."""
    nodes = np.asarray(nodes)
    if (nodes.ndim != 2 or not len(nodes) or nodes.shape[1] < 3 or nodes.dtype.kind not in 'iu'
            or any(not 0 <= index < nparticle for index in nodes.flat)):
        raise ValueError('expected nonempty groups of in-range particle indices')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    groups, count = nodes.shape
    cx = conv.Context(G)
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        rows = nparticle if name in ('position', 'velocity', 'acceleration', 'inv_mass', 'valid',
                                     'predicted_position') else groups
        if name == 'timestep':
            rows = 1
        mask = name in ('valid', 'constraint_valid', 'regular')
        width = 1 if mask or name in ('inv_mass', 'compliance', 'multiplier') else 3
        if name in ('weights', 'correction'):
            width = 3 * count
        cx.fields[name] = cx.temp(rows, width, nl.int32 if mask else nl.float32)
    emit(cx, (nodes, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def orientation_kernel(timestep, position, velocity, acceleration, inv_mass, weights,
                           target_axis, compliance, valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, weights,
                                       target_axis, compliance, valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       orientation_kernel, shapes[:len(BINDING.reads)], (np.float32,) * 8 + (np.int32,) * 2)
