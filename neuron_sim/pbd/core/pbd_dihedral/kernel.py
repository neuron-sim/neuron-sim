"""Resident Jacobi projection of oriented triangle pairs, each hinge scaled by its nodes' hinge count, with last-round
diagnostics."""

from math import pi, tau
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import _flip_if_negative, _shift_if, emit_atan2
from neuron_sim.types import Binding


class DihedralStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


BINDING = Binding('pbd_dihedral', ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass',
                                   'rest_angle', 'valid', 'constraint_valid'),
                  ('predicted_position', 'projected_position', 'recovered_velocity', 'angle', 'error',
                   'correction', 'active', 'solvable'))


def _predict(cx):
    fields = cx.fields
    mass = fields['inv_mass']
    zero = cx.binary('fill', mass, 0.)
    positive = cx.binary('greater', mass, zero)
    dynamic = cx.select(fields['valid'], positive, 0.)
    _release(cx, positive, zero)
    predicted = fields['predicted_position']
    cx.issue('fill', predicted, predicted, 0.)
    speed = cx.binary('fill', predicted, 0.)
    work = cx.binary('fill', predicted, 0.)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), fields['position'].cols(axis), fields['valid'])
        cx.issue('copy_if', speed.cols(axis), fields['velocity'].cols(axis), dynamic)
        cx.issue('copy_if', work.cols(axis), fields['acceleration'].cols(axis), dynamic)
    cx.issue('mul_rows', work, work, fields['timestep'])
    cx.issue('add', speed, speed, work)
    cx.issue('mul_rows', speed, speed, fields['timestep'])
    cx.issue('add', work, predicted, speed)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), work.cols(axis), dynamic)
    _release(cx, speed, work)
    cx.issue('copy', fields['projected_position'], predicted)
    return dynamic


def _recover(cx, dynamic):
    fields = cx.fields
    displacement = fields['recovered_velocity']
    original = cx.binary('fill', displacement, 0.)
    cx.issue('fill', displacement, displacement, 0.)
    for axis in range(3):
        cx.issue('copy_if', original.cols(axis), fields['position'].cols(axis), dynamic)
        cx.issue('copy_if', displacement.cols(axis), fields['projected_position'].cols(axis), dynamic)
    cx.issue('sub', displacement, displacement, original)
    _release(cx, original, dynamic)
    step = cx.binary('fill', displacement, 1.)
    cx.issue('mul_rows', step, step, fields['timestep'])
    speed = emit_div(cx, displacement, step, seed=lambda context, value: context.binary('recip_exact', value), steps=0)
    cx.issue('copy', fields['recovered_velocity'], speed)
    _release(cx, step, speed)


def _wrapped(cx, angle, target):
    """Binary long division by float32 tau, including multi-turn finite targets."""
    difference = cx.binary('sub', angle, target)
    error = cx.binary('abs', difference)
    for power in range(125, -1, -1):
        turn = tau * 2.**power
        _shift_if(cx, error, 'ge', turn, -turn)
    _flip_if_negative(cx, error, difference)
    cx.release(difference)
    _shift_if(cx, error, 'ge', pi, -tau)
    _shift_if(cx, error, 'lt', -pi, tau)
    return error


def _geometry(cx, points, enabled):
    start, end, left, right = points
    edge, first, second = [cx.binary('sub', point, start) for point in (end, left, right)]
    _release(cx, *points)
    normals = emit_cross(cx, edge, first), emit_cross(cx, second, edge)
    squares = [emit_dot3(cx, vector, vector) for vector in (edge, *normals)]
    zero = cx.binary('fill', enabled, 0.)
    active = cx.binary('copy', enabled)
    for square in squares:
        positive = cx.binary('greater', square, zero)
        cx.issue('mul', active, active, positive)
        cx.release(positive)
    cx.issue('copy', cx.fields['active'], active)
    for index, square in enumerate(squares):
        squares[index] = cx.select(active, square, 1.)
        cx.release(square)
    cx.release(zero)
    inverse = emit_rsqrt(cx, squares[0])
    length = cx.binary('mul', squares[0], inverse)
    crossed = emit_cross(cx, *normals)
    sine = emit_dot3(cx, crossed, edge)
    cx.issue('mul', sine, sine, inverse)
    _release(cx, crossed, inverse)
    cosine = emit_dot3(cx, *normals)
    angle = emit_atan2(cx, sine, cosine)
    _release(cx, cosine, sine)
    cx.issue('fill', cx.fields['angle'], angle, 0.)
    cx.issue('copy_if', cx.fields['angle'], angle, active)
    target = cx.select(active, cx.fields['rest_angle'], 0.)
    error = _wrapped(cx, cx.fields['angle'], target)
    cx.issue('copy', cx.fields['error'], error)
    _release(cx, target, angle, error)
    cx.issue('neg', length, length)
    tips = []
    for arm, normal, area in zip((first, second), normals, squares[1:], strict=True):
        factor = emit_div(cx, length, area)
        tip = _scale(cx, factor, normal)
        tips.append(tip)
        along = emit_dot3(cx, arm, edge)
        fraction = emit_div(cx, along, squares[0])
        _release(cx, arm, normal, factor, along)
        part_end = _scale(cx, fraction, tip)
        cx.issue('offset', fraction, fraction, -1.)
        part_start = _scale(cx, fraction, tip)
        cx.release(fraction)
        if len(tips) == 1:
            grad_start, grad_end = part_start, part_end
        else:
            cx.issue('add', grad_start, grad_start, part_start)
            cx.issue('add', grad_end, grad_end, part_end)
            _release(cx, part_start, part_end)
    cx.issue('neg', grad_end, grad_end)
    _release(cx, length, edge, *squares)
    return active, (grad_start, grad_end, *tips)


def _project(cx, hinges, weights, enabled):
    fields = cx.fields
    position = fields['projected_position']
    points = [conv.gather_static(cx, position, indices) for indices in hinges.T]
    active, gradients = _geometry(cx, points, enabled)
    response = cx.binary('fill', active, 0.)
    for weight, gradient in zip(weights, gradients, strict=True):
        term = emit_dot3(cx, gradient, gradient)
        cx.issue('mul', term, term, weight)
        cx.issue('add', response, response, term)
        cx.release(term)
    zero = cx.binary('fill', active, 0.)
    positive = cx.binary('greater', response, zero)
    cx.issue('mul', active, active, positive)
    cx.issue('copy', fields['solvable'], active)
    count = cx.binary('fill', fields['inv_mass'], 0.)
    emit_count(cx, count, active, hinges)
    divisor = cx.select(active, response, 1.)
    numerator = cx.select(active, fields['error'], 0.)
    cx.issue('neg', numerator, numerator)
    scale = emit_div(cx, numerator, divisor)
    _release(cx, active, response, positive, zero, divisor, numerator)
    # Each hinge's step is scaled by the reciprocal of the largest solved-hinge count among its nodes: a plain sum
    # over-shoots by up to a node's hinge count, a divergent iteration on a mesh.
    share = emit_row_scale(cx, count, hinges)
    cx.release(count)
    cx.issue('mul', scale, scale, share)
    cx.release(share)
    delta = fields['correction']
    for side, (weight, gradient) in enumerate(zip(weights, gradients, strict=True)):
        share = cx.binary('mul', scale, weight)
        for axis in range(3):
            cx.issue('mul', delta.cols(3 * side + axis), share, gradient.cols(axis))
        _release(cx, share, gradient)
    cx.release(scale)
    total = cx.binary('fill', position, 0.)
    for slot, nodes in enumerate(hinges):
        for side, node in enumerate(nodes):
            row = total.rows(int(node), 1)
            cx.issue('add', row, row, delta.rows(slot, 1).cols(3 * side, 3))
    updated = cx.binary('add', position, total)
    magnitude = cx.binary('abs', total)
    zero = cx.binary('fill', total, 0.)
    changed = cx.binary('greater', magnitude, zero)
    cx.issue('copy_if', position, updated, changed)
    _release(cx, total, updated, magnitude, zero, changed)


def emit(cx, model, constants):
    hinges, iterations = model
    fields = cx.fields
    dynamic = _predict(cx)
    if iterations and len(hinges):
        enabled = cx.binary('copy', fields['constraint_valid'])
        mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
        weights = []
        for indices in hinges.T:
            valid = conv.gather_static(cx, fields['valid'], indices)
            cx.issue('mul', enabled, enabled, valid)
            cx.release(valid)
            weights.append(conv.gather_static(cx, mass, indices))
        cx.release(mass)
        for _ in range(iterations):
            _project(cx, hinges, weights, enabled)
        _release(cx, enabled, *weights)
    else:
        for name in BINDING.writes[3:]:
            cx.issue('fill', fields[name], fields[name], 0.)
    _recover(cx, dynamic)


def build(hinges, nparticle, iterations=1, G=1):
    hinges = np.asarray(hinges)
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu':
        raise ValueError('expected integer hinge quadruples')
    if (hinges < 0).any() or (hinges >= nparticle).any():
        raise ValueError('particle index out of range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = conv.Context(G)
    masks = ('valid', 'constraint_valid', 'active', 'solvable')
    for name in (*BINDING.reads, *BINDING.writes):
        if name == 'timestep':
            rows, width = 1, 3
        elif name in ('rest_angle', 'constraint_valid', *BINDING.writes[3:]):
            rows, width = max(1, len(hinges)), 12 if name == 'correction' else 1
        else:
            rows, width = nparticle, 1 if name in ('valid', 'inv_mass') else 3
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in masks else nl.float32)
    emit(cx, (hinges, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def dihedral_kernel(timestep, position, velocity, acceleration, inv_mass, rest_angle, valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (timestep, position, velocity, acceleration, inv_mass, rest_angle, valid, constraint_valid)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       dihedral_kernel, shapes[:len(BINDING.reads)], (np.float32,) * 6 + (np.int32,) * 2)


def pbd_dihedral(timestep, position, velocity, acceleration, inv_mass, rest_angle,
                 hinges, valid, constraint_valid, iterations) -> DihedralStep:
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    if position.ndim != 3 or position.shape[-1] != 3 or not position.shape == velocity.shape == acceleration.shape:
        raise ValueError('expected matching particle vectors')
    if any(array.dtype != np.float32 for array in (position, velocity, acceleration, inv_mass, rest_angle)):
        raise TypeError('expected float32 inputs')
    count, particles = position.shape[:2]
    kernel = build(hinges, particles, iterations)
    if not inv_mass.shape == valid.shape == (count, particles) or valid.dtype != np.bool_:
        raise ValueError('expected per-particle masses and boolean validity')
    if not (inv_mass[valid] >= 0).all():
        raise ValueError('valid particles require nonnegative inverse mass')
    if not rest_angle.shape == constraint_valid.shape == (count, len(hinges)) or constraint_valid.dtype != np.bool_:
        raise ValueError('expected per-hinge targets and boolean validity')
    if not np.isfinite(rest_angle[constraint_valid & valid[:, hinges].all(axis=-1)]).all():
        raise ValueError('active targets must be finite')
    if not len(hinges):
        rest_angle, constraint_valid = np.zeros((count, 1), np.float32), np.zeros((count, 1), bool)
    data = SimpleNamespace(nenv=count, timestep=np.full((count, 3), dt), position=position, velocity=velocity,
                           acceleration=acceleration, inv_mass=inv_mass, rest_angle=rest_angle, valid=valid,
                           constraint_valid=constraint_valid)
    batches = [kernel.simulate_batch(*args)[:3] for args in kernel.batches(data)]
    if not batches:
        return DihedralStep(*(position.copy() for _ in range(3)))
    return DihedralStep(*(np.concatenate(parts)[:count, 0] for parts in zip(*batches, strict=True)))
