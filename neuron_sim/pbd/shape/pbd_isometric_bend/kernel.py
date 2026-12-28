"""Resident Jacobi XPBD projection, each hinge scaled by its nodes' hinge count, with per-environment reference hinge
operators."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.primitives.vector_math.kernel import _release, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class Model(NamedTuple):
    particles: int
    hinges: np.ndarray
    iterations: int


class IsometricBendStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    rest_energy: np.ndarray


BINDING = Binding('pbd_isometric_bend',
                  ('timestep', 'initial_position', 'initial_velocity', 'acceleration', 'inv_mass', 'rest_position',
                   'compliance', 'valid', 'constraint_valid'), IsometricBendStep._fields)


def _exact_inverse(cx, value):
    return cx.binary('recip_exact', value)


def _reference(cx, hinges, active):
    points = []
    for nodes in hinges.T:
        raw = conv.gather_static(cx, cx.fields['rest_position'], nodes)
        points.append(_masked(cx, raw, active))
        cx.release(raw)
    start, end = points[:2]
    edge = cx.binary('sub', end, start)
    stencil = cx.temp(len(hinges), 4)
    cx.issue('fill', stencil, stencil, 0.)
    area = cx.temp(len(hinges), 1)
    cx.issue('fill', area, area, 0.)
    zero = cx.binary('copy', area)
    usable = cx.binary('fill', area, 1.)
    for index, tip in enumerate(points[2:], 2):
        arm = cx.binary('sub', tip, start)
        normal = emit_cross(cx, edge, arm)
        square = emit_dot3(cx, normal, normal)
        cx.release(normal)
        positive = cx.binary('greater', square, zero)
        cx.issue('mul', usable, usable, positive)
        safe = cx.select(positive, square, 1.)
        inverse = emit_rsqrt(cx, safe)
        _release(cx, safe, positive)
        cx.issue('mul', square, square, inverse)
        cx.issue('add', area, area, square)
        cx.release(square)
        left = emit_dot3(cx, edge, arm)
        cx.issue('sub', arm, end, tip)
        right = emit_dot3(cx, edge, arm)
        cx.issue('mul', left, left, inverse)
        cx.issue('mul', right, right, inverse)
        cx.issue('sub', stencil.cols(0), stencil.cols(0), right)
        cx.issue('sub', stencil.cols(1), stencil.cols(1), left)
        cx.issue('add', stencil.cols(index), left, right)
        _release(cx, left, right, inverse, arm)
    _release(cx, edge, zero)
    safe = cx.select(usable, area, 1.)
    six = cx.binary('scale', usable, 6.)
    scale = emit_div(cx, six, safe, seed=_exact_inverse, steps=0)
    _release(cx, six, safe, usable, area)
    curvature = _energy(cx, iter(points), stencil, scale, cx.fields['rest_energy'])
    cx.release(curvature)
    return stencil, scale


def _masked(cx, vector, mask):
    result = cx.binary('fill', vector, 0.)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _scale(cx, vector, scalar):
    for axis in range(3):
        cx.issue('mul', vector.cols(axis), vector.cols(axis), scalar)


def _energy(cx, points, stencil, scale, energy):
    """Consume four owned endpoint tiles, leaving the curvature for QX."""
    origin = next(points)
    curvature = cx.binary('fill', origin, 0.)
    for tip, arm in enumerate(points, 1):
        cx.issue('sub', arm, arm, origin)
        _scale(cx, arm, stencil.cols(tip))
        cx.issue('add', curvature, curvature, arm)
        cx.release(arm)
    cx.release(origin)
    squared = emit_dot3(cx, curvature, curvature)
    cx.issue('mul', energy, squared, scale)
    cx.release(squared)
    cx.issue('scale', energy, energy, .5)
    return curvature


def _iteration(cx, hinges, stencil, scale, weights, alpha):
    fields = cx.fields
    position, multiplier = fields['position'], fields['multiplier']
    energy = cx.temp(len(hinges), 1)
    points = (conv.gather_static(cx, position, nodes) for nodes in hinges.T)
    curvature = _energy(cx, points, stencil, scale, energy)
    residual = cx.binary('sub', fields['rest_energy'], energy)
    cx.issue('mul', energy, alpha, multiplier)
    cx.issue('sub', residual, residual, energy)
    cx.release(energy)
    zero = cx.binary('fill', scale, 0.)
    response = cx.binary('copy', zero)
    gradients = []
    for endpoint, weight in enumerate(weights):
        coefficient = cx.binary('mul', scale, stencil.cols(endpoint))
        gradient = cx.binary('copy', curvature)
        _scale(cx, gradient, coefficient)
        cx.release(coefficient)
        gradients.append(gradient)
        term = emit_dot3(cx, gradient, gradient)
        cx.issue('mul', term, term, weight)
        cx.issue('add', response, response, term)
        cx.release(term)
    cx.release(curvature)
    solve = cx.binary('greater', response, zero)
    cx.issue('add', response, response, alpha)
    safe = cx.select(solve, response, 1.)
    numerator = cx.select(solve, residual, 0.)
    count = cx.binary('fill', fields['inv_mass'], 0.)
    emit_count(cx, count, solve, hinges)
    _release(cx, zero, response, residual, solve)
    delta = emit_div(cx, numerator, safe)
    _release(cx, numerator, safe)
    # A hinge's change is scaled by the reciprocal of the largest solved-hinge count among its nodes, for the
    # multiplier and the motion alike: a plain sum over-shoots by up to a node's hinge count, a divergent iteration.
    factor = emit_row_scale(cx, count, hinges)
    cx.release(count)
    cx.issue('mul', delta, delta, factor)
    cx.release(factor)
    cx.issue('add', multiplier, multiplier, delta)
    for gradient, weight in zip(gradients, weights, strict=True):
        factor = cx.binary('mul', delta, weight)
        _scale(cx, gradient, factor)
        cx.release(factor)
    cx.release(delta)
    change = cx.binary('fill', position, 0.)
    for row, nodes in enumerate(hinges):
        for node, gradient in zip(nodes, gradients, strict=True):
            target = change.rows(int(node), 1)
            cx.issue('add', target, target, gradient.rows(row, 1))
    _release(cx, *gradients)
    updated = cx.binary('add', position, change)
    cx.issue('mask_bits', change, change, 0x7fffffff)
    cx.issue('copy_if', position, updated, change)
    _release(cx, change, updated)


def _project(cx, model, mass):
    fields = cx.fields
    rest = fields['rest_energy']
    cx.issue('fill', fields['multiplier'], fields['multiplier'], 0.)
    if not len(model.hinges):
        cx.issue('fill', rest, rest, 0.)
        return
    active = fields['constraint_valid']
    for nodes in model.hinges.T:
        enabled = cx.temp(len(nodes), 1, nl.int32)
        cx.issue('fill', enabled, enabled, 0)
        for row, node in enumerate(nodes):
            cx.issue('copy_if', enabled.rows(row, 1), fields['valid'].rows(int(node), 1), active.rows(row, 1))
        if active is not fields['constraint_valid']:
            cx.release(active)
        active = enabled
    stencil, scale = _reference(cx, model.hinges, active)
    if not model.iterations:
        _release(cx, stencil, scale, active)
        return
    compliance = cx.select(active, fields['compliance'], 0.)
    cx.release(active)
    square = cx.binary('fill', scale, 1.)
    cx.issue('mul_rows', square, square, fields['timestep'].cols(0))
    cx.issue('mul', square, square, square)
    alpha = emit_div(cx, compliance, square)
    _release(cx, square, compliance)
    weights = [conv.gather_static(cx, mass, nodes) for nodes in model.hinges.T]
    for _ in range(model.iterations):
        _iteration(cx, model.hinges, stencil, scale, weights, alpha)
    _release(cx, stencil, scale, alpha, *weights)


def emit(cx, model, constants):
    fields = cx.fields
    step, valid = fields['timestep'], fields['valid']
    mass = cx.select(valid, fields['inv_mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    dynamic = cx.binary('greater', mass, zero)
    cx.release(zero)
    original = _masked(cx, fields['initial_position'], valid)
    speed = _masked(cx, fields['initial_velocity'], dynamic)
    work = _masked(cx, fields['acceleration'], dynamic)
    cx.issue('mul_rows', work, work, step)
    cx.issue('add', speed, speed, work)
    cx.issue('mul_rows', speed, speed, step)
    cx.issue('add', work, original, speed)
    predicted, position = fields['predicted_position'], fields['position']
    cx.issue('copy', predicted, original)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), work.cols(axis), dynamic)
    cx.issue('copy', position, predicted)
    _release(cx, speed, work)
    _project(cx, model, mass)
    cx.release(mass)
    displacement = cx.binary('sub', position, original)
    cx.release(original)
    duration = cx.binary('fill', displacement, 1.)
    cx.issue('mul_rows', duration, duration, step)
    recovered = emit_div(cx, displacement, duration, seed=_exact_inverse, steps=0)
    velocity = fields['velocity']
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), recovered.cols(axis), dynamic)
    _release(cx, dynamic, displacement, duration, recovered)


def build(m, G=1):
    cx = conv.Context(G)
    nodes, rows = (max(1, m.particles), 3), max(1, len(m.hinges))
    scalar, hinge = (nodes[0], 1), (rows, 1)
    inputs = ((1, 3), nodes, nodes, nodes, scalar, nodes, hinge, scalar, hinge)
    results = (nodes, nodes, nodes, hinge, hinge)
    for name, shape in zip(BINDING.reads + BINDING.writes, inputs + results, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in ('valid', 'constraint_valid') else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def bend_kernel(timestep, position, velocity, acceleration, inv_mass, rest_position, compliance, valid,
                    constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, rest_position, compliance,
                                       valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm) for slot in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2], result[3], result[4]

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       bend_kernel, shapes[:len(inputs)], (np.float32,) * 7 + (np.int32,) * 2)


def prepare(timestep, position, velocity, acceleration, inv_mass, rest_position, compliance, hinges, valid,
            constraint_valid, iterations):
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite timestep')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if position.ndim != 3 or position.shape[2] != 3 or any(
            field.shape != position.shape for field in (velocity, acceleration, rest_position)):
        raise ValueError('expected matching particle vectors')
    envs, particles = position.shape[:2]
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu' or (
            (hinges < 0).any() or (hinges >= particles).any()):
        raise ValueError('expected in-range integer hinge quadruples')
    if valid.shape != (envs, particles) or inv_mass.shape != valid.shape or (
            constraint_valid.shape != (envs, len(hinges)) or compliance.shape != constraint_valid.shape):
        raise ValueError('invalid node or hinge shape')
    real = (position, velocity, acceleration, inv_mass, rest_position, compliance)
    if valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_ or any(
            field.dtype != np.float32 for field in real):
        raise TypeError('expected float32 fields and boolean masks')
    active = constraint_valid & valid[:, hinges].all(axis=-1)
    if not (inv_mass[valid] >= 0).all() or not np.isfinite(rest_position[:, hinges][active]).all() or (
            not np.isfinite(compliance[active]).all() or (compliance[active] < 0).any()):
        raise ValueError('invalid active particle or hinge data')

    def pad(array):
        return array if array.shape[1] else np.zeros((envs, 1, *array.shape[2:]), array.dtype)

    data = SimpleNamespace(nenv=envs, timestep=np.broadcast_to(dt, (envs, 3)), initial_position=pad(position),
                           initial_velocity=pad(velocity), acceleration=pad(acceleration), inv_mass=pad(inv_mass),
                           rest_position=pad(rest_position), compliance=pad(compliance),
                           valid=pad(valid), constraint_valid=pad(constraint_valid))
    return Model(particles, hinges.copy(), int(iterations)), data


def pbd_isometric_bend(timestep, position, velocity, acceleration, inv_mass, rest_position, compliance, hinges,
                       valid, constraint_valid, iterations):
    model, data = prepare(timestep, position, velocity, acceleration, inv_mass, rest_position, compliance, hinges,
                          valid, constraint_valid, iterations)
    kernel = build(model)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    shapes = (position.shape,) * 3 + (compliance.shape,) * 2
    if not batches:
        return IsometricBendStep(*(np.empty(shape, np.float32) for shape in shapes))
    return IsometricBendStep(*(np.concatenate(parts)[:data.nenv, 0, :shape[1]].reshape(shape)
                               for parts, shape in zip(zip(*batches, strict=True), shapes, strict=True)))
