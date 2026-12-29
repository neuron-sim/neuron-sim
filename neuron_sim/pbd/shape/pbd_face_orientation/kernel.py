"""Resident Jacobi projection of unilateral signed triangle areas, each face scaled by its nodes' face count."""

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
from neuron_sim.primitives.prim_recip import emit_div_rounded, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class FaceOrientationStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    reaction: np.ndarray


BINDING = Binding('pbd_face_orientation', ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass',
                                          'reference_normal', 'min_area', 'compliance', 'valid', 'constraint_valid'),
                  FaceOrientationStep._fields)


def _scale(cx, vector, scalar):
    for axis in range(3):
        cx.issue('mul', vector.cols(axis), vector.cols(axis), scalar)


def _predict(cx, weights):
    fields = cx.fields
    original = cx.binary('copy', fields['position'])
    zero = cx.binary('fill', weights, 0.)
    dynamic = cx.binary('greater', weights, zero)
    cx.release(zero)
    predicted = fields['predicted_position']
    step = fields['timestep']
    update = cx.binary('mul_rows', fields['acceleration'], step)
    cx.issue('add', update, fields['velocity'], update)
    cx.issue('mul_rows', update, update, step)
    cx.issue('add', update, original, update)
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), original.cols(axis), fields['valid'])
        cx.issue('copy_if', predicted.cols(axis), update.cols(axis), dynamic)
    cx.issue('copy', fields['position'], predicted)
    cx.release(update)
    cx.release(dynamic)
    return original


def _face_data(cx, triangles, inverse_dt2):
    fields = cx.fields
    ones = cx.binary('fill', fields['inv_mass'], 1.)
    valid = cx.select(fields['valid'], ones, 0.)
    cx.release(ones)
    enabled = cx.binary('fill', fields['min_area'], 1.)
    active = cx.select(fields['constraint_valid'], enabled, 0.)
    cx.release(enabled)
    for indices in triangles.T:
        endpoint = conv.gather_static(cx, valid, indices)
        cx.issue('mul', active, active, endpoint)
        cx.release(endpoint)
    cx.release(valid)
    normal = cx.binary('fill', fields['reference_normal'], 0.)
    for axis in range(3):
        cx.issue('copy_if', normal.cols(axis), fields['reference_normal'].cols(axis), active)
    length2 = emit_dot3(cx, normal, normal)
    zero = cx.binary('le', length2, 0.)
    one = cx.binary('fill', length2, 1.)
    cx.issue('copy_if', length2, one, zero)
    cx.release(one)
    cx.release(zero)
    inverse = emit_rsqrt(cx, length2)
    cx.release(length2)
    _scale(cx, normal, inverse)
    cx.release(inverse)
    lower = cx.select(active, fields['min_area'], 0.)
    alpha = cx.select(active, fields['compliance'], 0.)
    cx.release(active)
    cx.issue('mul_rows', alpha, alpha, inverse_dt2.cols(0))
    return normal, lower, alpha


def _geometry(cx, position, triangles, normal):
    first, second, third = [conv.gather_static(cx, position, nodes) for nodes in triangles.T]
    opposite = cx.binary('sub', second, third)
    cx.issue('sub', second, second, first)
    cx.issue('sub', third, third, first)
    cx.release(first)
    cross = emit_cross(cx, second, third)
    area = emit_dot3(cx, cross, normal)
    cx.release(cross)
    cx.issue('scale', area, area, 0.5)
    gradients = []
    for edge, scale in ((opposite, 0.5), (third, 0.5), (second, -0.5)):
        gradient = emit_cross(cx, edge, normal)
        cx.release(edge)
        cx.issue('scale', gradient, gradient, scale)
        gradients.append(gradient)
    return area, gradients


def _project(cx, triangles, weights, area, gradients, masses, lower, alpha):
    multiplier = cx.fields['multiplier']
    response = cx.binary('fill', area, 0.)
    for gradient, mass in zip(gradients, masses, strict=True):
        term = emit_dot3(cx, gradient, gradient)
        cx.issue('mul', term, term, mass)
        cx.issue('add', response, response, term)
        cx.release(term)
    zero = cx.binary('fill', response, 0.)
    responsive = cx.binary('greater', response, zero)
    cx.release(zero)
    cx.issue('add', response, response, alpha)
    safe = cx.select(responsive, response, 1.)
    cx.release(response)
    residual = cx.binary('sub', lower, area)
    penalty = cx.binary('mul', alpha, multiplier)
    cx.issue('sub', residual, residual, penalty)
    cx.release(penalty)
    numerator = cx.select(responsive, residual, 0.)
    cx.release(residual)
    # The float32 quotient, as the reference divides: the chip's ``a * (1 / b)`` can sit an ulp off even an exact
    # quotient, and a change that lands an ulp above ``-multiplier`` misses the clamp below, so a face the reference
    # releases to exactly zero would keep a multiplier of an ulp of its old one.
    delta = emit_div_rounded(cx, numerator, safe)
    cx.release(numerator)
    cx.release(safe)
    # Every face with a response counts, binding or not; a face's change is scaled by the reciprocal of the largest
    # count among its nodes before the clamp, for the multiplier, the reaction and the motion alike.
    count = cx.binary('fill', weights, 0.)
    emit_count(cx, count, responsive, triangles)
    cx.release(responsive)
    scale = emit_row_scale(cx, count, triangles)
    cx.release(count)
    cx.issue('mul', delta, delta, scale)
    cx.release(scale)
    floor = cx.binary('neg', multiplier)
    clipped = cx.binary('greater', floor, delta)
    cx.issue('copy_if', delta, floor, clipped)
    cx.release(clipped)
    cx.release(floor)
    cx.issue('add', multiplier, multiplier, delta)
    return delta


def _round(cx, triangles, weights, fixed, masses, normal, lower, alpha):
    position, reaction = cx.fields['position'], cx.fields['reaction']
    area, gradients = _geometry(cx, position, triangles, normal)
    delta = _project(cx, triangles, weights, area, gradients, masses, lower, alpha)
    cx.release(area)
    for gradient in gradients:
        _scale(cx, gradient, delta)
    cx.release(delta)
    load = cx.binary('fill', position, 0.)
    for face, nodes in enumerate(triangles):
        for node, gradient in zip(nodes, gradients, strict=True):
            target = load.rows(int(node), 1)
            cx.issue('add', target, target, gradient.rows(face, 1))
    for gradient in gradients:
        cx.release(gradient)
    support = cx.binary('sub', reaction, load)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), support.cols(axis), fixed)
    cx.release(support)
    _scale(cx, load, weights)
    moved = cx.binary('add', position, load)
    nonzero = cx.binary('abs', load)
    cx.issue('copy_if', position, moved, nonzero)
    cx.release(nonzero)
    cx.release(moved)
    cx.release(load)


def emit(cx, model, constants):
    particles, triangles, iterations = model
    fields = cx.fields
    for name in ('multiplier', 'reaction'):
        cx.issue('fill', fields[name], fields[name], 0.)
    weights = cx.select(fields['valid'], fields['inv_mass'], 0.)
    original = _predict(cx, weights)
    if iterations:
        fixed = cx.binary('le', weights, 0.)
        dt2 = cx.binary('mul', fields['timestep'], fields['timestep'])
        inverse_dt2 = emit_recip(cx, dt2)
        cx.release(dt2)
        normal, lower, alpha = _face_data(cx, triangles, inverse_dt2)
        masses = [conv.gather_static(cx, weights, nodes) for nodes in triangles.T]
        for _ in range(iterations):
            _round(cx, triangles, weights, fixed, masses, normal, lower, alpha)
        cx.issue('mul_rows', fields['reaction'], fields['reaction'], inverse_dt2)
        for tile in (fixed, inverse_dt2, normal, lower, alpha, *masses):
            cx.release(tile)
    cx.release(weights)
    cx.fields = dict(fields, original_position=original, projected_position=fields['position'])
    pbd_velocity_recovery.emit(cx, particles, ())
    cx.fields = fields
    cx.release(original)


def build(m, G=1):
    """Specialize only (particle count, triangle triples, Jacobi rounds)."""
    particles, triangles, iterations = m
    triangles = np.asarray(triangles)
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu':
        raise ValueError('expected integer triangle triples')
    if any(not 0 <= int(node) < particles for node in triangles.flat):
        raise ValueError('particle index out of range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = conv.Context(G)
    faces = ('reference_normal', 'min_area', 'compliance', 'constraint_valid', 'multiplier')
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        rows = len(triangles) if name in faces else (1 if name == 'timestep' else particles)
        width = 1 if name in ('inv_mass', 'valid', *faces[1:]) else 3
        dtype = nl.int32 if name in ('valid', 'constraint_valid') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx, (particles, triangles, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def face_kernel(timestep, position, velocity, acceleration, inv_mass, reference_normal, min_area, compliance,
                    valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        args = (timestep, position, velocity, acceleration, inv_mass, reference_normal, min_area, compliance,
                valid, constraint_valid)
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        conv.execute_ops(slots, ops)
        results = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=results[index], src=slots[slot])
        return results[0], results[1], results[2], results[3], results[4]

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       face_kernel, shapes[:inputs], (np.float32,) * 8 + (np.int32,) * 2)


def pbd_face_orientation(timestep, position, velocity, acceleration, inv_mass, reference_normal, min_area,
                         compliance, triangles, valid, constraint_valid, iterations):
    """Simulate a standalone float32 step with the reference array interface."""
    nenv, particles, width = position.shape
    kernel = build((particles, triangles, iterations))
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    data = SimpleNamespace(nenv=nenv, timestep=np.full((nenv, 1, 3), dt, np.float32), position=position,
                           velocity=velocity, acceleration=acceleration, inv_mass=inv_mass,
                           reference_normal=reference_normal, min_area=min_area, compliance=compliance,
                           valid=valid, constraint_valid=constraint_valid)
    for name, shape in zip(kernel.reads, kernel.shapes, strict=True):
        field = getattr(data, name)
        expected = (nenv, shape[2]) if shape[3] == 1 else (nenv, shape[2], 3)
        if field.shape != expected:
            raise ValueError(f'expected {name} shape {expected}')
        if field.dtype != (np.bool_ if name in ('valid', 'constraint_valid') else np.float32):
            raise TypeError(f'unexpected {name} dtype')
    if not (inv_mass[valid] >= 0).all():
        raise ValueError('valid particles require nonnegative inverse mass')
    if not nenv:
        return FaceOrientationStep(position.copy(), position.copy(), velocity.copy(), min_area.copy(), position.copy())
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    outputs = []
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        shape = (len(triangles),) if name == 'multiplier' else (particles, width)
        outputs.append(np.concatenate(parts).reshape(-1, *shape)[:nenv])
    return FaceOrientationStep(*outputs)
