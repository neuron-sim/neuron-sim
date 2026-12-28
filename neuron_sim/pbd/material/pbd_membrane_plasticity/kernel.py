"""Resident triangular membrane plastic flow and Jacobi XPBD projection, each face scaled by its nodes' row count."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale, emit_cross, emit_dot3, emit_scale_add
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class MembraneStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    rest: np.ndarray
    rest_metric: np.ndarray
    dissipation: np.ndarray
    failed: np.ndarray


class Model(NamedTuple):
    particles: int
    triangles: np.ndarray
    iterations: int


BINDING = Binding('pbd_membrane_plasticity',
                  ('timestep', 'initial_position', 'initial_velocity', 'acceleration', 'inv_mass', 'material',
                   'old_rest', 'yield_limit', 'flow_rate', 'compliance', 'old_dissipation', 'old_failed',
                   'valid', 'constraint_valid', 'failure_limit'), MembraneStep._fields)


def _masked(cx, mask, value, default=0.):
    result = cx.binary('fill', value, default)
    for col in range(value.shape[1]):
        cx.issue('copy_if', result.cols(col), value.cols(col), mask)
    return result


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _predict(cx, dt):
    fields = cx.fields
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    dynamic = _positive(cx, mass)
    speed = emit_scale_add(cx, fields['initial_velocity'], dt, fields['acceleration'])
    trial = emit_scale_add(cx, fields['initial_position'], dt, speed)
    target = fields['predicted_position']
    cx.issue('fill', target, target, 0.)
    for axis in range(3):
        cx.issue('copy_if', target.cols(axis), fields['initial_position'].cols(axis), fields['valid'])
        cx.issue('copy_if', target.cols(axis), trial.cols(axis), dynamic)
    cx.issue('copy', fields['position'], target)
    _release(cx, speed, trial)
    return mass, dynamic


def _basis(cx, triangles):
    fields = cx.fields
    active = cx.binary('copy', fields['constraint_valid'])
    for ids in triangles.T:
        mask = conv.gather_static(cx, fields['valid'], ids)
        selected = cx.select(mask, active, 0.)
        _release(cx, active, mask)
        active = selected
    zero = cx.binary('fill', active, 0.)
    cx.issue('copy_if', active, zero, fields['old_failed'])
    cx.release(zero)
    uv = _masked(cx, active, fields['material'])
    first, second = [cx.binary('sub', uv.cols(col, 2), uv.cols(0, 2)) for col in (2, 4)]
    cx.release(uv)
    det = cx.binary('mul', first.cols(0), second.cols(1))
    mixed = cx.binary('mul', first.cols(1), second.cols(0))
    cx.issue('sub', det, det, mixed)
    cx.issue('abs', mixed, det)
    invertible = _positive(cx, mixed)
    inverse = emit_recip_or(cx, det, invertible, 0., exact=True)
    _release(cx, det, mixed, invertible)
    basis = []
    for left, right, sign in ((second.cols(1), first.cols(1), 1), (second.cols(0), first.cols(0), -1)):
        edge1 = cx.binary('mul', left, inverse)
        edge2 = cx.binary('mul', right, inverse)
        negative = edge1 if sign < 0 else edge2
        cx.issue('neg', negative, negative)
        origin = cx.binary('add', edge1, edge2)
        cx.issue('neg', origin, origin)
        basis.append((origin, edge1, edge2))
    _release(cx, first, second, inverse)
    return active, basis


def _combine(cx, first, second, left, right):
    part = _scale(cx, left, first)
    result = emit_scale_add(cx, part, right, second)
    cx.release(part)
    return result


def _geometry(cx, triangles, basis, active):
    origin, first, second = [conv.gather_static(cx, cx.fields['position'], ids) for ids in triangles.T]
    for edge in (first, second):
        cx.issue('sub', edge, edge, origin)
    cx.release(origin)
    tangents = [_combine(cx, first, second, row[1], row[2]) for row in basis]
    _release(cx, first, second)
    normal = emit_cross(cx, *tangents)
    usable = cx.binary('copy', active)
    lengths, units, inverses = [], [], []
    for tangent in tangents:
        square = emit_dot3(cx, tangent, tangent)
        positive = _positive(cx, square)
        finite = cx.binary('lt', square, float('inf'))
        cx.issue('mul', positive, positive, finite)
        cx.issue('mul', usable, usable, positive)
        safe = cx.select(positive, square, 1.)
        inverse = emit_rsqrt(cx, safe)
        lengths.append(cx.binary('mul', square, inverse))
        units.append(_scale(cx, inverse, tangent))
        inverses.append(inverse)
        for axis in range(3):
            cx.issue('mul', normal.cols(axis), normal.cols(axis), inverse)
        _release(cx, tangent, square, positive, finite, safe)
    area = emit_dot3(cx, normal, normal)
    nonzero = _positive(cx, area)
    cx.issue('mul', usable, usable, nonzero)
    cosine = emit_dot3(cx, *units)
    modes = _join(cx, *lengths, cosine)
    _release(cx, *lengths, cosine, area, nonzero)
    shear = [emit_cross(cx, normal, units[0]), emit_cross(cx, units[1], normal)]
    for vector, inverse in zip(shear, inverses, strict=True):
        for axis in range(3):
            cx.issue('mul', vector.cols(axis), vector.cols(axis), inverse)
    _release(cx, normal, *inverses)
    return modes, usable, units, shear


def _metric(cx, rest, out):
    warp, weft, cosine = (rest.cols(col) for col in range(3))
    cx.issue('mul', out.cols(0), warp, warp)
    cx.issue('mul', out.cols(3), weft, weft)
    cx.issue('mul', out.cols(1), warp, weft)
    cx.issue('mul', out.cols(1), out.cols(1), cosine)
    cx.issue('copy', out.cols(2), out.cols(1))


def _flow(cx, active, modes, dt):
    fields = cx.fields
    old, rest = fields['old_rest'], fields['rest']
    error = cx.binary('sub', modes, old)
    magnitude = cx.binary('abs', error)
    broken = cx.binary('greater', magnitude, fields['failure_limit'])
    count = cx.temp(*active.shape)
    cx.issue('sum_cols', count, broken)
    cx.issue('mul', count, count, active)
    one = cx.temp(*active.shape, nl.int32)
    cx.issue('fill', one, one, 1)
    cx.issue('copy', fields['failed'], fields['old_failed'])
    cx.issue('copy_if', fields['failed'], one, count)
    intact = cx.binary('le', count, 0.)
    cx.issue('mul', active, active, intact)
    _release(cx, magnitude, broken, count, one, intact)

    lower = cx.binary('sub', modes, fields['yield_limit'])
    upper = cx.binary('add', modes, fields['yield_limit'])
    stretch = cx.binary('greater', lower, old)
    squeeze = cx.binary('greater', old, upper)
    target = cx.select(stretch, lower, old)
    cx.issue('copy_if', target, upper, squeeze)
    cx.issue('add', stretch, stretch, squeeze)
    fraction = _scale(cx, dt, fields['flow_rate'])
    partial = cx.binary('lt', fraction, 1.)
    rate = cx.select(partial, fraction, 1.)
    remain = cx.binary('fill', rate, 1.)
    cx.issue('sub', remain, remain, rate)
    cx.issue('mul', remain, remain, old)
    cx.issue('mul', target, target, rate)
    cx.issue('add', target, target, remain)
    candidate = cx.select(stretch, target, old)
    _release(cx, lower, upper, stretch, squeeze, target, fraction, partial, rate, remain)
    cosine = candidate.cols(2)
    limit = 1. - 2.**-24
    for comparison, bound in (('lt', -limit), ('ge', limit)):
        outside = cx.binary(comparison, cosine, bound)
        clipped = cx.binary('fill', cosine, bound)
        cx.issue('copy_if', cosine, clipped, outside)
        _release(cx, outside, clipped)
    metric = fields['rest_metric']
    _metric(cx, candidate, metric)
    det = cx.binary('mul', metric.cols(0), metric.cols(3))
    square = cx.binary('mul', metric.cols(1), metric.cols(1))
    cx.issue('sub', det, det, square)
    positive = _positive(cx, det)
    finite = cx.binary('lt', det, float('inf'))
    commit = cx.binary('mul', active, positive)
    cx.issue('mul', commit, commit, finite)
    cx.issue('copy', rest, old)
    for col in range(3):
        cx.issue('copy_if', rest.cols(col), candidate.cols(col), commit)
    _metric(cx, rest, metric)
    _release(cx, candidate, det, square, positive, finite)

    compliance = _masked(cx, active, fields['compliance'], 1.)
    stiffness = emit_recip(cx, compliance, exact=True)
    residual = cx.binary('sub', modes, rest)
    change = cx.binary('sub', rest, old)
    cx.issue('add', residual, residual, error)
    cx.issue('mul', residual, residual, change)
    cx.issue('mul', residual, residual, stiffness)
    cx.issue('scale', residual, residual, .5)
    released = _positive(cx, residual)
    energy = cx.select(released, residual, 0.)
    total = cx.binary('add', energy.cols(0), energy.cols(1))
    cx.issue('add', total, total, energy.cols(2))
    cx.issue('add', total, fields['old_dissipation'], total)
    cx.issue('copy', fields['dissipation'], fields['old_dissipation'])
    cx.issue('copy_if', fields['dissipation'], total, commit)
    _release(cx, error, stiffness, residual, change, released, energy, total, commit)
    return compliance


def _project(cx, triangles, basis, weights, modes, usable, units, shear, alpha):
    fields = cx.fields
    gradients = []
    for axis in range(2):
        gradients.append([_scale(cx, coef, units[axis]) for coef in basis[axis]])
    gradients.append([_combine(cx, *shear, *coeffs) for coeffs in zip(*basis, strict=True)])
    response = cx.binary('fill', modes, 0.)
    for mode, row in enumerate(gradients):
        for gradient, weight in zip(row, weights, strict=True):
            term = emit_dot3(cx, gradient, gradient)
            cx.issue('mul', term, term, weight)
            cx.issue('add', response.cols(mode), response.cols(mode), term)
            cx.release(term)
    multiplier = fields['multiplier']
    residual = cx.binary('sub', fields['rest'], modes)
    prior = cx.binary('mul', alpha, multiplier)
    cx.issue('sub', residual, residual, prior)
    positive = _positive(cx, response)
    enabled = _masked(cx, usable, positive)
    cx.issue('add', response, response, alpha)
    inverse = emit_recip_or(cx, response, enabled, 0., exact=True)
    delta = cx.select(enabled, residual, 0.)
    cx.issue('mul', delta, delta, inverse)
    # Each mode is a separate scalar solve: a face contributes one row per mode with a response. A face's changes
    # are scaled by the reciprocal of the largest row count among its nodes, for the multipliers and the motion.
    rows = cx.binary('add', enabled.cols(0), enabled.cols(1))
    cx.issue('add', rows, rows, enabled.cols(2))
    _release(cx, prior, residual, response, positive, enabled, inverse)
    count = cx.binary('fill', fields['position'].cols(0), 0.)
    emit_count(cx, count, rows, triangles)
    scale = emit_row_scale(cx, count, triangles)
    _release(cx, count, rows)
    for mode in range(3):
        cx.issue('mul', delta.cols(mode), delta.cols(mode), scale)
    cx.release(scale)
    cx.issue('add', multiplier, multiplier, delta)
    corrections = []
    for weight, vectors in zip(weights, zip(*gradients, strict=True), strict=True):
        part = _combine(cx, vectors[0], vectors[1], delta.cols(0), delta.cols(1))
        correction = emit_scale_add(cx, part, delta.cols(2), vectors[2])
        weighted = _scale(cx, weight, correction)
        corrections.append(_masked(cx, usable, weighted))
        _release(cx, part, correction, weighted, *vectors)
    cx.release(delta)
    position = fields['position']
    total = cx.binary('fill', position, 0.)
    for face, nodes in enumerate(triangles):
        for node, correction in zip(nodes, corrections, strict=True):
            target = total.rows(int(node), 1)
            cx.issue('add', target, target, correction.rows(face, 1))
    moved = cx.binary('add', position, total)
    magnitude = cx.binary('abs', total)
    changed = _positive(cx, magnitude)
    cx.issue('copy_if', position, moved, changed)
    _release(cx, *corrections, total, moved, magnitude, changed)


def emit(cx, model, constants):
    fields = cx.fields
    triangles = model.triangles
    step = fields['timestep']
    node_dt = cx.binary('fill', fields['inv_mass'], 1.)
    cx.issue('mul_rows', node_dt, node_dt, step)
    mass, dynamic = _predict(cx, node_dt)
    weights = [conv.gather_static(cx, mass, ids) for ids in triangles.T]
    cx.release(mass)
    active, basis = _basis(cx, triangles)
    face_dt = cx.binary('fill', active, 1.)
    cx.issue('mul_rows', face_dt, face_dt, step)
    multiplier = fields['multiplier']
    cx.issue('fill', multiplier, multiplier, 0.)
    for iteration in range(max(1, model.iterations)):
        modes, usable, units, shear = _geometry(cx, triangles, basis, active)
        if iteration == 0:
            cx.issue('copy', active, usable)
            compliance = _flow(cx, active, modes, face_dt)
            cx.issue('copy', usable, active)
            cx.issue('mul', face_dt, face_dt, face_dt)
            inverse = emit_recip(cx, face_dt, exact=True)
            alpha = _scale(cx, inverse, compliance)
            _release(cx, compliance, inverse, face_dt)
        if model.iterations:
            _project(cx, triangles, basis, weights, modes, usable, units, shear, alpha)
        _release(cx, modes, usable, *units, *shear)
    _release(cx, active, alpha, *weights, *basis[0], *basis[1])
    inverse = emit_recip(cx, node_dt, exact=True)
    displacement = cx.binary('sub', fields['position'], fields['initial_position'])
    speed = _scale(cx, inverse, displacement)
    velocity = fields['velocity']
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), speed.cols(axis), dynamic)
    _release(cx, inverse, displacement, speed, dynamic, node_dt)


def build(m, G=1):
    cx = conv.Context(G)
    node_fields = ('initial_position', 'initial_velocity', 'acceleration', 'inv_mass', 'valid',
                   'predicted_position', 'position', 'velocity')
    masks = ('old_failed', 'constraint_valid', 'valid', 'failed')
    widths = dict(timestep=1, inv_mass=1, material=6, old_dissipation=1, dissipation=1, rest_metric=4)
    for name in (*BINDING.reads, *BINDING.writes):
        rows = m.particles if name in node_fields else len(m.triangles)
        if name in masks:
            cx.fields[name] = cx.temp(rows, 1, nl.int32)
        else:
            cx.fields[name] = cx.temp(1 if name == 'timestep' else rows, widths.get(name, 3))
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes per partition')

    @nki.jit
    def membrane_kernel(timestep, initial_position, initial_velocity, acceleration, inv_mass, material,
                        old_rest, yield_limit, flow_rate, compliance, old_dissipation, old_failed,
                        valid, constraint_valid, failure_limit):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (timestep, initial_position, initial_velocity, acceleration, inv_mass, material, old_rest,
                  yield_limit, flow_rate, compliance, old_dissipation, old_failed, valid, constraint_valid,
                  failure_limit)
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if name in masks else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       membrane_kernel, shapes[:len(types)], types)


def prepare(timestep, position, velocity, acceleration, inv_mass, material, rest, yield_limit, flow_rate,
            compliance, dissipation, failed, triangles, valid, constraint_valid, iterations, failure_limit=None):
    """Pack dynamic inputs without evaluating any deformation or yield criterion."""
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected a nonnegative iteration count')
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive timestep')
    if position.ndim != 3 or position.shape[2] != 3 or not position.shape[1]:
        raise ValueError('expected (E,P,3) positions with at least one particle')
    envs, particles = position.shape[:2]
    if velocity.shape != position.shape or acceleration.shape != position.shape:
        raise ValueError('expected matching particle vectors')
    if inv_mass.shape != position.shape[:2] or valid.shape != inv_mass.shape:
        raise ValueError('expected per-particle inverse mass and validity')
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu':
        raise ValueError('expected integer triangle triples')
    if (triangles < 0).any() or (triangles >= particles).any():
        raise ValueError('particle index out of range')
    shape = (envs, len(triangles))
    if failed.shape != shape or constraint_valid.shape != shape or dissipation.shape != shape:
        raise ValueError('expected per-face masks and dissipation')
    if any(mask.dtype != np.bool_ for mask in (failed, valid, constraint_valid)):
        raise TypeError('expected boolean masks')
    limits = (yield_limit, flow_rate) if failure_limit is None else (yield_limit, flow_rate, failure_limit)
    modes = (rest, compliance, *limits)
    if material.shape != shape + (3, 2) or any(value.shape != shape + (3,) for value in modes):
        raise ValueError('invalid material or mode shape')
    if any(value.dtype != np.float32 for value in (position, velocity, acceleration, inv_mass, material,
                                                  dissipation, *modes)):
        raise TypeError('expected float32 arrays')
    if not (inv_mass[valid] >= 0).all():
        raise ValueError('expected nonnegative inverse mass')
    used = constraint_valid & ~failed & valid[:, triangles].all(axis=-1)
    if (not all(np.isfinite(value[used]).all() for value in (*modes, material, dissipation))
            or (rest[used, :2] <= 0).any() or (abs(rest[used, 2]) >= 1).any()
            or (compliance[used] <= 0).any() or (dissipation[used] < 0).any()
            or any((value[used] < 0).any() for value in limits)):
        raise ValueError('invalid active material or history')
    if failure_limit is None:
        failure_limit = np.full_like(rest, np.inf)
    if not len(triangles):
        triangles = np.zeros((1, 3), np.int32)
        material = np.zeros((envs, 1, 3, 2), np.float32)
        rest = yield_limit = flow_rate = compliance = failure_limit = np.zeros((envs, 1, 3), np.float32)
        failed = constraint_valid = np.zeros((envs, 1), bool)
        dissipation = np.zeros((envs, 1), np.float32)
    data = SimpleNamespace(nenv=envs, timestep=np.broadcast_to(dt, (envs, 1)), initial_position=position,
                           initial_velocity=velocity, acceleration=acceleration, inv_mass=inv_mass, material=material,
                           old_rest=rest, yield_limit=yield_limit, flow_rate=flow_rate, compliance=compliance,
                           old_dissipation=dissipation, old_failed=failed, valid=valid,
                           constraint_valid=constraint_valid, failure_limit=failure_limit)
    return Model(particles, triangles, int(iterations)), data


def unpack(batches, envs, particles, faces):
    shapes = ((particles, 3),) * 3 + ((faces, 3), (faces, 3), (faces, 2, 2), (faces,), (faces,))
    values = []
    for index, shape in enumerate(shapes):
        dtype = bool if index == 7 else np.float32
        if not envs:
            values.append(np.empty((0, *shape), dtype))
            continue
        physical = np.concatenate([batch[index] for batch in batches])
        rows = physical.reshape(-1, *physical.shape[2:])[:envs, :shape[0]]
        values.append(rows.reshape(envs, *shape).astype(dtype, copy=False))
    return MembraneStep(*values)


def pbd_membrane_plasticity(timestep, position, velocity, acceleration, inv_mass, material, rest, yield_limit,
                            flow_rate, compliance, dissipation, failed, triangles, valid, constraint_valid,
                            iterations, failure_limit=None) -> MembraneStep:
    model, data = prepare(timestep, position, velocity, acceleration, inv_mass, material, rest, yield_limit,
                          flow_rate, compliance, dissipation, failed, triangles, valid, constraint_valid,
                          iterations, failure_limit)
    program = build(model)
    batches = [program.simulate_batch(*args) for args in program.batches(data)]
    return unpack(batches, data.nenv, model.particles, len(triangles))
