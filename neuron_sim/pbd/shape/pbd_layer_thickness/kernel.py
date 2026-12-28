"""Resident Jacobi projection of signed thickness between bound triangle pairs, each pair scaled by its nodes'
pair count."""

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
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class Model(NamedTuple):
    nparticle: int
    bindings: np.ndarray
    iterations: int


class LayerThickness(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    gap: np.ndarray
    multiplier: np.ndarray
    no_response: np.ndarray


BINDING = Binding('pbd_layer_thickness', ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass',
                                         'weights', 'thickness', 'compliance', 'valid', 'constraint_valid'),
                  LayerThickness._fields)


def _scale(cx, vector, scalar):
    for axis in range(3):
        cx.issue('mul', vector.cols(axis), vector.cols(axis), scalar)


def _predict(cx):
    fields = cx.fields
    target = fields['predicted_position']
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    dynamic = cx.binary('greater', mass, zero)
    cx.release(zero)
    work = cx.binary('mul_rows', fields['acceleration'], fields['timestep'])
    cx.issue('add', work, fields['velocity'], work)
    cx.issue('mul_rows', work, work, fields['timestep'])
    cx.issue('add', work, fields['position'], work)
    cx.issue('fill', target, target, 0.)
    for axis in range(3):
        cx.issue('copy_if', target.cols(axis), fields['position'].cols(axis), fields['valid'])
        cx.issue('copy_if', target.cols(axis), work.cols(axis), dynamic)
    cx.release(work)
    cx.release(dynamic)
    return mass


def _face(cx, first, second, third):
    left = cx.binary('sub', second, first)
    right = cx.binary('sub', third, first)
    normal = emit_cross(cx, left, right)
    cx.release(left)
    cx.release(right)
    return normal, emit_dot3(cx, normal, normal)


def _anchor(cx, points, weights):
    anchor = cx.binary('copy', points[0])
    _scale(cx, anchor, weights[0])
    for point, weight in zip(points[1:], weights[1:], strict=True):
        term = cx.binary('copy', point)
        _scale(cx, term, weight)
        cx.issue('add', anchor, anchor, term)
        cx.release(term)
    return anchor


def _geometry(cx, points, weights, active):
    normal, area2 = _face(cx, *points[:3])
    other, other2 = _face(cx, *points[3:])
    cx.release(other)
    zero = cx.binary('fill', area2, 0.)
    usable = cx.binary('greater', area2, zero)
    enabled = cx.binary('greater', other2, zero)
    cx.release(other2)
    cx.release(zero)
    cx.issue('mul', usable, usable, enabled)
    cx.issue('mul', usable, usable, active)
    cx.release(enabled)
    safe = cx.select(usable, area2, 1.)
    cx.release(area2)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.issue('mul', inverse, inverse, usable)
    _scale(cx, normal, inverse)
    reference = _anchor(cx, points[:3], weights[:3])
    tangent = _anchor(cx, points[3:], weights[3:])
    cx.issue('sub', tangent, tangent, reference)
    cx.release(reference)
    distance = emit_dot3(cx, normal, tangent)
    gap = cx.fields['gap']
    cx.issue('fill', gap, gap, 0.)
    cx.issue('copy_if', gap, distance, usable)
    cx.release(distance)
    component = cx.binary('copy', normal)
    _scale(cx, component, gap)
    cx.issue('sub', tangent, tangent, component)
    cx.release(component)
    _scale(cx, tangent, inverse)
    cx.release(inverse)
    gradients = []
    for index, weight in enumerate(weights):
        direct = cx.binary('copy', normal)
        _scale(cx, direct, weight)
        if index < 3:
            edge = cx.binary('sub', points[(index + 1) % 3], points[(index + 2) % 3])
            rotation = emit_cross(cx, edge, tangent)
            cx.issue('sub', direct, rotation, direct)
            cx.release(rotation)
            cx.release(edge)
        gradients.append(direct)
    cx.release(normal)
    cx.release(tangent)
    return gradients, usable


def _project(cx, endpoints, projected, gradients, masses, response, movable, alpha):
    fields = cx.fields
    residual = cx.binary('sub', fields['gap'], fields['thickness'])
    history = cx.binary('mul', alpha, fields['multiplier'])
    cx.issue('add', residual, residual, history)
    cx.release(history)
    cx.issue('neg', residual, residual)
    numerator = cx.select(movable, residual, 0.)
    cx.release(residual)
    cx.issue('add', response, response, alpha)
    divisor = cx.select(movable, response, 1.)
    delta = emit_div(cx, numerator, divisor, exact=True)
    cx.release(divisor)
    cx.release(numerator)
    # Every enabled pair with a response counts, whatever its gap; a pair's change is scaled by the reciprocal of the
    # largest count among its nodes, for the multiplier and the motion alike.
    count = cx.binary('fill', fields['inv_mass'], 0.)
    emit_count(cx, count, movable, endpoints)
    scale = emit_row_scale(cx, count, endpoints)
    cx.release(count)
    cx.issue('mul', delta, delta, scale)
    cx.release(scale)
    cx.issue('add', fields['multiplier'], fields['multiplier'], delta)
    for gradient, mass in zip(gradients, masses, strict=True):
        factor = cx.binary('mul', delta, mass)
        _scale(cx, gradient, factor)
        cx.release(factor)
    cx.release(delta)
    total = cx.binary('fill', projected, 0.)
    for row, nodes in enumerate(endpoints):
        for node, gradient in zip(nodes, gradients, strict=True):
            dest = total.rows(int(node), 1)
            cx.issue('add', dest, dest, gradient.rows(row, 1))
    updated = cx.binary('add', projected, total)
    magnitude = cx.binary('abs', total)
    cx.issue('fill', total, total, 0.)
    cx.issue('greater', magnitude, magnitude, total)
    cx.issue('copy_if', projected, updated, magnitude)
    cx.release(magnitude)
    cx.release(total)
    cx.release(updated)


def emit(cx, model, constants):
    fields = cx.fields
    endpoints = model.bindings.reshape(-1, 6)
    mass = _predict(cx)
    original = cx.binary('copy', fields['position'])
    projected = fields['position']
    cx.issue('copy', projected, fields['predicted_position'])
    active = cx.binary('copy', fields['constraint_valid'])
    masses = []
    for nodes in endpoints.T:
        valid = conv.gather_static(cx, fields['valid'], nodes)
        cx.issue('mul', active, active, valid)
        cx.release(valid)
        masses.append(conv.gather_static(cx, mass, nodes))
    cx.release(mass)
    weights = [cx.select(active, fields['weights'].cols(index), 0.) for index in range(6)]
    dt = cx.binary('fill', fields['compliance'], 1.)
    cx.issue('mul_rows', dt, dt, fields['timestep'].cols(0))
    cx.issue('mul', dt, dt, dt)
    alpha = emit_div(cx, fields['compliance'], dt, exact=True)
    cx.release(dt)
    cx.issue('fill', fields['multiplier'], fields['multiplier'], 0.)
    for sweep in range(model.iterations + 1):
        points = [conv.gather_static(cx, projected, nodes) for nodes in endpoints.T]
        gradients, usable = _geometry(cx, points, weights, active)
        for point in points:
            cx.release(point)
        response = cx.binary('fill', active, 0.)
        for gradient, mobility in zip(gradients, masses, strict=True):
            term = emit_dot3(cx, gradient, gradient)
            cx.issue('mul', term, term, mobility)
            cx.issue('add', response, response, term)
            cx.release(term)
        zero = cx.binary('fill', response, 0.)
        movable = cx.binary('greater', response, zero)
        cx.release(zero)
        cx.issue('mul', movable, movable, usable)
        if sweep == model.iterations:
            cx.issue('le', fields['no_response'], movable, 0.)
        else:
            _project(cx, endpoints, projected, gradients, masses, response, movable, alpha)
        for tile in (*gradients, usable, movable, response):
            cx.release(tile)
    for tile in (*weights, *masses, active, alpha):
        cx.release(tile)
    cx.fields = dict(fields, original_position=original, projected_position=projected)
    pbd_velocity_recovery.emit(cx, model.nparticle, ())
    cx.fields = fields
    cx.release(original)


def build(m, G=1):
    """Specialize to particle count, shared topology and a static sweep count."""
    nodes = np.asarray(m.bindings)
    if nodes.ndim != 3 or nodes.shape[1:] != (2, 3) or nodes.dtype.kind not in 'iu':
        raise ValueError('expected integer (C,2,3) bindings')
    if not ((nodes >= 0) & (nodes < m.nparticle)).all():
        raise ValueError('binding index out of range')
    if not isinstance(m.iterations, (int, np.integer)) or isinstance(m.iterations, bool) or m.iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = conv.Context(G)
    for name in dict.fromkeys((*BINDING.reads, *BINDING.writes)):
        rows = m.nparticle if name in ('position', 'velocity', 'acceleration', 'inv_mass', 'valid',
                                       'predicted_position') else len(nodes)
        width = 3 if name in ('timestep', 'position', 'velocity', 'acceleration', 'predicted_position') else 1
        mask = name in ('valid', 'constraint_valid', 'no_response')
        cx.fields[name] = cx.temp(1 if name == 'timestep' else rows, 6 if name == 'weights' else width,
                                  nl.int32 if mask else nl.float32)
    emit(cx, Model(m.nparticle, nodes, int(m.iterations)), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def thickness_kernel(timestep, position, velocity, acceleration, inv_mass, weights, thickness, compliance,
                         valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, weights, thickness,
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
                       thickness_kernel, shapes[:inputs], (np.float32,) * 8 + (np.int32,) * 2)


def pbd_layer_thickness(timestep, position, velocity, acceleration, inv_mass, weights, thickness,
                        compliance, bindings, valid, constraint_valid, iterations) -> LayerThickness:
    """Run the float32 step with the host shapes of the standalone PBD interface."""
    nenv, particles = position.shape[:2]
    shape = (nenv, len(bindings))
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    floats = (position, velocity, acceleration, inv_mass, weights, thickness, compliance)
    if (any(array.dtype != np.float32 for array in floats)
            or valid.dtype != bool or constraint_valid.dtype != bool):
        raise TypeError('expected float32 inputs and boolean masks')
    if (any(array.shape != (nenv, particles, 3) for array in (position, velocity, acceleration))
            or inv_mass.shape != valid.shape or valid.shape != (nenv, particles) or weights.shape != (*shape, 2, 3)
            or any(array.shape != shape for array in (thickness, compliance, constraint_valid))):
        raise ValueError('inconsistent particle or constraint shapes')
    if not np.isfinite(inv_mass[valid]).all() or not (inv_mass[valid] >= 0).all():
        raise ValueError('expected finite nonnegative inverse masses')
    if not len(bindings) and particles:
        bindings = np.zeros((1, 2, 3), np.int32)
        weights = np.zeros((nenv, 1, 2, 3), np.float32)
        thickness = compliance = np.zeros((nenv, 1), np.float32)
        constraint_valid = np.zeros((nenv, 1), bool)
    kernel = build(Model(particles, bindings, iterations))
    active = constraint_valid & valid[:, bindings].all(axis=(-2, -1))
    pairs = bindings[active.any(axis=0)]
    if (pairs[:, 0, :, None] == pairs[:, 1, None, :]).any():
        raise ValueError('active layers must have disjoint nodes')
    bary = weights[active]
    if not ((bary >= 0) & (bary <= 1)).all() or (abs(bary.sum(axis=-1) - 1) > 3 * np.finfo(np.float32).eps).any():
        raise ValueError('expected normalized barycentric weights')
    for values in (thickness[active], compliance[active]):
        if not np.isfinite(values).all() or not (values >= 0).all():
            raise ValueError('expected finite nonnegative thickness and compliance')
    if not nenv or not particles:
        return LayerThickness(position.copy(), position.copy(), velocity.copy(), np.empty(shape, np.float32),
                              np.empty(shape, np.float32), np.empty(shape, bool))
    data = SimpleNamespace(nenv=nenv, timestep=np.broadcast_to(dt, (nenv, 3)), position=position, velocity=velocity,
                           acceleration=acceleration, inv_mass=inv_mass, weights=weights, thickness=thickness,
                           compliance=compliance, valid=valid, constraint_valid=constraint_valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    values = [np.concatenate(parts)[:nenv, 0] for parts in zip(*batches, strict=True)]
    rows = [tile[:, :shape[1], 0] for tile in values[3:]]
    return LayerThickness(*values[:3], rows[0], rows[1], rows[2].astype(bool))
