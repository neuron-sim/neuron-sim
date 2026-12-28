"""Resident XPBD weave locking with runtime triangle indices and UV charts, each face scaled by its face count."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as pbd_velocity_recovery
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.pbd.scheduling.pbd_dynamic_topology.kernel import _equal, _scratch
from neuron_sim.pbd.material.pbd_surface_fiber.kernel import _coefficients, _det, _inverse_length, _positive
from neuron_sim.pbd.shape.pbd_vector_angle_limits.kernel import _predict, _scale
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding

BINDING = Binding('pbd_weave_lock',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'material', 'directions',
                   'lower', 'upper', 'compliance', 'triangles', 'valid', 'constraint_valid'),
                  ('predicted_position', 'position', 'velocity', 'multiplier', 'angle'))


class WeaveModel(NamedTuple):
    nparticle: int
    nface: int
    iterations: int


class WeaveLockStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    angle: np.ndarray


def _gather(cx, source, masks):
    result = cx.temp(masks[0].shape[0], source.shape[1])
    cx.issue('fill', result, result, 0.)
    for node, mask in enumerate(masks):
        term = cx.binary('mul_rows', mask.cols(0, source.shape[1]), source.rows(node, 1))
        cx.issue('add', result, result, term)
        cx.release(term)
    return result


def _prepare(cx, model):
    fields = cx.fields
    indices = cx.binary('copy', fields['triangles'])
    active = cx.binary('copy', fields['constraint_valid'])
    valid = cx.binary('copy', fields['valid'])
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    corners, weights = [], []
    for local in range(3):
        masks = []
        for node in range(model.nparticle):
            match = _equal(cx, indices.cols(local), node)
            mask = cx.temp(model.nface, 3)
            for axis in range(3):
                cx.issue('copy', mask.cols(axis), match)
            cx.release(match)
            masks.append(mask)
        corners.append(masks)
        enabled = _gather(cx, valid, masks)
        cx.issue('mul', active, active, enabled)
        cx.release(enabled)
        weights.append(_gather(cx, mass, masks))
    yarns = [fields['directions'].cols(start, 2) for start in (0, 2)]
    independent = _positive(cx, cx.binary('abs', _det(cx, *yarns)))
    cx.issue('mul', active, active, independent)
    coefficients = []
    for yarn in yarns:
        fields['direction'] = yarn
        coefficients.append(_coefficients(cx, active))
    step = fields['timestep'].cols(0)
    inverse = emit_recip(cx, cx.binary('mul', step, step), exact=True)
    alpha = [cx.binary('mul_rows', cx.select(active, fields['compliance'].cols(side), 0.), inverse)
             for side in range(2)]
    bounds = [cx.select(active, fields[name], 0.) for name in ('lower', 'upper')]
    return corners, weights, coefficients, alpha, bounds


def _combine(cx, vectors, factors):
    result = cx.binary('copy', vectors[0])
    other = cx.binary('copy', vectors[1])
    _scale(cx, result, factors[0])
    _scale(cx, other, factors[1])
    cx.issue('add', result, result, other)
    cx.release(other)
    return result


def _geometry(cx, corners, coefficients, final):
    origin, *edges = [_gather(cx, cx.fields['position'], masks) for masks in corners]
    for edge in edges:
        cx.issue('sub', edge, edge, origin)
    area = emit_cross(cx, *edges)
    regular = _positive(cx, emit_dot3(cx, area, area))
    tangents, inverses = [], []
    for slopes in coefficients:
        tangent = _combine(cx, edges, slopes[1:])
        inverse = _inverse_length(cx, emit_dot3(cx, tangent, tangent))
        _scale(cx, tangent, inverse)
        tangents.append(tangent)
        inverses.append(inverse)
    first, second = tangents
    normal = emit_cross(cx, first, second)
    squared = emit_dot3(cx, normal, normal)
    cx.issue('mul', regular, regular, _positive(cx, squared))
    inverse = _inverse_length(cx, squared)
    sine = cx.binary('mul', squared, inverse)
    cosine = emit_dot3(cx, first, second)
    angle = emit_atan2(cx, sine, cosine)
    output = cx.fields['angle']
    cx.issue('fill', output, output, 0.)
    cx.issue('copy_if', output, angle, regular)
    if final:
        return
    _scale(cx, normal, cx.select(regular, inverse, 0.))
    derivatives = (emit_cross(cx, first, normal), emit_cross(cx, normal, second))
    for derivative, factor in zip(derivatives, inverses, strict=True):
        _scale(cx, derivative, factor)
    return [_combine(cx, derivatives, pair) for pair in zip(*coefficients, strict=True)]


def _row_scale(cx, corners, solvable):
    """Return each face's (F,1) ``1 / max(1, largest count among its corners)``; a node counts faces with a response.

    The runtime triangle table rules out the static row table of ``emit_row_scale``: the counts sum the masked
    response flags per node, and the masks gather them back to the faces.
    """
    position = cx.fields['position']
    count = cx.temp(position.shape[0], 1)
    cx.issue('fill', count, count, 0.)
    for node in range(position.shape[0]):
        with _scratch(cx):
            flags = cx.binary('mul', solvable, corners[0][node].cols(0))
            for masks in corners[1:]:
                cx.issue('add', flags, flags, cx.binary('mul', solvable, masks[node].cols(0)))
            target = count.rows(node, 1)
            for face in range(solvable.shape[0]):
                cx.issue('add', target, target, flags.rows(face, 1))
    largest = cx.temp(solvable.shape[0], 3)
    for corner, masks in enumerate(corners):
        with _scratch(cx):
            cx.issue('copy', largest.cols(corner), _gather(cx, count, masks))
    cx.release(count)
    cx.issue('neg', largest, largest)
    hits = cx.temp(solvable.shape[0], 1)
    cx.issue('min_cols', hits, largest)
    cx.release(largest)
    cx.issue('neg', hits, hits)
    with _scratch(cx):
        cx.issue('add', hits, hits, cx.binary('le', hits, 0.))
    scale = emit_recip(cx, hits, exact=True)
    cx.release(hits)
    return scale


def _update(cx, corners, gradients, weights, alpha, bounds):
    angle, history = cx.fields['angle'], cx.fields['multiplier']
    response = cx.binary('fill', angle, 0.)
    for weight, gradient in zip(weights, gradients, strict=True):
        term = emit_dot3(cx, gradient, gradient)
        cx.issue('mul', term, term, weight)
        cx.issue('add', response, response, term)
        cx.release(term)
    solvable = _positive(cx, response)
    # A face counts whenever it has a response, bound or not; the change of its net multiplier toward the one-sided
    # solve is scaled by the reciprocal of the largest count among its nodes, for the multipliers and the motion.
    scale = _row_scale(cx, corners, solvable)
    old = cx.binary('sub', history.cols(0), history.cols(1))
    free = cx.binary('sub', angle, cx.binary('mul', response, old))
    for side, (left, right) in enumerate(((bounds[0], free), (free, bounds[1]))):
        with _scratch(cx):
            excess = cx.binary('sub', left, right)
            inverse = emit_recip_or(cx, cx.binary('add', response, alpha[side]), solvable, 0., exact=True)
            cx.issue('mul', history.cols(side), cx.select(_positive(cx, excess), excess, 0.), inverse)
    delta = cx.binary('sub', history.cols(0), history.cols(1))
    cx.issue('sub', delta, delta, old)
    cx.issue('mul', delta, delta, scale)
    # The net multiplier splits back into its lower and upper sides, so at most one side stays positive.
    with _scratch(cx):
        net = cx.binary('add', old, delta)
        cx.issue('fill', history, history, 0.)
        cx.issue('copy_if', history.cols(0), net, _positive(cx, net))
        cx.issue('neg', net, net)
        cx.issue('copy_if', history.cols(1), net, _positive(cx, net))
    for weight, gradient in zip(weights, gradients, strict=True):
        _scale(cx, gradient, cx.binary('mul', weight, delta))


def _commit(cx, corners, moves):
    position = cx.fields['position']
    total = cx.binary('fill', position, 0.)
    for node in range(position.shape[0]):
        with _scratch(cx):
            contributions = [cx.binary('mul', move, masks[node])
                             for move, masks in zip(moves, corners, strict=True)]
            target = total.rows(node, 1)
            for face in range(moves[0].shape[0]):
                for contribution in contributions:
                    cx.issue('add', target, target, contribution.rows(face, 1))
    changed = _positive(cx, cx.binary('abs', total))
    cx.issue('add', total, total, position)
    cx.issue('copy_if', position, total, changed)


def _step(cx, model):
    fields = cx.fields
    _predict(cx)
    original = fields['position']
    with _scratch(cx):
        fields['position'] = cx.binary('copy', fields['predicted_position'])
        history = fields['multiplier']
        cx.issue('fill', history, history, 0.)
        corners, weights, coefficients, alpha, bounds = _prepare(cx, model)
        for iteration in range(model.iterations + 1):
            with _scratch(cx):
                final = iteration == model.iterations
                gradients = _geometry(cx, corners, coefficients, final)
                if not final:
                    _update(cx, corners, gradients, weights, alpha, bounds)
                    _commit(cx, corners, gradients)
        fields['original_position'] = original
        fields['projected_position'] = fields['position']
        pbd_velocity_recovery.emit(cx, model, ())
        cx.issue('copy', original, fields['position'])


def emit(cx, model, constants):
    bindings = cx.fields
    cx.fields = bindings.copy()
    try:
        _step(cx, model)
    finally:
        cx.fields = bindings


def build(m: WeaveModel, G=1):
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum
           for value, minimum in zip((m.nparticle, m.nface, m.iterations), (1, 1, 0), strict=True)):
        raise ValueError('expected positive particle and face capacities and nonnegative iterations')
    particles, faces = int(m.nparticle), int(m.nface)
    cx = conv.Context(G)
    layout = ((1, 3), (particles, 3), (particles, 3), (particles, 3), (particles, 1), (faces, 6),
              (faces, 4), (faces, 1), (faces, 1), (faces, 2), (faces, 3), (particles, 1), (faces, 1))
    for name, shape in zip(BINDING.reads, layout, strict=True):
        dtype = nl.int32 if name in ('triangles', 'valid', 'constraint_valid') else nl.float32
        cx.fields[name] = cx.temp(*shape, dtype)
    cx.fields['predicted_position'] = cx.temp(particles, 3)
    cx.fields['multiplier'] = cx.temp(faces, 2)
    cx.fields['angle'] = cx.temp(faces, 1)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(layout) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')

    @nki.jit
    def weave_kernel(timestep, position, velocity, acceleration, inv_mass, material, directions, lower, upper,
                     compliance, triangles, valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (timestep, position, velocity, acceleration, inv_mass, material, directions, lower, upper,
                  compliance, triangles, valid, constraint_valid)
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
                       weave_kernel, shapes[:len(layout)], (np.float32,) * 10 + (np.int32,) * 3)


def pbd_weave_lock(timestep, position, velocity, acceleration, inv_mass, material, directions,
                   lower, upper, compliance, triangles, valid, constraint_valid, iterations):
    """Batch a standalone float32 step; an empty mesh uses one disabled physical slot."""
    count, particles = valid.shape
    faces = len(triangles)
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if (triangles.shape != (faces, 3) or triangles.dtype.kind not in 'iu'
            or (triangles < 0).any() or (triangles >= particles).any()):
        raise ValueError('expected three in-range particle indices per face')
    if (any(field.shape != (count, particles, 3) for field in (position, velocity, acceleration))
            or inv_mass.shape != valid.shape or material.shape != (count, faces, 3, 2)
            or directions.shape != (count, faces, 2, 2) or compliance.shape != (count, faces, 2)
            or any(field.shape != (count, faces) for field in (lower, upper, constraint_valid))):
        raise ValueError('inconsistent particle or face shapes')
    particle_fields = (position, velocity, acceleration, inv_mass)
    face_fields = (material, directions, lower, upper, compliance)
    if (valid.dtype != bool or constraint_valid.dtype != bool
            or any(field.dtype != np.float32 for field in (*particle_fields, *face_fields))):
        raise TypeError('expected float32 fields and boolean masks')
    if (inv_mass[valid] < 0).any() or not all(np.isfinite(field[valid]).all() for field in particle_fields):
        raise ValueError('expected finite particle data and nonnegative inverse masses')
    active = constraint_valid & valid[:, triangles].all(axis=-1)
    if (not all(np.isfinite(field[active]).all() for field in face_fields) or (compliance[active] < 0).any()
            or (lower[active] < 0).any() or (lower[active] > upper[active]).any() or (upper[active] > np.pi).any()):
        raise ValueError('expected finite face data, nonnegative compliance and ordered angles in [0, pi]')
    kernel = build(WeaveModel(max(1, particles), max(1, faces), iterations))
    if not count or not particles:
        return WeaveLockStep(position.copy(), position.copy(), velocity.copy(), compliance.copy(), lower.copy())
    if not faces:
        triangles = np.zeros((1, 3), np.int32)
        material, directions, lower, upper, compliance = (
            np.zeros((count, 1, *field.shape[2:]), np.float32) for field in face_fields)
        constraint_valid = np.zeros((count, 1), bool)
    data = SimpleNamespace(nenv=count, timestep=np.broadcast_to(step, (count, 3)), position=position,
                           velocity=velocity, acceleration=acceleration, inv_mass=inv_mass, material=material,
                           directions=directions, lower=lower, upper=upper, compliance=compliance,
                           triangles=np.broadcast_to(triangles, (count, *triangles.shape)), valid=valid,
                           constraint_valid=constraint_valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    fields = [np.concatenate(parts)[:count, 0] for parts in zip(*batches, strict=True)]
    return WeaveLockStep(*fields[:3], fields[3][:, :faces], fields[4][:, :faces, 0])
