"""Resident Jacobi projection of both trace-free triangle metric components, each face scaled by its face count."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as pbd_velocity_recovery
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.types import Binding


class ConformalStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray


BINDING = Binding('pbd_triangle_conformal', ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass',
                                            'reference', 'compliance', 'valid', 'constraint_valid'),
                  ConformalStep._fields)


def _predict(cx):
    fields = cx.fields
    mass = fields['inv_mass']
    zero = cx.binary('fill', mass, 0.)
    positive = cx.binary('greater', mass, zero)
    dynamic = cx.select(fields['valid'], positive, 0.)
    _release(cx, positive, zero)
    target = fields['predicted_position']
    cx.issue('fill', target, target, 0.)
    work = cx.binary('mul_rows', fields['acceleration'], fields['timestep'])
    cx.issue('add', work, fields['velocity'], work)
    cx.issue('mul_rows', work, work, fields['timestep'])
    cx.issue('add', work, fields['position'], work)
    for axis in range(3):
        cx.issue('copy_if', target.cols(axis), fields['position'].cols(axis), fields['valid'])
        cx.issue('copy_if', target.cols(axis), work.cols(axis), dynamic)
    _release(cx, dynamic, work)


def _difference(cx, first, second, third, fourth):
    result = cx.binary('mul', first, second)
    term = cx.binary('mul', third, fourth)
    cx.issue('sub', result, result, term)
    cx.release(term)
    return result


def _material(cx, nodes):
    fields = cx.fields
    ones = cx.binary('fill', fields['inv_mass'], 1.)
    valid = cx.select(fields['valid'], ones, 0.)
    cx.release(ones)
    active = conv.gather_static(cx, valid, nodes[:, 0])
    for indices in nodes.T[1:]:
        mask = conv.gather_static(cx, valid, indices)
        cx.issue('mul', active, active, mask)
        cx.release(mask)
    cx.release(valid)
    enabled = cx.select(fields['constraint_valid'], active, 0.)
    cx.release(active)
    reference = fields['reference']
    edges = []
    for col in range(2, 6):
        edge = cx.binary('sub', reference.cols(col), reference.cols(col % 2))
        edges.append(cx.select(enabled, edge, 0.))
        cx.release(edge)
    uu, uv, vu, vv = edges
    det = _difference(cx, uu, vv, uv, vu)
    magnitude = cx.binary('abs', det)
    inverse = emit_recip_or(cx, det, magnitude, 0.)
    _release(cx, magnitude, det)
    for edge in edges:
        cx.issue('mul', edge, edge, inverse)
    cx.release(inverse)
    for edge in (uv, vu):
        cx.issue('neg', edge, edge)
    step = fields['timestep'].cols(0, 2)
    square = cx.binary('mul', step, step)
    divisor = cx.binary('fill', fields['compliance'], 1.)
    cx.issue('mul_rows', divisor, divisor, square)
    alpha = emit_div(cx, fields['compliance'], divisor)
    for col in range(2):
        masked = cx.select(enabled, alpha.cols(col), 0.)
        cx.issue('copy', alpha.cols(col), masked)
        cx.release(masked)
    _release(cx, enabled, square, divisor)
    return (vv, uv, vu, uu), alpha


def _combine(cx, left, first, right, second, op='add'):
    result = _scale(cx, left, first)
    term = _scale(cx, right, second)
    cx.issue(op, result, result, term)
    cx.release(term)
    return result


def _geometry(cx, nodes, inverse):
    origin, edge1, edge2 = [conv.gather_static(cx, cx.fields['position'], indices) for indices in nodes.T]
    for edge in (edge1, edge2):
        cx.issue('sub', edge, edge, origin)
    first = _combine(cx, inverse[0], edge1, inverse[1], edge2)
    second = _combine(cx, inverse[2], edge1, inverse[3], edge2)
    _release(cx, origin, edge1, edge2)
    dot = emit_dot3(cx, first, second)
    squares = _difference(cx, first, first, second, second)
    scale = cx.temp(len(nodes), 1)
    cx.issue('add', scale, squares.cols(0), squares.cols(1))
    cx.issue('add', scale, scale, squares.cols(2))
    cx.issue('scale', scale, scale, 0.5)
    cx.release(squares)
    gradients = []
    for left, right in zip(inverse[:2], inverse[2:], strict=True):
        gradients.append((_combine(cx, left, second, right, first),
                          _combine(cx, left, first, right, second, 'sub')))
    _release(cx, first, second)
    base = []
    for pair in zip(*gradients, strict=True):
        total = cx.binary('add', *pair)
        cx.issue('neg', total, total)
        base.append(total)
    return (dot, scale), (base, *gradients)


def _solve(cx, residual, gradients, weights, alpha, multiplier, nodes):
    zero = cx.binary('fill', residual[0], 0.)
    matrix = [cx.binary('fill', zero, 0.) for _ in range(3)]
    for (left, right), weight in zip(gradients, weights, strict=True):
        for entry, pair in zip(matrix, ((left, left), (right, right), (left, right)), strict=True):
            term = emit_dot3(cx, *pair)
            cx.issue('mul', term, weight, term)
            cx.issue('add', entry, entry, term)
            cx.release(term)
    cross = matrix[2]
    diagonal, rhs = [], []
    solved = cx.binary('fill', zero, 0.)
    for col, value in enumerate(residual):
        response = matrix[col]
        mask = cx.binary('greater', response, zero)
        cx.issue('add', solved, solved, mask)
        cx.issue('add', response, response, alpha.cols(col))
        diagonal.append(cx.select(mask, response, 1.))
        term = cx.binary('mul', alpha.cols(col), multiplier.cols(col))
        cx.issue('add', term, value, term)
        cx.issue('neg', term, term)
        rhs.append(cx.select(mask, term, 0.))
        _release(cx, mask, response, term, value)
    det = _difference(cx, *diagonal, cross, cross)
    positive = cx.binary('greater', det, zero)
    inverse = emit_recip_or(cx, det, positive, 0.)
    _release(cx, zero, det, positive)
    # One row per face: the two components are one joint solve, counted when either has a response, and both
    # components' changes are scaled by the reciprocal of the largest count among the face's nodes, for the
    # multipliers and the motion alike.
    cx.issue('ge', solved, solved, 0.5)
    count = cx.binary('fill', cx.fields['position'].cols(0), 0.)
    emit_count(cx, count, solved, nodes)
    scale = emit_row_scale(cx, count, nodes)
    _release(cx, count, solved)
    delta = []
    for col in range(2):
        change = _difference(cx, rhs[col], diagonal[1 - col], cross, rhs[1 - col])
        cx.issue('mul', change, change, inverse)
        cx.issue('mul', change, change, scale)
        cx.issue('add', multiplier.cols(col), multiplier.cols(col), change)
        delta.append(change)
    _release(cx, inverse, cross, scale, *diagonal, *rhs)
    return delta


def _project(cx, nodes, iterations):
    fields = cx.fields
    inverse, alpha = _material(cx, nodes)
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    weights = [conv.gather_static(cx, mass, indices) for indices in nodes.T]
    cx.release(mass)
    position = fields['position']
    for _ in range(iterations):
        residual, gradients = _geometry(cx, nodes, inverse)
        delta = _solve(cx, residual, gradients, weights, alpha, fields['multiplier'], nodes)
        moves = []
        for (left, right), weight in zip(gradients, weights, strict=True):
            move = _combine(cx, delta[0], left, delta[1], right)
            for axis in range(3):
                cx.issue('mul', move.cols(axis), move.cols(axis), weight)
            moves.append(move)
            _release(cx, left, right)
        _release(cx, *delta)
        total = cx.binary('fill', position, 0.)
        for face, corners in enumerate(nodes):
            for node, move in zip(corners, moves, strict=True):
                target = total.rows(int(node), 1)
                cx.issue('add', target, target, move.rows(face, 1))
        _release(cx, *moves)
        changed = cx.binary('abs', total)
        cx.issue('add', total, position, total)
        cx.issue('copy_if', position, total, changed)
        _release(cx, changed, total)
    _release(cx, *inverse, alpha, *weights)


def emit(cx, model, constants):
    nodes, iterations = model
    fields = cx.fields
    _predict(cx)
    original = cx.binary('copy', fields['position'])
    cx.issue('copy', fields['position'], fields['predicted_position'])
    cx.issue('fill', fields['multiplier'], fields['multiplier'], 0.)
    if iterations and len(nodes):
        _project(cx, nodes, iterations)
    cx.fields = dict(fields, original_position=original, projected_position=fields['position'])
    pbd_velocity_recovery.emit(cx, None, ())
    cx.fields = fields
    cx.release(original)


def build(triangles, nparticle, iterations, G=1):
    nodes = np.asarray(triangles)
    if nodes.ndim != 2 or nodes.shape[1] != 3 or nodes.dtype.kind not in 'iu':
        raise ValueError('expected integer triangle triples')
    if nodes.size and (nodes.min() < 0 or nodes.max() >= nparticle):
        raise ValueError('particle index out of range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    cx = conv.Context(G)
    faces = max(1, len(nodes))
    shapes = ((1, 3), (nparticle, 3), (nparticle, 3), (nparticle, 3), (nparticle, 1),
              (faces, 6), (faces, 2), (nparticle, 1), (faces, 1))
    for name, shape in zip(BINDING.reads, shapes, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in ('valid', 'constraint_valid') else nl.float32)
    cx.fields['predicted_position'] = cx.temp(nparticle, 3)
    cx.fields['multiplier'] = cx.temp(faces, 2)
    emit(cx, (nodes, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def conformal_kernel(timestep, position, velocity, acceleration, inv_mass, reference, compliance,
                         valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, reference, compliance,
                                       valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       conformal_kernel, shapes[:inputs], (np.float32,) * 7 + (np.int32,) * 2)


def pbd_triangle_conformal(timestep, position, velocity, acceleration, inv_mass, reference, compliance,
                           triangles, valid, constraint_valid, iterations) -> ConformalStep:
    """Simulate a full float32 step with shared static triangle indices."""
    step = np.asarray(timestep, dtype=np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if (position.ndim != 3 or position.shape[2] != 3 or position.shape != velocity.shape
            or position.shape != acceleration.shape):
        raise ValueError('expected matching particle vectors')
    if any(field.dtype != np.float32 for field in (position, velocity, acceleration, inv_mass, reference, compliance)):
        raise TypeError('expected float32 fields')
    nenv, particles = position.shape[:2]
    if valid.shape != (nenv, particles) or valid.dtype != np.bool_ or inv_mass.shape != valid.shape:
        raise ValueError('expected per-particle masks and masses')
    if not (inv_mass[valid] >= 0).all():
        raise ValueError('expected nonnegative inverse masses')
    kernel = build(triangles, particles, iterations)
    shape = (nenv, len(triangles))
    if constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected boolean face validity')
    if reference.shape != shape + (3, 2) or compliance.shape != shape + (2,):
        raise ValueError('expected three local coordinates and two compliances per face')
    active = constraint_valid & valid[:, triangles].all(axis=-1)
    enabled = compliance[active]
    if not np.isfinite(reference[active]).all() or not np.isfinite(enabled).all() or not (enabled >= 0).all():
        raise ValueError('invalid active face data')
    if not nenv or not particles:
        return ConformalStep(position.copy(), position.copy(), velocity.copy(), np.zeros_like(compliance))
    if not len(triangles):
        reference = np.zeros((nenv, 1, 6), np.float32)
        compliance = np.zeros((nenv, 1, 2), np.float32)
        constraint_valid = np.zeros((nenv, 1), bool)
    data = SimpleNamespace(nenv=nenv, timestep=np.broadcast_to(step, (nenv, 3)), position=position,
                           velocity=velocity, acceleration=acceleration, inv_mass=inv_mass, reference=reference,
                           compliance=compliance, valid=valid, constraint_valid=constraint_valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    arrays = [np.concatenate(parts)[:nenv, 0] for parts in zip(*batches, strict=True)]
    return ConformalStep(*arrays[:3], arrays[3][:, :len(triangles)])
