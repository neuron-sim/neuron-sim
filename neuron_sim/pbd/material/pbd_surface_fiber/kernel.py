"""Tension-only surface fibers on a static triangle mesh, each face's Jacobi change scaled by its nodes' face count."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('pbd_surface_fiber',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'material', 'direction',
                   'compliance', 'valid', 'constraint_valid'),
                  ('predicted_position', 'position', 'velocity', 'multiplier', 'stretch'))


class FiberModel(NamedTuple):
    nparticle: int
    triangles: np.ndarray
    iterations: int


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _reciprocal_seed(cx, value):
    return cx.binary('recip_exact', value)


def _inverse_length(cx, squared):
    positive = _positive(cx, squared)
    safe = cx.select(positive, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.release(positive)
    return inverse


def _det(cx, first, second):
    result = cx.binary('mul', first.cols(0), second.cols(1))
    other = cx.binary('mul', first.cols(1), second.cols(0))
    cx.issue('sub', result, result, other)
    cx.release(other)
    return result


def _coefficients(cx, active):
    fields = cx.fields
    chart = fields['material']
    edges = []
    for start in (2, 4):
        edge = cx.binary('sub', chart.cols(start, 2), chart.cols(0, 2))
        edges.append(edge)
    determinant = _det(cx, *edges)
    magnitude = cx.binary('abs', determinant)
    usable = _positive(cx, magnitude)
    cx.release(magnitude)
    cx.issue('mul', usable, usable, active)
    inverse = emit_recip_or(cx, determinant, usable, 0., seed=_reciprocal_seed, steps=0)
    cx.release(determinant)
    unit = cx.temp(active.shape[0], 3)
    cx.issue('fill', unit, unit, 0.)
    for axis in range(2):
        cx.issue('copy_if', unit.cols(axis), fields['direction'].cols(axis), usable)
        for edge in edges:
            cx.issue('mul', edge.cols(axis), edge.cols(axis), inverse)
    cx.release(inverse)
    cx.release(_normalize(cx, unit))
    second = _det(cx, unit, edges[1])
    third = _det(cx, edges[0], unit)
    cx.release(unit)
    for edge in edges:
        cx.release(edge)
    for coefficient in (second, third):
        masked = cx.select(usable, coefficient, 0.)
        cx.issue('copy', coefficient, masked)
        cx.release(masked)
    cx.release(usable)
    first = cx.binary('add', second, third)
    cx.issue('neg', first, first)
    return first, second, third


def _prepare(cx, nodes, mass):
    fields = cx.fields
    active = cx.temp(len(nodes), 1)
    cx.issue('copy', active, fields['constraint_valid'])
    for indices in nodes.T:
        valid = conv.gather_static(cx, fields['valid'], indices)
        cx.issue('mul', active, active, valid)
        cx.release(valid)
    coefficients = _coefficients(cx, active)
    alpha = cx.select(active, fields['compliance'], 0.)
    cx.release(active)
    squared = cx.binary('mul', fields['timestep'], fields['timestep'])
    inverse = emit_recip(cx, squared, seed=_reciprocal_seed, steps=0)
    cx.release(squared)
    cx.issue('mul_rows', alpha, alpha, inverse)
    cx.release(inverse)
    weights = [conv.gather_static(cx, mass, indices) for indices in nodes.T]
    response = cx.binary('fill', alpha, 0.)
    for weight, coefficient in zip(weights, coefficients, strict=True):
        term = cx.binary('mul', coefficient, coefficient)
        cx.issue('mul', term, term, weight)
        cx.issue('add', response, response, term)
        cx.release(term)
    positive = _positive(cx, response)
    cx.issue('add', response, response, alpha)
    factor = emit_recip_or(cx, response, positive, 0., seed=_reciprocal_seed, steps=0)
    cx.release(response)
    return coefficients, weights, alpha, factor, positive


def _sample(cx, nodes, coefficients, final):
    position = cx.fields['position']
    origin = conv.gather_static(cx, position, nodes[:, 0])
    tangent = cx.binary('fill', origin, 0.)
    for local in (1, 2):
        edge = conv.gather_static(cx, position, nodes[:, local])
        cx.issue('sub', edge, edge, origin)
        for axis in range(3):
            cx.issue('mul', edge.cols(axis), edge.cols(axis), coefficients[local])
        cx.issue('add', tangent, tangent, edge)
        cx.release(edge)
    cx.release(origin)
    squared = emit_dot3(cx, tangent, tangent)
    inverse = _inverse_length(cx, squared)
    cx.issue('mul', cx.fields['stretch'], squared, inverse)
    cx.release(squared)
    if not final:
        for axis in range(3):
            cx.issue('mul', tangent.cols(axis), tangent.cols(axis), inverse)
    cx.release(inverse)
    return tangent


def _project(cx, nodes, tangent, coefficients, weights, alpha, factor, responsive):
    stretch, tension = cx.fields['stretch'], cx.fields['multiplier']
    residual = cx.binary('offset', stretch, -1.)
    soft = cx.binary('mul', alpha, tension)
    cx.issue('sub', residual, residual, soft)
    cx.release(soft)
    cx.issue('mul', residual, residual, factor)
    cx.issue('add', residual, tension, residual)
    positive = _positive(cx, residual)
    extended = _positive(cx, stretch)
    cx.issue('mul', positive, positive, extended)
    # A face counts at its nodes when it can move them (positive response, nonzero fiber), slack or taut.
    count = cx.binary('fill', cx.fields['inv_mass'], 0.)
    cx.issue('mul', extended, extended, responsive)
    emit_count(cx, count, extended, nodes)
    cx.release(extended)
    updated = cx.select(positive, residual, 0.)
    cx.release(positive)
    cx.release(residual)
    change = cx.binary('sub', tension, updated)
    cx.release(updated)
    # A face's change is scaled by the reciprocal of the largest count among its nodes, for the multiplier and the
    # motion alike.
    scale = emit_row_scale(cx, count, nodes)
    cx.release(count)
    cx.issue('mul', change, change, scale)
    cx.release(scale)
    cx.issue('sub', tension, tension, change)
    position = cx.fields['position']
    total = cx.binary('fill', position, 0.)
    moves = []
    for coefficient, weight in zip(coefficients, weights, strict=True):
        scale = cx.binary('mul', change, weight)
        move = cx.temp(*tangent.shape)
        for axis in range(3):
            cx.issue('mul', move.cols(axis), tangent.cols(axis), coefficient)
            cx.issue('mul', move.cols(axis), move.cols(axis), scale)
        cx.release(scale)
        moves.append(move)
    cx.release(change)
    for face, triangle in enumerate(nodes):
        for local, particle in enumerate(triangle):
            target = total.rows(int(particle), 1)
            cx.issue('add', target, target, moves[local].rows(face, 1))
    for move in moves:
        cx.release(move)
    magnitude = cx.binary('abs', total)
    changed = _positive(cx, magnitude)
    cx.release(magnitude)
    cx.issue('add', total, position, total)
    cx.issue('copy_if', position, total, changed)
    cx.release(changed)
    cx.release(total)


def emit(cx, model, constants):
    fields = cx.fields
    position, velocity = fields['position'], fields['velocity']
    predicted, step = fields['predicted_position'], fields['timestep']
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    dynamic = _positive(cx, mass)
    original = cx.binary('copy', position)
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        speed = cx.binary('mul_rows', fields['acceleration'].cols(axis), step)
        cx.issue('add', speed, velocity.cols(axis), speed)
        cx.issue('mul_rows', speed, speed, step)
        cx.issue('add', speed, position.cols(axis), speed)
        cx.issue('copy_if', predicted.cols(axis), position.cols(axis), fields['valid'])
        cx.issue('copy_if', predicted.cols(axis), speed, dynamic)
        cx.release(speed)
    cx.issue('copy', position, predicted)
    tension = fields['multiplier']
    cx.issue('fill', tension, tension, 0.)
    coefficients, weights, alpha, factor, responsive = _prepare(cx, model.triangles, mass)
    cx.release(mass)
    for iteration in range(model.iterations + 1):
        tangent = _sample(cx, model.triangles, coefficients, iteration == model.iterations)
        if iteration < model.iterations:
            _project(cx, model.triangles, tangent, coefficients, weights, alpha, factor, responsive)
        cx.release(tangent)
    for tile in (*coefficients, *weights, alpha, factor, responsive):
        cx.release(tile)
    inverse = emit_recip(cx, step, seed=_reciprocal_seed, steps=0)
    cx.issue('sub', original, position, original)
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        speed = cx.binary('mul_rows', original.cols(axis), inverse)
        cx.issue('copy_if', velocity.cols(axis), speed, dynamic)
        cx.release(speed)
    cx.release(original)
    cx.release(inverse)
    cx.release(dynamic)


def build(m: FiberModel, G=1):
    nodes = np.asarray(m.triangles)
    if nodes.ndim != 2 or nodes.shape[1] != 3 or not len(nodes) or nodes.dtype.kind not in 'iu':
        raise ValueError('expected nonempty integer triangle triples')
    if (nodes < 0).any() or (nodes >= m.nparticle).any():
        raise ValueError('particle index out of range')
    if isinstance(m.iterations, bool) or not isinstance(m.iterations, (int, np.integer)) or m.iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = conv.Context(G)
    particles, faces = m.nparticle, len(nodes)
    layout = ((1, 1), (particles, 3), (particles, 3), (particles, 3), (particles, 1), (faces, 6),
              (faces, 2), (faces, 1), (particles, 1), (faces, 1))
    for name, shape in zip(BINDING.reads, layout, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in ('valid', 'constraint_valid') else nl.float32)
    cx.fields['predicted_position'] = cx.temp(particles, 3)
    for name in ('multiplier', 'stretch'):
        cx.fields[name] = cx.temp(faces, 1)
    emit(cx, FiberModel(particles, nodes, int(m.iterations)), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(layout) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')

    @nki.jit
    def fiber_kernel(timestep, position, velocity, acceleration, inv_mass, material, direction, compliance,
                     valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (timestep, position, velocity, acceleration, inv_mass, material, direction, compliance,
                  valid, constraint_valid)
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
                       fiber_kernel, shapes[:len(layout)], (np.float32,) * 8 + (np.int32,) * 2)
