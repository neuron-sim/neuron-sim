"""Resident unilateral tetrahedron projections, each cell's Jacobi change scaled by its nodes' cell count."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('pbd_orientation_barrier',
                  ('timestep', 'original_position', 'original_velocity', 'acceleration', 'inv_mass', 'reference',
                   'valid', 'min_ratio', 'compliance', 'constraint_valid'),
                  ('predicted_position', 'position', 'velocity', 'multiplier', 'volume_ratio', 'solvable'))


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _geometry(cx, points, nodes, inverse=None):
    origin, first, second, third = [conv.gather_static(cx, points, indices) for indices in nodes.T]
    for edge in (first, second, third):
        cx.issue('sub', edge, edge, origin)
    cx.release(origin)
    normal = emit_cross(cx, second, third)
    determinant = emit_dot3(cx, first, normal)
    if inverse is not None:
        cx.issue('mul', cx.fields['volume_ratio'], determinant, inverse)
        cx.release(determinant)
        tail = (normal, emit_cross(cx, third, first), emit_cross(cx, first, second))
        head = cx.binary('add', tail[0], tail[1])
        cx.issue('add', head, head, tail[2])
        cx.issue('neg', head, head)
        gradients = (head, *tail)
        for gradient in gradients:
            for axis in range(3):
                cx.issue('mul', gradient.cols(axis), gradient.cols(axis), inverse)
    else:
        cx.release(normal)
    for edge in (first, second, third):
        cx.release(edge)
    return determinant if inverse is None else gradients


def _project(cx, nodes, gradients, weights, response, active, alpha):
    fields = cx.fields
    multiplier = fields['multiplier']
    residual = cx.binary('sub', fields['volume_ratio'], fields['min_ratio'])
    soft = cx.binary('mul', alpha, multiplier)
    cx.issue('add', residual, residual, soft)
    cx.release(soft)
    denom = cx.binary('add', response, alpha)
    safe = cx.select(active, denom, 1.)
    cx.release(denom)
    numerator = cx.select(active, residual, 0.)
    cx.release(residual)
    change = emit_div(cx, numerator, safe)
    cx.release(numerator)
    cx.release(safe)
    # Every enabled cell with a response counts, binding or not; a cell's change is scaled by the reciprocal of the
    # largest count among its nodes before the clamp, for the multiplier and the motion alike.
    count = cx.binary('fill', fields['inv_mass'], 0.)
    emit_count(cx, count, active, nodes)
    factor = emit_row_scale(cx, count, nodes)
    cx.release(count)
    cx.issue('mul', change, change, factor)
    cx.release(factor)
    cx.issue('sub', change, multiplier, change)
    positive = _positive(cx, change)
    updated = cx.select(positive, change, 0.)
    cx.release(positive)
    cx.issue('sub', change, updated, multiplier)
    cx.issue('copy', multiplier, updated)
    cx.release(updated)
    for gradient, weight in zip(gradients, weights, strict=True):
        scale = cx.binary('mul', change, weight)
        for axis in range(3):
            cx.issue('mul', gradient.cols(axis), gradient.cols(axis), scale)
        cx.release(scale)
    cx.release(change)
    position = fields['position']
    total = cx.binary('fill', position, 0.)
    for cell, endpoints in enumerate(nodes):
        for node, correction in zip(endpoints, gradients, strict=True):
            target = total.rows(int(node), 1)
            cx.issue('add', target, target, correction.rows(cell, 1))
    moved = cx.binary('add', position, total)
    magnitude = cx.binary('abs', total)
    moving = _positive(cx, magnitude)
    cx.issue('copy_if', position, moved, moving)
    for tile in (total, moved, magnitude, moving):
        cx.release(tile)


def _solve(cx, nodes, iterations, mass):
    fields = cx.fields
    determinant = _geometry(cx, fields['reference'], nodes)
    magnitude = cx.binary('abs', determinant)
    nonsingular = _positive(cx, magnitude)
    cx.release(magnitude)
    inverse = emit_recip_or(cx, determinant, nonsingular, 0.)
    cx.release(determinant)
    enabled = cx.select(fields['constraint_valid'], nonsingular, 0.)
    cx.release(nonsingular)
    weights = []
    for indices in nodes.T:
        valid = conv.gather_static(cx, fields['valid'], indices)
        cx.issue('mul', enabled, enabled, valid)
        cx.release(valid)
        weights.append(conv.gather_static(cx, mass, indices))
    step = cx.binary('fill', enabled, 1.)
    cx.issue('mul_rows', step, step, fields['timestep'].cols(0))
    cx.issue('mul', step, step, step)
    compliance = cx.select(enabled, fields['compliance'], 0.)
    alpha = emit_div(cx, compliance, step)
    cx.release(compliance)
    cx.release(step)
    cx.issue('fill', fields['multiplier'], fields['multiplier'], 0.)
    for iteration in range(iterations + 1):
        gradients = _geometry(cx, fields['position'], nodes, inverse)
        response = cx.binary('fill', enabled, 0.)
        for gradient, weight in zip(gradients, weights, strict=True):
            term = emit_dot3(cx, gradient, gradient)
            cx.issue('mul', term, term, weight)
            cx.issue('add', response, response, term)
            cx.release(term)
        active = _positive(cx, response)
        cx.issue('mul', active, active, enabled)
        if iteration == iterations:
            cx.issue('copy', fields['solvable'], active)
        else:
            _project(cx, nodes, gradients, weights, response, active, alpha)
        for tile in (*gradients, response, active):
            cx.release(tile)
    for tile in (*weights, inverse, enabled, alpha):
        cx.release(tile)


def emit(cx, model, constants):
    nodes, iterations = model
    fields = cx.fields
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    dynamic = _positive(cx, mass)
    original, step = fields['original_position'], fields['timestep']
    predicted, position = fields['predicted_position'], fields['position']
    drift = cx.binary('mul_rows', fields['acceleration'], step)
    cx.issue('add', drift, fields['original_velocity'], drift)
    cx.issue('mul_rows', drift, drift, step)
    cx.issue('add', drift, original, drift)
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), original.cols(axis), fields['valid'])
        cx.issue('copy_if', predicted.cols(axis), drift.cols(axis), dynamic)
    cx.release(drift)
    cx.issue('copy', position, predicted)
    if len(nodes):
        _solve(cx, nodes, iterations, mass)
    cx.release(mass)
    delta = cx.binary('sub', position, original)
    dt = cx.binary('fill', delta, 1.)
    cx.issue('mul_rows', dt, dt, step)
    recovered = emit_div(cx, delta, dt)
    velocity = fields['velocity']
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), recovered.cols(axis), dynamic)
    for tile in (dynamic, recovered, dt, delta):
        cx.release(tile)


def build(endpoints, nparticle, iterations, G=1):
    """Specialize topology and round count; broadcast dt to xyz and reference to environments at launch."""
    nodes = np.asarray(endpoints)
    if nodes.ndim != 2 or nodes.shape[1] != 4 or nodes.dtype.kind not in 'iu':
        raise ValueError('expected integer endpoint quadruples')
    if nparticle <= 0 or any(not 0 <= int(node) < nparticle for node in nodes.flat):
        raise ValueError('invalid particle range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = conv.Context(G)
    reads = BINDING.reads if len(nodes) else BINDING.reads[:7]
    writes = BINDING.writes if len(nodes) else BINDING.writes[:3]
    for name in (*reads, *writes):
        cell = name in (*BINDING.reads[7:], *BINDING.writes[3:])
        rows = len(nodes) if cell else (1 if name == 'timestep' else nparticle)
        width = 1 if cell or name in ('valid', 'inv_mass') else 3
        dtype = nl.int32 if name in ('valid', 'constraint_valid', 'solvable') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx, (nodes, int(iterations)), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += len(reads) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')

    @nki.jit
    def barrier(timestep, original_position, original_velocity, acceleration, inv_mass, reference, valid,
                min_ratio=None, compliance=None, constraint_valid=None):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (timestep, original_position, original_velocity, acceleration, inv_mass, reference, valid,
                  min_ratio, compliance, constraint_valid)
        for index in range(len(reads)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        if len(outputs) == 3:
            return result[0], result[1], result[2]
        return result[0], result[1], result[2], result[3], result[4], result[5]

    types = tuple(np.int32 if name in ('valid', 'constraint_valid') else np.float32 for name in reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       barrier, shapes[:len(reads)], types, reads, writes)
