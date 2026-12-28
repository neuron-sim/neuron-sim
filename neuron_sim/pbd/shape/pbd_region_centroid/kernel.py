"""Resident Jacobi projections for runtime particle regions, each region scaled by its members' region count."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('pbd_region_centroid',
                  ('timestep', 'position', 'velocity', 'acceleration', 'mass', 'membership',
                   'target', 'compliance', 'fixed', 'valid'),
                  ('predicted_position', 'position', 'velocity', 'centroid', 'error', 'multiplier',
                   'support_reaction', 'no_response'))


def _pack(cx, column):
    row = cx.temp(1, column.shape[0])
    for particle in range(column.shape[0]):
        cx.issue('copy', row.cols(particle), column.rows(particle, 1))
    return row


def _weights(cx, dynamic):
    fields = cx.fields
    mass = cx.select(fields['valid'], fields['mass'], 0.)
    packed = _pack(cx, mass)
    cx.release(mass)
    members = cx.binary('copy', fields['membership'])
    weights = cx.binary('mul_rows', members, packed)
    cx.release(members)
    cx.release(packed)
    total = cx.temp(weights.shape[0], 1)
    cx.issue('sum_cols', total, weights)
    zero = cx.binary('fill', total, 0.)
    occupied = cx.binary('greater', total, zero)
    cx.release(zero)
    inverse = emit_recip_or(cx, total, occupied, 0.)
    cx.release(total)
    for particle in range(weights.shape[1]):
        column = weights.cols(particle)
        cx.issue('mul', column, column, inverse)
    cx.release(inverse)
    inv_mass = emit_recip_or(cx, fields['mass'], dynamic, 0.)
    packed = _pack(cx, inv_mass)
    cx.release(inv_mass)
    mobility = cx.binary('mul_rows', weights, packed)
    cx.release(packed)
    product = cx.binary('mul', weights, mobility)
    response = cx.temp(weights.shape[0], 1)
    cx.issue('sum_cols', response, product)
    cx.release(product)
    return weights, mobility, occupied, response


def _centroid(cx, weights, position, centroid):
    for axis in range(3):
        packed = _pack(cx, position.cols(axis))
        terms = cx.binary('mul_rows', weights, packed)
        cx.release(packed)
        cx.issue('sum_cols', centroid.cols(axis), terms)
        cx.release(terms)


def _columns(cx, matrix):
    """Cache the transposed region coefficients for all three axes."""
    regions, particles = matrix.shape
    result = []
    for region in range(regions):
        column = cx.temp(particles, 3)
        for particle in range(particles):
            cx.issue('copy', column.rows(particle, 1).cols(0), matrix.rows(region, 1).cols(particle))
        for axis in (1, 2):
            cx.issue('copy', column.cols(axis), column.cols(0))
        result.append(column)
    return result


def _counts(cx, dynamic):
    """(P,1) number of solved regions with each particle as a mobile member (member, valid and not fixed)."""
    fields = cx.fields
    regions, particles = fields['membership'].shape
    solved = cx.binary('le', fields['no_response'], 0.)
    wide = cx.temp(regions, particles)
    for particle in range(particles):
        cx.issue('copy', wide.cols(particle), solved)
    cx.release(solved)
    members = cx.binary('copy', fields['membership'])
    cx.issue('mul', wide, wide, members)
    cx.release(members)
    packed = _pack(cx, dynamic)
    cx.issue('mul_rows', wide, wide, packed)
    cx.release(packed)
    row = cx.binary('copy', wide.rows(0, 1))
    for region in range(1, regions):
        cx.issue('add', row, row, wide.rows(region, 1))
    cx.release(wide)
    count = cx.temp(particles, 1)
    for particle in range(particles):
        cx.issue('copy', count.rows(particle, 1), row.cols(particle))
    cx.release(row)
    return count


def _scales(cx, count):
    """(R,1) reciprocal of the largest count among each region's members, one where all are zero."""
    packed = _pack(cx, count)
    wide = cx.binary('copy', cx.fields['membership'])
    cx.issue('mul_rows', wide, wide, packed)
    cx.release(packed)
    cx.issue('neg', wide, wide)
    largest = cx.temp(wide.shape[0], 1)
    cx.issue('min_cols', largest, wide)
    cx.release(wide)
    cx.issue('neg', largest, largest)
    none = cx.binary('le', largest, 0.)
    cx.issue('add', largest, largest, none)
    cx.release(none)
    scale = cx.binary('recip_exact', largest)
    cx.release(largest)
    return scale


def _gather(cx, columns, values):
    result = cx.binary('mul_rows', columns[0], values.rows(0, 1))
    for region, column in enumerate(columns[1:], 1):
        term = cx.binary('mul_rows', column, values.rows(region, 1))
        cx.issue('add', result, result, term)
        cx.release(term)
    return result


def emit(cx, model, constants):
    """Update position and velocity in place after the last snapshot read."""
    _, _, iterations = model
    fields = cx.fields
    step, original, speed = fields['timestep'], fields['position'], fields['velocity']
    valid, fixed = fields['valid'], fields['fixed']
    dynamic = cx.binary('le', fixed, 0.)
    cx.issue('mul', dynamic, dynamic, valid)
    predicted = fields['predicted_position']
    work = cx.binary('mul_rows', fields['acceleration'], step)
    cx.issue('add', work, speed, work)
    cx.issue('mul_rows', work, work, step)
    cx.issue('add', work, original, work)
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), original.cols(axis), valid)
        cx.issue('copy_if', predicted.cols(axis), work.cols(axis), dynamic)
    cx.release(work)
    projected = cx.binary('copy', predicted)
    weights, mobility, occupied, response = _weights(cx, dynamic)
    cx.issue('le', fields['no_response'], response, 0.)
    squared = cx.binary('mul', step, step)
    rate = emit_recip(cx, squared)
    cx.release(squared)
    goal, alpha = cx.temp(*fields['target'].shape), cx.temp(*fields['compliance'].shape)
    cx.issue('fill', goal, goal, 0.)
    cx.issue('fill', alpha, alpha, 0.)
    active = cx.temp(*alpha.shape)
    for axis in range(3):
        cx.issue('le', active.cols(axis), fields['no_response'], 0.)
        cx.issue('copy_if', goal.cols(axis), fields['target'].cols(axis), occupied)
        cx.issue('copy_if', alpha.cols(axis), fields['compliance'].cols(axis), active.cols(axis))
    cx.release(occupied)
    cx.issue('mul_rows', alpha, alpha, rate)
    denominator = cx.temp(*alpha.shape)
    for axis in range(3):
        cx.issue('add', denominator.cols(axis), alpha.cols(axis), response)
    cx.release(response)
    inverse = emit_recip_or(cx, denominator, active, 0.)
    cx.release(active)
    cx.release(denominator)
    columns = _columns(cx, mobility)
    cx.release(mobility)
    centroid, multiplier = fields['centroid'], fields['multiplier']
    cx.issue('fill', multiplier, multiplier, 0.)
    # A region's change is scaled by the reciprocal of the largest solved-region count among its mobile members, for
    # the multiplier, the reaction and the motion alike: a plain sum over-shoots by up to a particle's region count.
    count = _counts(cx, dynamic)
    scale = _scales(cx, count)
    cx.release(count)
    for axis in range(3):
        cx.issue('mul', inverse.cols(axis), inverse.cols(axis), scale)
    cx.release(scale)
    for _ in range(iterations):
        _centroid(cx, weights, projected, centroid)
        residual = cx.binary('sub', centroid, goal)
        change = cx.binary('mul', alpha, multiplier)
        cx.issue('add', residual, residual, change)
        cx.issue('neg', change, residual)
        cx.release(residual)
        cx.issue('mul', change, change, inverse)
        cx.issue('add', multiplier, multiplier, change)
        correction = _gather(cx, columns, change)
        cx.release(change)
        cx.issue('add', projected, projected, correction)
        cx.release(correction)
    for tile in (*columns, inverse, alpha):
        cx.release(tile)
    _centroid(cx, weights, projected, centroid)
    cx.issue('sub', fields['error'], centroid, goal)
    cx.release(goal)
    columns = _columns(cx, weights)
    cx.release(weights)
    force = _gather(cx, columns, multiplier)
    for tile in columns:
        cx.release(tile)
    cx.issue('mul_rows', force, force, rate)
    cx.release(rate)
    cx.issue('neg', force, force)
    reaction = fields['support_reaction']
    cx.issue('fill', reaction, reaction, 0.)
    delta = cx.binary('sub', projected, original)
    inv_step = emit_recip(cx, step)
    cx.issue('mul_rows', delta, delta, inv_step)
    cx.release(inv_step)
    cx.issue('fill', speed, speed, 0.)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), force.cols(axis), fixed)
        cx.issue('copy_if', speed.cols(axis), delta.cols(axis), dynamic)
        cx.issue('copy_if', projected.cols(axis), predicted.cols(axis), fixed)
    cx.issue('copy', original, projected)
    for tile in (projected, delta, force, dynamic):
        cx.release(tile)


def build(m, G=1):
    """Static model: (particle count, region count, Jacobi rounds)."""
    particles, regions, iterations = m
    if any(type(value) is not int for value in m) or min(particles, regions) < 1 or iterations < 0:
        raise ValueError('expected positive particle and region counts and nonnegative rounds')
    cx = conv.Context(G)
    masks = ('membership', 'fixed', 'valid', 'no_response')
    for name in dict.fromkeys((*BINDING.reads, *BINDING.writes)):
        rows = regions if name in ('target', 'compliance', 'centroid', 'error', 'multiplier', 'no_response',
                                   'membership') else particles
        width = 1 if name in ('mass', 'fixed', 'valid', 'no_response') else 3
        if name == 'membership':
            width = particles
        if name == 'timestep':
            rows = 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in masks else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def region_kernel(timestep, position, velocity, acceleration, mass, membership, target, compliance, fixed, valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, mass, membership,
                                       target, compliance, fixed, valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    input_dtypes = tuple(np.int32 if name in masks else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       region_kernel, shapes[:inputs], input_dtypes)


def pack_inputs(timestep, position, velocity, acceleration, mass, membership, target, compliance, fixed, valid):
    """Adapt the standalone reference's shared timestep and membership to Kernel.batches."""
    count, particles, axes = position.shape
    regions = len(membership)
    if axes != 3 or position.shape != velocity.shape or position.shape != acceleration.shape:
        raise ValueError('expected matching (E,P,3) vectors')
    if mass.shape != (count, particles) or fixed.shape != mass.shape or valid.shape != mass.shape:
        raise ValueError('expected per-particle masses and masks')
    if (membership.shape != (regions, particles) or target.shape != (count, regions, 3)
            or compliance.shape != target.shape):
        raise ValueError('expected (R,P) membership and (E,R,3) targets and compliance')
    if any(array.dtype != np.bool_ for array in (fixed, valid, membership)):
        raise TypeError('expected boolean masks')
    if any(array.dtype != np.float32 for array in (position, velocity, acceleration, mass, target, compliance)):
        raise TypeError('expected float32 fields')
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected a finite positive timestep')
    return SimpleNamespace(nenv=count, timestep=np.broadcast_to(step, (count, 3)), position=position,
                           velocity=velocity, acceleration=acceleration, mass=mass, fixed=fixed, valid=valid,
                           membership=np.broadcast_to(membership, (count, regions, particles)),
                           target=target, compliance=compliance)
