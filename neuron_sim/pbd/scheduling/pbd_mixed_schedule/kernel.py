"""Resident XPBD sweeps with per-environment ordered groups of family IDs."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_angle_step import kernel as pbd_angle_step
from neuron_sim.pbd.core.pbd_area_step import kernel as pbd_area_step
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.pbd.core.pbd_distance import kernel as pbd_distance
from neuron_sim.pbd.core.pbd_mixed_step import kernel as pbd_mixed_step
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pbd_mixed_schedule',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid',
                   'rest', 'compliance', 'constraint_valid', 'schedule'),
                  ('predicted_position', 'position', 'velocity', 'multiplier', 'residual'))


def _geometry(cx, family, nodes, active, rest):
    position = cx.fields['position']
    points = [conv.gather_static(cx, position, indices) for indices in nodes.T]
    mask = cx.binary('copy', active)
    if family == 1:
        edge = cx.binary('sub', *points)
        value = pbd_distance._normalize(cx, edge)
        gradients = (edge, cx.binary('neg', edge))
    elif family == 2:
        for endpoint in (points[0], points[2]):
            cx.issue('sub', endpoint, endpoint, points[1])
            square = emit_dot3(cx, endpoint, endpoint)
            undefined = cx.binary('le', square, 0.)
            cx.issue('fill', square, square, 0.)
            cx.issue('copy_if', mask, square, undefined)
            cx.release(square)
            cx.release(undefined)
        value, gradients = pbd_angle_step._gradients(cx, position, nodes, mask)
    else:
        value, gradients = pbd_area_step._geometry(cx, points)
    for point in points:
        cx.release(point)
    cx.issue('sub', value, value, rest)
    gap = cx.select(mask, value, 0.)
    cx.release(value)
    cx.release(mask)
    return gap, gradients


def _solve(cx, group, family, nodes, active, weights, rest, alpha, previous):
    """Return the solved-row flags, the unscaled multiplier change and the gradients (zero on unsolved rows)."""
    hits = cx.binary('ge', group, family)
    upper = cx.binary('lt', group, family + 1)
    cx.issue('mul', hits, hits, upper)
    cx.release(upper)
    member = cx.temp(1, 1)
    cx.issue('sum_cols', member, hits)
    cx.release(hits)
    enabled = cx.binary('mul_rows', active, member)
    cx.release(member)
    gap, gradients = _geometry(cx, family, nodes, enabled, rest)
    response = cx.binary('fill', gap, 0.)
    for weight, gradient in zip(weights, gradients, strict=True):
        norm = emit_dot3(cx, gradient, gradient)
        cx.issue('mul', norm, norm, weight)
        cx.issue('add', response, response, norm)
        cx.release(norm)
    zero = cx.binary('fill', gap, 0.)
    positive = cx.binary('greater', response, zero)
    cx.release(zero)
    cx.issue('mul', enabled, enabled, positive)
    cx.release(positive)
    cx.issue('add', response, response, alpha)
    safe = cx.select(enabled, response, 1.)
    cx.release(response)
    history = cx.binary('mul', alpha, previous)
    cx.issue('neg', gap, gap)
    cx.issue('sub', gap, gap, history)
    cx.release(history)
    delta = emit_div(cx, gap, safe, seed=pbd_area_step._vector_recip, steps=0)
    cx.release(gap)
    cx.release(safe)
    # Zero the gradients of rows that are not solved: a NaN gradient times a
    # zero change is still NaN and would reach every endpoint, fixed ones too.
    masked = cx.binary('fill', gradients[0], 0.)
    for gradient in gradients:
        for axis in range(3):
            cx.issue('copy_if', masked.cols(axis), gradient.cols(axis), enabled)
        cx.issue('copy', gradient, masked)
        cx.issue('fill', masked, masked, 0.)
    cx.release(masked)
    return enabled, delta, gradients


def _count(cx, group, family, nodes, active, weights, rest, alpha, previous, count):
    """Add the family's solved rows to the (P, 1) ``count`` of every node of the row."""
    enabled, delta, gradients = _solve(cx, group, family, nodes, active, weights, rest, alpha, previous)
    emit_count(cx, count, enabled, nodes)
    for tile in (enabled, delta, *gradients):
        cx.release(tile)


def _project(cx, group, family, nodes, active, weights, rest, alpha, previous, change, total, count):
    """Scale each solved row's change by its nodes' row count (``count`` of the whole group), then scatter it."""
    enabled, delta, gradients = _solve(cx, group, family, nodes, active, weights, rest, alpha, previous)
    share = emit_row_scale(cx, count, nodes)
    cx.issue('mul', delta, delta, share)
    cx.release(share)
    cx.issue('fill', change, change, 0.)
    cx.issue('copy_if', change, delta, enabled)
    cx.release(delta)
    cx.release(enabled)
    for weight, gradient in zip(weights, gradients, strict=True):
        share = cx.binary('mul', change, weight)
        pbd_angle_step._scale(cx, gradient, share)
        cx.release(share)
    for row, endpoints in enumerate(nodes):
        for index, gradient in zip(endpoints, gradients, strict=True):
            dest = total.rows(int(index), 1)
            cx.issue('add', dest, dest, gradient.rows(row, 1))
    for gradient in gradients:
        cx.release(gradient)


def _sweep(cx, topology, rounds, groups, mass):
    fields = cx.fields
    position, multiplier = fields['position'], fields['multiplier']
    count = multiplier.shape[0]
    step = fields['timestep'].cols(0)
    squared = cx.binary('mul', step, step)
    duration = cx.binary('fill', multiplier, 1.)
    cx.issue('mul_rows', duration, duration, squared)
    cx.release(squared)
    alpha = emit_div(cx, fields['compliance'], duration, seed=pbd_area_step._vector_recip, steps=0)
    cx.release(duration)
    present = cx.binary('copy', fields['valid'])
    families = []
    start = 0
    for family, nodes in enumerate(topology, 1):
        size = len(nodes)
        if not size:
            continue
        active = pbd_mixed_step._active(cx, present, nodes, fields['constraint_valid'].rows(start, size))
        weights = [conv.gather_static(cx, mass, indices) for indices in nodes.T]
        families.append((family, nodes, start, active, weights, fields['rest'].rows(start, size)))
        start += size
    cx.release(present)
    zero = cx.binary('fill', mass, 0.)
    dynamic = cx.binary('greater', mass, zero)
    cx.release(zero)
    for sweep in range(rounds):
        for index in range(groups):
            group = cx.binary('copy', fields['schedule'].rows(sweep * groups + index, 1))
            total = cx.binary('fill', position, 0.)
            hits = cx.binary('fill', mass, 0.)
            change = cx.temp(count, 1)
            # Two passes over the group's rows from one snapshot: count the solved rows at each movable node, then
            # scale each row's change by the reciprocal of the largest count among its nodes (geometry recomputed
            # rather than held, so the working set stays one family's).
            for family, nodes, start, active, weights, rest in families:
                size = len(nodes)
                _count(cx, group, family, nodes, active, weights, rest, alpha.rows(start, size),
                       multiplier.rows(start, size), hits)
            cx.issue('mul', hits, hits, dynamic)
            for family, nodes, start, active, weights, rest in families:
                size = len(nodes)
                _project(cx, group, family, nodes, active, weights, rest, alpha.rows(start, size),
                         multiplier.rows(start, size), change.rows(start, size), total, hits)
            cx.issue('add', multiplier, multiplier, change)
            cx.release(hits)
            updated = cx.binary('add', position, total)
            cx.issue('copy_if', position, updated, total)
            for tile in (updated, total, change, group):
                cx.release(tile)
        for family, nodes, start, active, _, rest in families:
            gap, gradients = _geometry(cx, family, nodes, active, rest)
            cx.issue('copy', fields['residual'].rows(sweep * count + start, len(nodes)), gap)
            for tile in (gap, *gradients):
                cx.release(tile)
    for _, _, _, active, weights, _ in families:
        for tile in (active, *weights):
            cx.release(tile)
    cx.release(dynamic)
    cx.release(alpha)


def emit(cx, model, constants):
    topology, rounds, groups = model
    fields = cx.fields
    position, velocity = fields['position'], fields['velocity']
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    dynamic = cx.binary('greater', mass, zero)
    cx.release(zero)
    original = cx.binary('copy', position)
    pbd_area_step._predict(cx, dynamic)
    cx.issue('copy', position, fields['predicted_position'])
    if 'multiplier' in fields:
        cx.issue('fill', fields['multiplier'], fields['multiplier'], 0.)
        if rounds:
            _sweep(cx, topology, rounds, groups, mass)
    cx.release(mass)
    cx.issue('sub', original, position, original)
    cx.issue('fill', velocity, velocity, 1.)
    cx.issue('mul_rows', velocity, velocity, fields['timestep'])
    recovered = emit_div(cx, original, velocity, seed=pbd_area_step._vector_recip, steps=0)
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), recovered.cols(axis), dynamic)
    for tile in (original, recovered, dynamic):
        cx.release(tile)


def build(m, G=1):
    """Specialize (particles, pairs, bends, triangles, rounds, groups_per_round).

    Concatenate rows in distance, angle, area order. Schedule is (E,R,H,3)
    int32: each ordered group lists distinct IDs 1,2,3 in any order, zero
    pads unused entries/groups. Residual is (E,R,C); omit zero-size ports.
    """
    particles, pairs, bends, triangles, rounds, groups = m
    for dimension in (particles, rounds, groups):
        if not isinstance(dimension, (int, np.integer)) or isinstance(dimension, bool) or dimension < 0:
            raise ValueError('expected nonnegative integer dimensions')
    if not particles:
        raise ValueError('expected at least one particle')
    topology = tuple(np.asarray(nodes) for nodes in (pairs, bends, triangles))
    for nodes, width in zip(topology, (2, 3, 3), strict=True):
        if nodes.ndim != 2 or nodes.shape[1] != width or nodes.dtype.kind not in 'iu':
            raise ValueError(f'expected integer endpoints of width {width}')
        if any(not 0 <= index < particles for index in nodes.flat):
            raise ValueError('particle index out of range')
    count = sum(map(len, topology))
    cx = conv.Context(G)
    for name in BINDING.reads[:6]:
        width = 1 if name in ('inv_mass', 'valid') else 3
        cx.fields[name] = cx.temp(1 if name == 'timestep' else particles, width,
                                  nl.int32 if name == 'valid' else nl.float32)
    if count and rounds:
        for name in BINDING.reads[6:9]:
            cx.fields[name] = cx.temp(count, 1, nl.int32 if name == 'constraint_valid' else nl.float32)
        if groups:
            cx.fields['schedule'] = cx.temp(rounds * groups, 3, nl.int32)
    reads = tuple(cx.fields)
    cx.fields['predicted_position'] = cx.temp(particles, 3)
    if count:
        cx.fields['multiplier'] = cx.temp(count, 1)
        if rounds:
            cx.fields['residual'] = cx.temp(rounds * count, 1)
    emit(cx, (topology, rounds, groups), ())
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def mixed_schedule(timestep, position, velocity, acceleration, inv_mass, valid,
                       rest=None, compliance=None, constraint_valid=None, schedule=None):
        args = (timestep, position, velocity, acceleration, inv_mass, valid,
                rest, compliance, constraint_valid, schedule)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm) for slot in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       mixed_schedule, shapes[:inputs], dtypes[:inputs], input_names=reads, output_names=writes)
