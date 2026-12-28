"""Resident tetrahedral material history and synchronous XPBD projections, each cell scaled by its cell count."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.pbd.core.pbd_volume.kernel import _geometry
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding

BINDING = Binding('pbd_volume_relaxation',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'rest_volume', 'material_volume',
                   'relaxation_time', 'recovery_time', 'min_ratio', 'max_ratio', 'compliance', 'valid',
                   'constraint_valid', 'reset'),
                  ('predicted_position', 'position', 'velocity', 'material_volume', 'volume', 'multiplier', 'solvable'))


def _release(cx, *tiles):
    for tile in tiles:
        cx.release(tile)


def _clip(cx, value, low, high):
    below = cx.binary('greater', low, value)
    above = cx.binary('greater', value, high)
    cx.issue('copy_if', value, low, below)
    cx.issue('copy_if', value, high, above)
    _release(cx, below, above)


def _fraction(cx, duration):
    """Evaluate -expm1(-duration) without subtractive cancellation near zero."""
    negative = cx.binary('neg', duration)
    decay = emit_exp(cx, negative)
    cx.issue('offset', decay, decay, -1.)
    cx.issue('neg', decay, decay)
    small = cx.binary('lt', duration, 4.)
    argument = cx.select(small, negative, 0.)
    cx.issue('scale', argument, argument, 1 / 16)
    series = cx.binary('fill', argument, 1 / 5040)
    for coefficient in (1 / 720, 1 / 120, 1 / 24, 1 / 6, 0.5, 1.):
        cx.issue('mul', series, series, argument)
        cx.issue('offset', series, series, coefficient)
    cx.issue('mul', series, series, argument)
    for _ in range(4):
        cx.issue('offset', argument, series, 2.)
        cx.issue('mul', series, series, argument)
    cx.issue('neg', series, series)
    cx.issue('copy_if', decay, series, small)
    _release(cx, negative, small, argument, series)
    return decay


def _prepare(cx, nodes, step):
    fields = cx.fields
    rest, material = fields['rest_volume'], fields['material_volume']
    cx.issue('copy_if', material, rest, fields['reset'])
    magnitude = cx.binary('abs', rest)
    zero = cx.binary('fill', rest, 0.)
    nonzero = cx.binary('greater', magnitude, zero)
    active = cx.select(fields['constraint_valid'], nonzero, 0.)
    _release(cx, magnitude, nonzero)
    for index, cell in enumerate(nodes):
        if len(set(cell)) < 4:
            row = active.rows(index, 1)
            cx.issue('fill', row, row, 0.)
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    weights = []
    for indices in nodes.T:
        valid = conv.gather_static(cx, fields['valid'], indices)
        cx.issue('mul', active, active, valid)
        cx.release(valid)
        weights.append(conv.gather_static(cx, mass, indices))
    zeros = cx.binary('fill', mass, 0.)
    dynamic = cx.binary('greater', mass, zeros)
    _release(cx, mass, zeros)
    lower = cx.binary('mul', rest, fields['min_ratio'])
    upper = cx.binary('mul', rest, fields['max_ratio'])
    negative = cx.binary('lt', rest, 0.)
    low = cx.select(negative, upper, lower)
    high = cx.select(negative, lower, upper)
    _release(cx, lower, upper, negative)
    initial = cx.binary('copy', material)
    _clip(cx, initial, low, high)
    cx.issue('copy_if', material, initial, active)
    cx.release(initial)
    loading_time = cx.select(active, fields['relaxation_time'], 1.)
    recovery_time = cx.select(active, fields['recovery_time'], 1.)
    loading = emit_recip(cx, loading_time)
    rate = emit_recip(cx, recovery_time)
    _release(cx, loading_time, recovery_time)
    cx.issue('add', rate, rate, loading)
    share = emit_div(cx, loading, rate)
    cx.release(loading)
    cx.issue('mul_rows', rate, rate, step)
    fraction = _fraction(cx, rate)
    cx.release(rate)
    duration = cx.binary('fill', rest, 1.)
    cx.issue('mul_rows', duration, duration, step)
    cx.issue('mul', duration, duration, duration)
    compliance = cx.select(active, fields['compliance'], 0.)
    alpha = emit_div(cx, compliance, duration)
    _release(cx, compliance, duration, zero)
    return dynamic, weights, active, alpha, low, high, share, fraction


def _age(cx, active, low, high, share, fraction):
    fields = cx.fields
    rest, material, volume = fields['rest_volume'], fields['material_volume'], fields['volume']
    negative = cx.binary('lt', rest, 0.)
    reverse = cx.binary('neg', volume)
    aligned = cx.select(negative, reverse, volume)
    zero = cx.binary('fill', volume, 0.)
    oriented = cx.binary('greater', aligned, zero)
    cx.issue('mul', oriented, oriented, active)
    _release(cx, negative, reverse, aligned, zero)
    target = cx.binary('sub', volume, rest)
    cx.issue('mul', target, target, share)
    cx.issue('add', target, target, rest)
    cx.issue('sub', target, target, material)
    cx.issue('mul', target, target, fraction)
    cx.issue('add', target, target, material)
    _clip(cx, target, low, high)
    cx.issue('copy_if', material, target, oriented)
    _release(cx, target, oriented)


def _response(cx, gradients, weights, active):
    zero = cx.binary('fill', active, 0.)
    response = cx.binary('copy', zero)
    for gradient, weight in zip(gradients, weights, strict=True):
        term = emit_dot3(cx, gradient, gradient)
        cx.issue('mul', term, term, weight)
        cx.issue('add', response, response, term)
        cx.release(term)
    positive = cx.binary('greater', response, zero)
    cx.issue('mul', positive, positive, active)
    cx.issue('copy', cx.fields['solvable'], positive)
    _release(cx, positive, zero)
    return response


def _project(cx, nodes, gradients, weights, response, alpha):
    fields = cx.fields
    multiplier, solvable = fields['multiplier'], fields['solvable']
    residual = cx.binary('sub', fields['material_volume'], fields['volume'])
    penalty = cx.binary('mul', alpha, multiplier)
    cx.issue('sub', residual, residual, penalty)
    cx.issue('add', response, response, alpha)
    numerator = cx.select(solvable, residual, 0.)
    denominator = cx.select(solvable, response, 1.)
    _release(cx, penalty, residual)
    change = emit_div(cx, numerator, denominator)
    _release(cx, numerator, denominator)
    # A cell's change is scaled by the reciprocal of the largest projected-cell count among its nodes, for the
    # multiplier and the motion alike.
    solved = cx.binary('copy', solvable)
    count = cx.binary('fill', fields['inv_mass'], 0.)
    emit_count(cx, count, solved, nodes)
    cx.release(solved)
    factor = emit_row_scale(cx, count, nodes)
    cx.release(count)
    cx.issue('mul', change, change, factor)
    cx.release(factor)
    cx.issue('add', multiplier, multiplier, change)
    for gradient, weight in zip(gradients, weights, strict=True):
        scale = cx.binary('mul', weight, change)
        for axis in range(3):
            cx.issue('mul', gradient.cols(axis), gradient.cols(axis), scale)
        cx.release(scale)
    cx.release(change)
    position = fields['position']
    total = cx.binary('fill', position, 0.)
    for index, cell in enumerate(nodes):
        for node, move in zip(cell, gradients, strict=True):
            target = total.rows(int(node), 1)
            cx.issue('add', target, target, move.rows(index, 1))
    updated = cx.binary('add', position, total)
    cx.issue('copy_if', position, updated, total)
    _release(cx, total, updated)


def emit(cx, model, constants):
    """Inline a static (endpoints, iterations, substeps) schedule into resident fields."""
    nodes, iterations, substeps = model
    fields = cx.fields
    position, velocity = fields['position'], fields['velocity']
    previous = fields.get('xpos')
    fields['xpos'] = position
    step = cx.binary('scale', fields['timestep'], 1 / substeps)
    dynamic, weights, active, alpha, low, high, share, fraction = _prepare(cx, nodes, step)
    duration = cx.temp(1, 3)
    for axis in range(3):
        cx.issue('copy', duration.cols(axis), step)
    cx.release(step)
    interval = cx.binary('fill', position, 1.)
    cx.issue('mul_rows', interval, interval, duration)
    impulse = cx.binary('mul', fields['acceleration'], interval)
    cx.release(duration)
    predicted = fields['predicted_position']
    for _ in range(substeps):
        original = cx.binary('copy', position)
        proposal = cx.binary('add', velocity, impulse)
        cx.issue('mul', proposal, proposal, interval)
        cx.issue('add', proposal, proposal, position)
        cx.issue('fill', predicted, predicted, 0.)
        for axis in range(3):
            cx.issue('copy_if', predicted.cols(axis), position.cols(axis), fields['valid'])
            cx.issue('copy_if', predicted.cols(axis), proposal.cols(axis), dynamic)
        cx.release(proposal)
        cx.issue('copy', position, predicted)
        cx.issue('fill', fields['multiplier'], fields['multiplier'], 0.)
        for iteration in range(iterations + 1):
            gradients = _geometry(cx, nodes)
            if iteration == 0:
                _age(cx, active, low, high, share, fraction)
            response = _response(cx, gradients, weights, active)
            if iteration < iterations:
                _project(cx, nodes, gradients, weights, response, alpha)
            _release(cx, response, *gradients)
        displacement = cx.binary('sub', position, original)
        cx.release(original)
        recovered = emit_div(cx, displacement, interval)
        cx.issue('fill', velocity, velocity, 0.)
        for axis in range(3):
            cx.issue('copy_if', velocity.cols(axis), recovered.cols(axis), dynamic)
        _release(cx, displacement, recovered)
    _release(cx, dynamic, *weights, active, alpha, low, high, share, fraction, interval, impulse)
    if previous is None:
        del fields['xpos']
    else:
        fields['xpos'] = previous


def build(endpoints, nparticle, iterations, substeps, G=1):
    """Specialize only connectivity, particle count, loop counts and batch width."""
    nodes = np.asarray(endpoints)
    if (nodes.ndim != 2 or nodes.shape[1] != 4 or nodes.dtype.kind not in 'iu'
            or np.any(nodes < 0) or np.any(nodes >= nparticle)):
        raise ValueError('expected in-range tetrahedron indices (C,4)')
    for count, minimum in ((iterations, 0), (substeps, 1)):
        if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < minimum:
            raise ValueError('expected nonnegative iterations and positive substeps')
    cx = conv.Context(G)
    vectors = ('position', 'velocity', 'acceleration', 'predicted_position')
    masks = ('valid', 'constraint_valid', 'reset', 'solvable')
    for name in dict.fromkeys((*BINDING.reads, *BINDING.writes)):
        rows = nparticle if name in (*vectors, 'valid', 'inv_mass') else len(nodes)
        cx.fields[name] = cx.temp(1 if name == 'timestep' else rows, 3 if name in vectors else 1,
                                  nl.int32 if name in masks else nl.float32)
    emit(cx, (nodes, iterations, substeps), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')

    @nki.jit
    def relaxation_kernel(timestep, position, velocity, acceleration, inv_mass, rest_volume, material_volume,
                          relaxation_time, recovery_time, min_ratio, max_ratio, compliance, valid,
                          constraint_valid, reset):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (timestep, position, velocity, acceleration, inv_mass, rest_volume, material_volume,
                  relaxation_time, recovery_time, min_ratio, max_ratio, compliance, valid, constraint_valid, reset)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2], result[3], result[4], result[5], result[6]

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       relaxation_kernel, shapes[:len(BINDING.reads)], (np.float32,) * 12 + (np.int32,) * 3)
