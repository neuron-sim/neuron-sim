"""Variable-step XPBD with resident, identity-bound warm starts."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding


class FrameHistory(NamedTuple):
    timestep: np.float32
    constraint_id: np.ndarray
    endpoints: np.ndarray
    rest_length: np.ndarray
    compliance: np.ndarray
    valid: np.ndarray
    multiplier: np.ndarray


class FrameStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    claimed_slot: np.ndarray
    initial_multiplier: np.ndarray
    history: FrameHistory


BINDING = Binding('pbd_variable_history', (
    'timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid', 'constraint_valid',
    'constraint_id', 'rest_length', 'compliance', 'reset', 'old_timestep', 'old_constraint_id',
    'old_rest_length', 'old_compliance', 'old_valid', 'old_multiplier'), (
    'predicted_position', 'projected_position', 'recovered_velocity', 'claimed_slot', 'initial_multiplier',
    'history_valid', 'multiplier', 'invalid_timestep', 'next_timestep', 'next_constraint_id',
    'next_rest_length', 'next_compliance'))


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op in ('xor_id', 'equal'):
            nisa.tensor_tensor(dst=conv._view(slots, dest), data1=conv._view(slots, left),
                               data2=conv._view(slots, right), op=nl.bitwise_xor if op == 'xor_id' else nl.equal,
                               engine=nisa.vector_engine)
        else:
            conv.execute_ops(slots, (instruction,))


def _compare(cx, op, left, right):
    result = cx.temp(1, 1, nl.int32 if op == 'xor_id' else nl.float32)
    cx.ops.append((op, result.ref(), left.ref(), right.ref()))
    cx.instructions['Vector'] += 1
    return result


def _claim(cx, edge, candidates, usable, scale, keep):
    fields = cx.fields
    slot = fields['claimed_slot'].rows(edge, 1)
    seed = fields['initial_multiplier'].rows(edge, 1)
    for old in candidates:
        bits = _compare(cx, 'xor_id', fields['constraint_id'].rows(edge, 1), fields['old_constraint_id'].rows(old, 1))
        match = cx.binary('ge', bits, 0)
        nonpositive = cx.binary('le', bits, 0)
        cx.release(bits)
        cx.issue('mul', match, match, nonpositive)
        cx.release(nonpositive)
        for name in ('rest_length', 'compliance'):
            same = _compare(cx, 'equal', fields[name].rows(edge, 1), fields['old_' + name].rows(old, 1))
            cx.issue('mul', match, match, same)
            cx.release(same)
        for mask in (keep, usable, fields['old_valid'].rows(old, 1)):
            cx.issue('mul', match, match, mask)
        index = cx.temp(1, 1, nl.int32)
        cx.issue('fill', index, index, old)
        cx.issue('copy_if', slot, index, match)
        cx.issue('copy_if', seed, fields['old_multiplier'].rows(old, 1), match)
        cx.release(index)
        cx.release(match)
    cx.issue('mul', seed, seed, scale)
    return seed


def _project(cx, edge, pair, dynamic, alpha, warm):
    fields = cx.fields
    points = [fields['projected_position'].rows(node, 1) for node in pair]
    masses = [fields['inv_mass'].rows(node, 1) for node in pair]
    delta = cx.binary('sub', *points)
    length = _normalize(cx, delta)
    weight = cx.binary('add', *masses)
    zero = cx.binary('fill', weight, 0.)
    usable = cx.binary('greater', weight, zero)
    separated = cx.binary('greater', length, zero)
    cx.release(zero)
    cx.issue('mul', usable, usable, separated)
    cx.release(separated)
    for mask in (fields['constraint_valid'].rows(edge, 1), *(fields['valid'].rows(node, 1) for node in pair)):
        cx.issue('mul', usable, usable, mask)
    multiplier = fields['multiplier'].rows(edge, 1)
    if warm is not None and warm[0] == 'claim':
        _, candidates, scale, keep = warm
        _claim(cx, edge, candidates, usable, scale, keep)
        for tile in (weight, length, delta, usable):
            cx.release(tile)
        return
    if warm is not None:
        claimed = cx.binary('ge', fields['claimed_slot'].rows(edge, 1), 0.)
        cx.issue('mul', usable, usable, claimed)
        cx.release(claimed)
        change = cx.select(usable, fields['initial_multiplier'].rows(edge, 1), 0.)
    else:
        cx.issue('copy', fields['history_valid'].rows(edge, 1), usable)
        soft = alpha.rows(edge, 1)
        cx.issue('add', weight, weight, soft)
        safe = cx.select(usable, weight, 1.)
        inverse = emit_recip(cx, safe)
        cx.release(safe)
        residual = cx.binary('mul', soft, multiplier)
        cx.issue('sub', length, fields['rest_length'].rows(edge, 1), length)
        cx.issue('sub', length, length, residual)
        cx.release(residual)
        cx.issue('mul', inverse, inverse, length)
        change = cx.select(usable, inverse, 0.)
        cx.release(inverse)
    cx.release(weight)
    cx.release(length)
    cx.issue('add', multiplier, multiplier, change)
    for axis in range(3):
        component = delta.cols(axis)
        cx.issue('mul', component, component, change)
    for node, point, mass, op in zip(pair, points, masses, ('add', 'sub'), strict=True):
        moving = cx.binary('mul', dynamic.rows(node, 1), usable)
        for axis in range(3):
            update = cx.binary('mul', delta.cols(axis), mass)
            cx.issue(op, update, point.cols(axis), update)
            cx.issue('copy_if', point.cols(axis), update, moving)
            cx.release(update)
        cx.release(moving)
    cx.release(change)
    cx.release(delta)
    cx.release(usable)


def _positive_finite(cx, step):
    zero = cx.binary('fill', step, 0.)
    positive = cx.binary('greater', step, zero)
    cx.release(zero)
    finite = cx.binary('lt', step, float('inf'))
    cx.issue('mul', positive, positive, finite)
    cx.release(finite)
    return positive


def emit(cx, model, constants):
    pairs, previous, iterations = model
    fields = cx.fields
    good = _positive_finite(cx, fields['timestep'])
    step = cx.select(good, fields['timestep'], 1.)
    inverse = emit_recip(cx, step)
    mass = fields['inv_mass']
    zero = cx.binary('fill', mass, 0.)
    dynamic = cx.binary('greater', mass, zero)
    cx.release(zero)
    cx.issue('mul', dynamic, dynamic, fields['valid'])
    predicted = fields['predicted_position']
    projected = fields['projected_position']
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        start = fields['position'].cols(axis)
        work = cx.binary('mul_rows', fields['acceleration'].cols(axis), step)
        cx.issue('add', work, work, fields['velocity'].cols(axis))
        cx.issue('mul_rows', work, work, step)
        cx.issue('add', work, work, start)
        cx.issue('copy_if', predicted.cols(axis), start, fields['valid'])
        cx.issue('copy_if', predicted.cols(axis), work, dynamic)
        cx.release(work)
    cx.issue('copy', projected, predicted)
    for name in ('claimed_slot', 'initial_multiplier', 'history_valid', 'multiplier'):
        cx.issue('fill', fields[name], fields[name], -1 if name == 'claimed_slot' else 0)
    if iterations:
        old_good = _positive_finite(cx, fields['old_timestep'])
        cx.issue('mul', good, good, old_good)
        old_step = cx.select(old_good, fields['old_timestep'], 1.)
        cx.release(old_good)
        scale = emit_recip(cx, old_step)
        cx.release(old_step)
        cx.issue('mul', scale, scale, step)
        cx.issue('mul', scale, scale, scale)
        cx.issue('scale', scale, scale, 0.5)          # half the force-preserving seed, as the reference
        keep = cx.binary('lt', fields['reset'], 1)
        cx.issue('mul', keep, keep, good)
        # Claims at the prediction, then each seed times one over the largest number of claimed rows at its
        # movable nodes (the seed moves them all at once), then the seeds row after row, as the reference.
        claiming = []
        for edge, pair in enumerate(pairs):
            candidates = [old for old, other in enumerate(previous) if pair == other or pair == other[::-1]]
            if candidates:
                claiming.append((edge, pair))
                _project(cx, edge, pair, dynamic, None, ('claim', candidates, scale, keep))
        cx.release(keep)
        cx.release(scale)
        if claiming:
            claimed = cx.binary('ge', fields['claimed_slot'], 0.)
            count = cx.binary('fill', mass, 0.)
            emit_count(cx, count, claimed, pairs)
            cx.release(claimed)
            cx.issue('mul', count, count, dynamic)
            share = emit_row_scale(cx, count, np.array(pairs))
            cx.release(count)
            seed = fields['initial_multiplier']
            cx.issue('mul', seed, seed, share)
            cx.release(share)
        for edge, pair in claiming:
            _project(cx, edge, pair, dynamic, None, ('seed',))
        squared = cx.binary('mul', step, step)
        factor = emit_recip(cx, squared)
        cx.release(squared)
        alpha = cx.binary('mul_rows', fields['compliance'], factor)
        cx.release(factor)
        for _ in range(iterations):
            for edge, pair in enumerate(pairs):
                _project(cx, edge, pair, dynamic, alpha, None)
        cx.release(alpha)
        final = cx.select(fields['history_valid'], fields['multiplier'], 0.)
        cx.issue('copy', fields['multiplier'], final)
        cx.release(final)
    cx.issue('lt', fields['invalid_timestep'], good, 1.)
    cx.release(good)
    cx.release(step)
    velocity = fields['recovered_velocity']
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        change = cx.binary('sub', projected.cols(axis), fields['position'].cols(axis))
        cx.issue('mul_rows', change, change, inverse)
        cx.issue('copy_if', velocity.cols(axis), change, dynamic)
        cx.release(change)
    cx.release(inverse)
    cx.release(dynamic)


def build(endpoints, nparticle, iterations, G=1, *, old_endpoints=None):
    """Specialize only topology and sweep count; all material and ID values are ports."""
    if not isinstance(iterations, (int, np.integer)) or iterations < 0 or isinstance(iterations, bool):
        raise ValueError('expected nonnegative iterations')
    pairs = np.asarray(endpoints)
    previous = pairs if old_endpoints is None else np.asarray(old_endpoints)
    for table in (pairs, previous):
        if (table.ndim != 2 or table.shape[1] != 2 or table.dtype.kind not in 'iu'
                or any(not 0 <= int(node) < nparticle for node in table.flat)):
            raise ValueError('expected in-range integer endpoint pairs')
    cx = conv.Context(G)
    integers = {'constraint_id', 'valid', 'constraint_valid', 'reset', 'old_constraint_id', 'old_valid',
                'claimed_slot', 'history_valid', 'invalid_timestep'}
    vectors = {'position', 'velocity', 'acceleration', 'predicted_position', 'projected_position', 'recovered_velocity'}
    for name in (*BINDING.reads, *BINDING.writes):
        if name.startswith('next_'):
            cx.fields[name] = cx.fields[name[5:]]
            continue
        if name in ('timestep', 'old_timestep', 'reset', 'invalid_timestep'):
            rows = 1
        elif name in vectors or name in ('inv_mass', 'valid'):
            rows = nparticle
        else:
            rows = max(1, len(previous if name.startswith('old_') else pairs))
        cx.fields[name] = cx.temp(rows, 3 if name in vectors else 1, nl.int32 if name in integers else nl.float32)
    emit(cx, (pairs.tolist(), previous.tolist(), iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def advance(timestep, position, velocity, acceleration, inv_mass, valid, constraint_valid, constraint_id,
                rest_length, compliance, reset, old_timestep, old_constraint_id, old_rest_length, old_compliance,
                old_valid, old_multiplier):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, valid, constraint_valid,
                                       constraint_id, rest_length, compliance, reset, old_timestep, old_constraint_id,
                                       old_rest_length, old_compliance, old_valid, old_multiplier)):
            nisa.dma_copy(dst=slots[index], src=field)
        _execute(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return tuple(result)

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       advance, shapes[:inputs], types)


def _edge_field(value, shape, dtype):
    if value.shape != shape or value.dtype != dtype:
        raise ValueError(f'expected {shape} {dtype} edge field')
    return value if shape[1] else np.zeros((shape[0], 1), dtype)


def _ids(value, shape):
    if (value.dtype.kind not in 'iu' or value.shape not in (shape, shape[1:])
            or any(not -(2**31) <= int(key) < 2**31 for key in value.flat)):
        raise ValueError('expected shared or batched int32-range constraint IDs')
    return _edge_field(np.broadcast_to(value, shape), shape, value.dtype)


def pbd_variable_history(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance,
                         endpoints, valid, constraint_valid, iterations, constraint_id, *, history=None,
                         reset=None, launch=None):
    """Pack one frame. A supplied launch(kernel, *batch) must return physical kernel outputs."""
    nenv, particles, width = position.shape
    if (not nenv or not particles or width != 3 or velocity.shape != position.shape
            or acceleration.shape != position.shape):
        raise ValueError('expected nonempty matching (E,N,3) particle vectors')
    if any(value.dtype != np.float32 for value in (position, velocity, acceleration, inv_mass)):
        raise TypeError('expected float32 particle fields')
    if inv_mass.shape != (nenv, particles) or valid.shape != inv_mass.shape or valid.dtype != np.bool_:
        raise ValueError('expected (E,N) masses and boolean validity')
    if reset is None:
        reset = np.zeros(nenv, bool)
    if reset.shape != (nenv,) or reset.dtype != np.bool_:
        raise ValueError('expected (E,) boolean reset')
    shape = (nenv, len(endpoints))
    if history is None or not iterations:
        history = FrameHistory(np.float32(1), np.zeros(shape, np.int32), endpoints, np.zeros(shape, np.float32),
                               np.zeros(shape, np.float32), np.zeros(shape, bool), np.zeros(shape, np.float32))
    old_shape = (nenv, len(history.endpoints))
    if np.ndim(timestep) or np.ndim(history.timestep):
        raise ValueError('expected scalar timestep')
    data = SimpleNamespace(
        nenv=nenv, timestep=np.full(nenv, timestep, np.float32), position=position, velocity=velocity,
        acceleration=acceleration, inv_mass=inv_mass, valid=valid, reset=reset,
        constraint_valid=_edge_field(constraint_valid, shape, bool), constraint_id=_ids(constraint_id, shape),
        rest_length=_edge_field(rest_length, shape, np.float32), compliance=_edge_field(compliance, shape, np.float32),
        old_timestep=np.full(nenv, history.timestep, np.float32),
        old_constraint_id=_ids(history.constraint_id, old_shape),
        old_rest_length=_edge_field(history.rest_length, old_shape, np.float32),
        old_compliance=_edge_field(history.compliance, old_shape, np.float32),
        old_valid=_edge_field(history.valid, old_shape, bool),
        old_multiplier=_edge_field(history.multiplier, old_shape, np.float32))
    kernel = build(endpoints, particles, iterations, old_endpoints=history.endpoints)
    batches = [kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
               for args in kernel.batches(data)]
    outputs = {name: np.concatenate(parts)[:nenv, 0] for name, parts in
               zip(kernel.writes, zip(*batches, strict=True), strict=True)}
    if outputs['invalid_timestep'].any():
        raise ValueError('invalid current or history timestep')

    def edges(name):
        return outputs[name][:, :shape[1], 0]

    snapshot = FrameHistory(outputs['next_timestep'][0, 0, 0], edges('next_constraint_id'), endpoints.copy(),
                            edges('next_rest_length'), edges('next_compliance'), edges('history_valid').astype(bool),
                            edges('multiplier'))
    return FrameStep(outputs['predicted_position'], outputs['projected_position'], outputs['recovered_velocity'],
                     edges('claimed_slot'), edges('initial_multiplier'), snapshot)
