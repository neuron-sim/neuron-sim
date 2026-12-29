"""One resident prediction, history transfer, ordered XPBD solve and commit."""

from contextlib import contextmanager
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_div_rounded
from neuron_sim.types import Binding

BINDING = Binding('pbd_frame_history',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid', 'constraint_valid',
                   'constraint_id', 'endpoints', 'rest_length', 'compliance', 'old_timestep', 'old_constraint_id',
                   'old_endpoints', 'old_rest_length', 'old_compliance', 'old_valid', 'old_multiplier'),
                  ('predicted_position', 'projected_position', 'recovered_velocity', 'claimed_slot',
                   'initial_multiplier', 'history_valid', 'multiplier', 'history_timestep', 'history_constraint_id',
                   'history_endpoints', 'history_rest_length', 'history_compliance'))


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


@contextmanager
def _scratch(cx):
    live = set(range(len(cx.shapes))) - cx.free
    yield
    for slot in sorted(set(range(len(cx.shapes))) - cx.free - live):
        rows, width = cx.shapes[slot][2:]
        cx.release(conv.Tile(slot, 0, rows, 0, width))


def _identity(cx, current, previous, eligible):
    mismatch = cx.temp(*current.shape, nl.int32)
    cx.ops.append(('xor', mismatch.ref(), current.ref(), previous.ref()))
    cx.instructions['Vector'] += 1
    zero = cx.binary('fill', eligible, 0.)
    for col in range(current.shape[1]):
        cx.issue('copy_if', eligible, zero, mismatch.cols(col))


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op == 'xor':
            nisa.tensor_tensor(dst=conv._view(slots, dest), data1=conv._view(slots, left),
                               data2=conv._view(slots, right), op=nl.bitwise_xor, engine=nisa.vector_engine)
        else:
            conv.execute_ops(slots, ((op, dest, left, right),))


def _claim(cx, edge, old_count, usable, scale, soft):
    fields = cx.fields
    claimed = fields['claimed_slot'].rows(edge, 1)
    seed = fields['initial_multiplier'].rows(edge, 1)
    before = cx.binary('fill', seed, 0.)
    after = fields['compliance'].rows(edge, 1)
    for old in range(old_count):
        with _scratch(cx):
            match = cx.select(fields['old_valid'].rows(old, 1), usable, 0.)
            _identity(cx, fields['constraint_id'].rows(edge, 1), fields['old_constraint_id'].rows(old, 1), match)
            pair = fields['endpoints'].rows(edge, 1)
            previous = fields['old_endpoints'].rows(old, 1)
            reverse = cx.binary('copy', match)
            _identity(cx, pair, previous, match)
            for axis in range(2):
                _identity(cx, pair.cols(axis), previous.cols(1 - axis), reverse)
            cx.issue('copy_if', match, reverse, reverse)
            old_soft = fields['old_compliance'].rows(old, 1)
            for left, right in ((fields['rest_length'].rows(edge, 1), fields['old_rest_length'].rows(old, 1)),
                                (soft, cx.binary('greater', old_soft, cx.binary('fill', seed, 0.)))):
                difference = cx.binary('abs', cx.binary('sub', left, right))
                cx.issue('mul', match, match, cx.binary('le', difference, 0.))
            index = cx.temp(1, 1, nl.int32)
            cx.issue('fill', index, index, old)
            cx.issue('copy_if', claimed, index, match)
            cx.issue('copy_if', before, old_soft, match)
            cx.issue('copy_if', seed, fields['old_multiplier'].rows(old, 1), match)
    ratio = _divide(cx, before, cx.select(soft, after, 1.))
    cx.issue('mul', seed, seed, scale)
    cx.issue('copy_if', seed, cx.binary('mul', seed, ratio), soft)
    return seed


def _divide(cx, numerator, denominator):
    """The float32 quotient, as the reference divides.

    The default reciprocal (Scalar-engine table and one Newton step) is 1 to 2 ulp off on Trainium2, the NKI
    simulator's is correctly rounded. A frame can be ill-conditioned: a half seed that shrinks a free rigid row to
    about 1e-3 of its length before the sweeps take its direction turns each rounding there into a rotation of the
    pair. With the table quotient the chip landed 2.2 single-value bounds from the float32 reference where the
    simulator landed 0.6. ``emit_div_rounded`` gives float32 division's quotient on every device, so the chip
    rounds as the reference does (the residual correction it replaced, with a rounded residual, was still an ulp off
    near rounding midpoints).
    """
    return emit_div_rounded(cx, numerator, denominator)


def _project(cx, edge, pair, dynamic, scale, dt2, old_count, sweep):
    fields = cx.fields
    left, right = pair
    points = fields['projected_position']
    mass = fields['inv_mass']
    enabled = fields['constraint_valid'].rows(edge, 1)
    active = cx.select(enabled, cx.binary('fill', enabled, 1.), 0.)
    for node in pair:
        active = cx.select(fields['valid'].rows(node, 1), active, 0.)
    delta = cx.binary('sub', points.rows(left, 1), points.rows(right, 1))
    length = _normalize(cx, delta, exact=True)
    weight = cx.binary('add', mass.rows(left, 1), mass.rows(right, 1))
    zero = cx.binary('fill', length, 0.)
    for value in (length, weight):
        cx.issue('mul', active, active, cx.binary('greater', value, zero))
    total = fields['multiplier'].rows(edge, 1)
    compliance = cx.select(active, fields['compliance'].rows(edge, 1), 0.)
    if sweep == 'claim':
        _claim(cx, edge, old_count, active, scale, cx.binary('greater', compliance, zero))
        return
    if sweep == 0:
        cx.issue('mul', active, active, cx.binary('ge', fields['claimed_slot'].rows(edge, 1), 0.))
        change = cx.select(active, fields['initial_multiplier'].rows(edge, 1), 0.)
    else:
        cx.issue('copy', fields['history_valid'].rows(edge, 1), active)
        alpha = _divide(cx, compliance, dt2)
        error = cx.binary('sub', cx.select(active, fields['rest_length'].rows(edge, 1), 0.), length)
        residual = cx.binary('sub', error, cx.binary('mul', alpha, total))
        divisor = cx.select(active, cx.binary('add', weight, alpha), 1.)
        change = _divide(cx, cx.select(active, residual, 0.), divisor)
    cx.issue('add', total, total, change)
    for axis in range(3):
        cx.issue('mul', delta.cols(axis), delta.cols(axis), change)
    for node, operation in ((left, 'add'), (right, 'sub')):
        moving = cx.select(dynamic.rows(node, 1), active, 0.)
        for axis in range(3):
            coord = points.rows(node, 1).cols(axis)
            offset = cx.binary('mul', mass.rows(node, 1), delta.cols(axis))
            cx.issue('copy_if', coord, cx.binary(operation, coord, offset), moving)


def emit(cx, model, constants):
    pairs, old_count, iterations = model
    fields = cx.fields
    step, mass = fields['timestep'], fields['inv_mass']
    dynamic = cx.select(fields['valid'], cx.binary('greater', mass, cx.binary('fill', mass, 0.)), 0.)
    predicted = fields['predicted_position']
    for axis in range(3):
        with _scratch(cx):
            original = cx.select(fields['valid'], fields['position'].cols(axis), 0.)
            acceleration = cx.select(dynamic, fields['acceleration'].cols(axis), 0.)
            speed = cx.binary('add', cx.select(dynamic, fields['velocity'].cols(axis), 0.),
                              cx.binary('mul_rows', acceleration, step))
            free = cx.binary('add', original, cx.binary('mul_rows', speed, step))
            cx.issue('copy', predicted.cols(axis), cx.select(dynamic, free, original))
    points = fields['projected_position']
    cx.issue('copy', points, predicted)
    for name in ('claimed_slot', 'initial_multiplier', 'history_valid', 'multiplier'):
        cx.issue('fill', fields[name], fields[name], -1 if name == 'claimed_slot' else 0)
    dt2 = cx.binary('mul', step, step)
    scale = None
    if old_count and iterations:
        ratio = _divide(cx, step, fields['old_timestep'])
        scale = cx.binary('mul', ratio, ratio)
        cx.issue('scale', scale, scale, 0.5)          # half the force-preserving seed, as the reference
        # Claims at the prediction, then each seed times one over the largest number of claimed rows at its
        # movable nodes (the seed moves them all at once), as the reference.
        for edge, pair in enumerate(pairs):
            with _scratch(cx):
                _project(cx, edge, pair, dynamic, scale, dt2, old_count, 'claim')
        if pairs:
            with _scratch(cx):
                claimed = cx.binary('ge', fields['claimed_slot'], 0.)
                count = cx.binary('fill', mass, 0.)
                emit_count(cx, count, claimed, pairs)
                cx.issue('mul', count, count, dynamic)
                share = emit_row_scale(cx, count, np.array(pairs))
                seed = fields['initial_multiplier']
                cx.issue('mul', seed, seed, share)
    for sweep in range(0 if scale is not None else 1, iterations + 1):
        for edge, pair in enumerate(pairs):
            with _scratch(cx):
                _project(cx, edge, pair, dynamic, scale, dt2, old_count, sweep)
    total = fields['multiplier']
    cx.issue('copy', total, cx.select(fields['history_valid'], total, 0.))
    steps = cx.binary('mul_rows', cx.binary('fill', mass, 1.), step)
    for axis in range(3):
        with _scratch(cx):
            start = cx.select(dynamic, fields['position'].cols(axis), 0.)
            displacement = cx.binary('sub', cx.select(dynamic, points.cols(axis), 0.), start)
            cx.issue('copy', fields['recovered_velocity'].cols(axis), _divide(cx, displacement, steps))


def build(endpoints, nparticle, iterations, old_count=0, G=1):
    pairs = tuple(tuple(map(int, pair)) for pair in endpoints)
    cx = conv.Context(G)
    types = []
    for name in (*BINDING.reads, *BINDING.writes[:7]):
        base = name.removeprefix('old_')
        vector = base in ('position', 'velocity', 'acceleration', 'predicted_position', 'projected_position',
                          'recovered_velocity')
        rows = max(1, old_count if name.startswith('old_') else len(pairs))
        if vector or name in ('inv_mass', 'valid'):
            rows = nparticle
        if base == 'timestep':
            rows = 1
        width = 3 if vector or base == 'constraint_id' else 2 if base == 'endpoints' else 1
        integer = base in ('valid', 'constraint_valid', 'history_valid', 'constraint_id', 'endpoints', 'claimed_slot')
        types.append(np.int32 if integer else np.float32)
        cx.fields[name] = cx.temp(rows, width, nl.int32 if integer else nl.float32)
    emit(cx, (pairs, old_count, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name.removeprefix('history_') if name in BINDING.writes[7:] else name].slot
                    for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def frame_kernel(timestep, position, velocity, acceleration, inv_mass, valid, constraint_valid,
                     constraint_id, endpoints, rest_length, compliance, old_timestep, old_constraint_id,
                     old_endpoints, old_rest_length, old_compliance, old_valid, old_multiplier):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, valid, constraint_valid,
                                       constraint_id, endpoints, rest_length, compliance, old_timestep,
                                       old_constraint_id, old_endpoints, old_rest_length, old_compliance,
                                       old_valid, old_multiplier)):
            nisa.dma_copy(dst=slots[index], src=field)
        _execute(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       frame_kernel, shapes[:inputs], tuple(types[:inputs]))


def _step(value):
    step = np.asarray(value, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected finite positive scalar timestep')
    return step[()]


def _validate(ids, mask, rest, compliance):
    if ids.dtype.kind not in 'iu' or ids.shape != mask.shape or mask.dtype != np.bool_:
        raise ValueError('expected integer IDs and matching boolean mask')
    for field in (rest, compliance):
        if field.shape != mask.shape or field.dtype != np.float32:
            raise ValueError('expected (E,C) float32 parameters')
        if not (np.isfinite(field[mask]) & (field[mask] >= 0)).all():
            raise ValueError('invalid active parameters')
    for row, active in zip(ids, mask, strict=True):
        if len(np.unique(row[active])) != active.sum():
            raise ValueError('duplicate active constraint ID')


def _words(ids):
    bits = ids.astype(np.uint64)
    return np.stack((bits.astype(np.int32), (bits >> 32).astype(np.int32), (ids < 0).astype(np.int32)), axis=-1)


def _unpack(words, dtype):
    low, high = words[..., :2].view(np.uint32).astype(np.uint64).transpose(2, 0, 1)
    return (low | (high << 32)).astype(dtype)


def _ports(data, prefix, step, ids, pairs, rest, compliance):
    count = data.nenv
    if not len(pairs):
        ids = np.zeros((count, 1), np.int32)
        pairs = np.zeros((1, 2), np.int32)
        rest = compliance = np.zeros((count, 1), np.float32)
    fields = dict(timestep=np.full(count, step, np.float32), constraint_id=_words(ids),
                  endpoints=np.broadcast_to(pairs, (count, *pairs.shape)), rest_length=rest, compliance=compliance)
    for name, value in fields.items():
        setattr(data, prefix + name, value)


def pbd_frame_history(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance,
                      endpoints, valid, constraint_valid, iterations, constraint_id, *, history=None,
                      warm_start=False) -> FrameStep:
    """Simulate one physical step; only the supplied snapshot can be claimed."""
    if not isinstance(warm_start, (bool, np.bool_)):
        raise TypeError('warm_start must be boolean')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    step = _step(timestep)
    if (position.ndim != 3 or position.shape[2] != 3 or velocity.shape != position.shape
            or acceleration.shape != position.shape or valid.shape != position.shape[:2]
            or inv_mass.shape != valid.shape or valid.dtype != np.bool_):
        raise ValueError('expected matching particle arrays')
    if any(field.dtype != np.float32 for field in (position, velocity, acceleration, inv_mass)):
        raise TypeError('expected float32 particle data')
    if not (inv_mass[valid] >= 0).all():
        raise ValueError('invalid inverse mass')
    count, particles = valid.shape
    if (endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu'
            or (endpoints < 0).any() or (endpoints >= particles).any()):
        raise ValueError('invalid endpoints')
    edges = len(endpoints)
    shape = (count, edges)
    if constraint_valid.shape != shape or constraint_valid.dtype != np.bool_ or constraint_id.shape not in (
            (edges,), shape):
        raise ValueError('invalid constraint layout')
    ids = np.broadcast_to(constraint_id, shape)
    _validate(ids, constraint_valid & valid[:, endpoints].all(axis=-1), rest_length, compliance)
    data = SimpleNamespace(nenv=count, position=position, velocity=velocity, acceleration=acceleration,
                           inv_mass=inv_mass, valid=valid, constraint_valid=constraint_valid if edges else
                           np.zeros((count, 1), bool))
    _ports(data, '', step, ids, endpoints, rest_length, compliance)
    old_count = 0
    if iterations and warm_start and history is not None:
        old_count = len(history.endpoints)
        old_shape = (count, old_count)
        if (history.endpoints.shape != (old_count, 2) or history.endpoints.dtype.kind not in 'iu'
                or history.valid.shape != old_shape or history.multiplier.shape != old_shape
                or history.multiplier.dtype != np.float32):
            raise ValueError('invalid history layout')
        _validate(history.constraint_id, history.valid, history.rest_length, history.compliance)
        if not np.isfinite(history.multiplier[history.valid]).all():
            raise ValueError('invalid history multiplier')
        _ports(data, 'old_', _step(history.timestep), history.constraint_id, history.endpoints,
               history.rest_length, history.compliance)
    if old_count:
        data.old_valid, data.old_multiplier = history.valid, history.multiplier
    else:
        _ports(data, 'old_', step, ids, endpoints[:0], rest_length, compliance)
        data.old_valid = np.zeros((count, 1), bool)
        data.old_multiplier = np.zeros((count, 1), np.float32)
    if not count or not particles:
        empty = FrameHistory(step, ids.copy(), endpoints.copy(), rest_length.copy(), compliance.copy(),
                             constraint_valid.copy(), compliance.copy())
        return FrameStep(position.copy(), position.copy(), velocity.copy(), np.empty(shape, np.int64),
                         compliance.copy(), empty)
    kernel = build(endpoints, particles, iterations, old_count)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    arrays = [np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:count] for parts in zip(*batches, strict=True)]
    predicted, projected, recovered = arrays[:3]
    claimed, initial, solved, multiplier = [field[:, :edges, 0] for field in arrays[3:7]]
    keys, pairs, rest, softness = [field[:, :edges] for field in arrays[8:]]
    snapshot = FrameHistory(arrays[7][0, 0, 0], _unpack(keys, ids.dtype), pairs[0].astype(endpoints.dtype),
                            rest[..., 0], softness[..., 0], solved.astype(bool), multiplier)
    return FrameStep(predicted, projected, recovered, claimed.astype(np.int64), initial, snapshot)
