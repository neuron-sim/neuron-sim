"""One resident XPBD frame with dynamic material and force-history policies."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as pbd_velocity_recovery
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

KEEP_FORCE, RESET, DISABLE = range(3)
_SPLIT = 4097.  # 2**12 + 1: Veltkamp's split of a float32 into two 12-bit halves
BINDING = Binding('pbd_compliance_switch',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid', 'rest_length',
                   'compliance', 'constraint_valid', 'constraint_id', 'policy', 'old_step', 'old_id', 'old_rest',
                   'old_valid', 'old_multiplier'),
                  ('predicted_position', 'projected_position', 'recovered_velocity', 'claimed_slot',
                   'initial_multiplier', 'solved', 'multiplier'))


class Model(NamedTuple):
    particles: int
    pairs: tuple
    old_pairs: tuple
    iterations: int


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


def _predict(cx):
    fields = cx.fields
    mass = fields['inv_mass']
    zero = cx.binary('fill', mass, 0.)
    moving = cx.binary('greater', mass, zero)
    cx.release(zero)
    cx.issue('mul', moving, moving, fields['valid'])
    delta = cx.binary('mul_rows', fields['acceleration'], fields['timestep'])
    cx.issue('add', delta, fields['velocity'], delta)
    cx.issue('mul_rows', delta, delta, fields['timestep'])
    cx.issue('add', delta, fields['position'], delta)
    predicted = fields['predicted_position']
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), fields['position'].cols(axis), fields['valid'])
        cx.issue('copy_if', predicted.cols(axis), delta.cols(axis), moving)
    cx.issue('copy', fields['projected_position'], predicted)
    cx.release(delta)
    return moving



def _split(cx, value):
    """Veltkamp's split: ``value = high + low`` with 12 significant bits in each half, so their products are exact."""
    scaled = cx.binary('scale', value, _SPLIT)
    high = cx.binary('sub', scaled, value)
    cx.issue('sub', high, scaled, high)
    cx.release(scaled)
    low = cx.binary('sub', value, high)
    return high, low


def _quotient(cx, numerator, denominator):
    """``numerator / denominator`` rounded as float32 division rounds it, for a normal denominator.

    ``q = a * (1 / b)`` with the correctly rounded reciprocal is within an ulp of ``a / b``, but not always the
    float32 quotient (1 to 2 ulp with the table reciprocal of ``emit_div``). The residual ``a - q b`` is formed
    exactly: Dekker's product gives ``q b`` as ``p + e`` (Veltkamp halves, every partial product exact), ``a - p`` is
    exact (Sterbenz) and ``(a - p) - e`` is the representable residual. One correction ``q + r (1 / b)`` then gives
    the float32 quotient (0 differences from numpy's in 2,000,000 pairs over e**-20 to e**20, a quarter of them
    equal operands, with the reciprocal correctly rounded or an ulp off). ``pbd_step_state`` checks the committed
    seed ``history_multiplier * (dt / dt_old)**2 / 2 * share`` bit for bit against that quotient. Elsewhere (zero,
    subnormal, infinite or NaN denominator, infinite quotient) the result is ``emit_div``'s.
    """
    quotient = emit_div(cx, numerator, denominator, exact=True)
    inverse = cx.binary('recip_exact', denominator)
    product = cx.binary('mul', quotient, denominator)
    (q_high, q_low), (d_high, d_low) = _split(cx, quotient), _split(cx, denominator)
    error = cx.binary('mul', q_high, d_high)
    cx.issue('sub', error, error, product)
    for left, right in ((q_high, d_low), (q_low, d_high), (q_low, d_low)):
        term = cx.binary('mul', left, right)
        cx.issue('add', error, error, term)
        cx.release(term)
    for tile in (q_high, q_low, d_high, d_low):
        cx.release(tile)
    residual = cx.binary('sub', numerator, product)
    cx.release(product)
    cx.issue('sub', residual, residual, error)
    cx.release(error)
    cx.issue('mul', residual, residual, inverse)
    cx.release(inverse)
    corrected = cx.binary('add', quotient, residual)
    cx.release(residual)
    magnitude = cx.binary('abs', quotient)
    usable = cx.binary('lt', magnitude, 3.4028234663852886e38)
    cx.issue('abs', magnitude, denominator)
    normal = cx.binary('ge', magnitude, 2.**-126)
    cx.release(magnitude)
    cx.issue('mul', usable, usable, normal)
    cx.release(normal)
    cx.issue('copy_if', quotient, corrected, usable)
    cx.release(corrected)
    cx.release(usable)
    return quotient


def _claim(cx, model, edge, usable, scale):
    fields = cx.fields
    slot = fields['claimed_slot'].rows(edge, 1)
    initial = fields['initial_multiplier'].rows(edge, 1)
    keep = cx.binary('lt', fields['policy'].rows(edge, 1), RESET)
    cx.issue('mul', keep, keep, usable)
    pair = model.pairs[edge]
    for index, previous in enumerate(model.old_pairs):
        if previous not in (pair, pair[::-1]):
            continue
        diff = cx.binary('sub', fields['constraint_id'].rows(edge, 1), fields['old_id'].rows(index, 1))
        cx.issue('abs', diff, diff)
        distance = cx.temp(1, 1)
        cx.issue('sum_cols', distance, diff)
        cx.release(diff)
        match = cx.binary('le', distance, 0.)
        cx.release(distance)
        rest = cx.binary('sub', fields['rest_length'].rows(edge, 1), fields['old_rest'].rows(index, 1))
        cx.issue('abs', rest, rest)
        cx.issue('le', rest, rest, 0.)
        for mask in (rest, keep, fields['old_valid'].rows(index, 1)):
            cx.issue('mul', match, match, mask)
        cx.release(rest)
        number = cx.temp(1, 1, nl.int32)
        cx.issue('fill', number, number, index)
        cx.issue('copy_if', slot, number, match)
        cx.release(number)
        cx.issue('copy_if', initial, fields['old_multiplier'].rows(index, 1), match)
        cx.release(match)
    cx.release(keep)
    cx.issue('mul', initial, initial, scale)
    return initial


def _project(cx, model, edge, moving, active, alpha, scale, mode=None):
    fields = cx.fields
    left, right = model.pairs[edge]
    points = fields['projected_position']
    direction = cx.binary('sub', points.rows(left, 1), points.rows(right, 1))
    length = _normalize(cx, direction)
    mass = fields['inv_mass']
    weight = cx.binary('add', mass.rows(left, 1), mass.rows(right, 1))
    zero = cx.binary('fill', weight, 0.)
    usable = cx.binary('greater', length, zero)
    positive = cx.binary('greater', weight, zero)
    cx.release(zero)
    cx.issue('mul', usable, usable, positive)
    cx.release(positive)
    cx.issue('mul', usable, usable, active.rows(edge, 1))
    total = fields['multiplier'].rows(edge, 1)
    if mode == 'claim':
        _claim(cx, model, edge, usable, scale)
        for tile in (weight, length, direction, usable):
            cx.release(tile)
        return
    if mode == 'seed':
        claimed = cx.binary('ge', fields['claimed_slot'].rows(edge, 1), 0.)
        cx.issue('mul', usable, usable, claimed)
        cx.release(claimed)
        change = cx.select(usable, fields['initial_multiplier'].rows(edge, 1), 0.)
        cx.issue('copy', total, change)
    else:
        cx.issue('copy', fields['solved'].rows(edge, 1), usable)
        softness = alpha.rows(edge, 1)
        cx.issue('add', weight, weight, softness)
        divisor = cx.select(usable, weight, 1.)
        cx.issue('sub', length, length, fields['rest_length'].rows(edge, 1))
        history = cx.binary('mul', softness, total)
        cx.issue('add', length, length, history)
        cx.release(history)
        cx.issue('neg', length, length)
        quotient = _quotient(cx, length, divisor)
        cx.release(divisor)
        change = cx.select(usable, quotient, 0.)
        cx.release(quotient)
        cx.issue('add', total, total, change)
    cx.release(weight)
    cx.release(length)
    for axis in range(3):
        cx.issue('mul', direction.cols(axis), direction.cols(axis), change)
    cx.release(change)
    for node, op in ((left, 'add'), (right, 'sub')):
        update = cx.binary('mul', usable, moving.rows(node, 1))
        point = points.rows(node, 1)
        for axis in range(3):
            offset = cx.binary('mul', direction.cols(axis), mass.rows(node, 1))
            cx.issue(op, offset, point.cols(axis), offset)
            cx.issue('copy_if', point.cols(axis), offset, update)
            cx.release(offset)
        cx.release(update)
    cx.release(direction)
    cx.release(usable)


def emit(cx, model, constants):
    fields = cx.fields
    moving = _predict(cx)
    for name in ('claimed_slot', 'initial_multiplier', 'solved', 'multiplier'):
        cx.issue('fill', fields[name], fields[name], -1 if name == 'claimed_slot' else 0)
    if model.iterations:
        active = cx.binary('lt', fields['policy'], DISABLE)
        cx.issue('mul', active, active, fields['constraint_valid'])
        for indices in zip(*model.pairs, strict=True):
            valid = conv.gather_static(cx, fields['valid'], indices)
            cx.issue('mul', active, active, valid)
            cx.release(valid)
        step = fields['timestep'].cols(0)
        scale = _quotient(cx, step, fields['old_step'])
        cx.issue('mul', scale, scale, scale)
        cx.issue('scale', scale, scale, 0.5)          # half the force-preserving seed, as the reference
        steps = cx.binary('fill', active, 1.)
        cx.issue('mul_rows', steps, steps, step)
        cx.issue('mul', steps, steps, steps)
        material = cx.select(active, fields['compliance'], 0.)
        alpha = _quotient(cx, material, steps)
        cx.release(material)
        cx.release(steps)
        # Claims at the prediction, then each seed times one over the largest number of claimed rows at its
        # movable nodes (the seed moves them all at once), then the seeds row after row, as the reference.
        for edge in range(len(model.pairs)):
            _project(cx, model, edge, moving, active, alpha, scale, 'claim')
        if model.pairs:
            claimed = cx.binary('ge', fields['claimed_slot'], 0.)
            count = cx.binary('fill', fields['inv_mass'], 0.)
            emit_count(cx, count, claimed, model.pairs)
            cx.release(claimed)
            cx.issue('mul', count, count, moving)
            share = emit_row_scale(cx, count, np.array(model.pairs))
            cx.release(count)
            seed = fields['initial_multiplier']
            cx.issue('mul', seed, seed, share)
            cx.release(share)
        for sweep in range(model.iterations + 1):
            for edge in range(len(model.pairs)):
                _project(cx, model, edge, moving, active, alpha, None, 'seed' if sweep == 0 else None)
        cx.release(scale)
        cx.release(alpha)
        cx.release(active)
        final = cx.select(fields['solved'], fields['multiplier'], 0.)
        cx.issue('copy', fields['multiplier'], final)
        cx.release(final)
    cx.release(moving)
    cx.fields = dict(fields, original_position=fields['position'], velocity=fields['recovered_velocity'])
    pbd_velocity_recovery.emit(cx, model.particles, ())
    cx.fields = fields


def build(model, G=1):
    cx = conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        if name in ('position', 'velocity', 'acceleration', 'predicted_position', 'projected_position',
                    'recovered_velocity'):
            rows, width = model.particles, 3
        elif name in ('inv_mass', 'valid'):
            rows, width = model.particles, 1
        elif name in ('timestep', 'old_step'):
            rows, width = 1, 3 if name == 'timestep' else 1
        else:
            rows = len(model.old_pairs if name.startswith('old_') else model.pairs)
            width = 3 if name in ('constraint_id', 'old_id') else 1
        dtype = nl.int32 if name in ('claimed_slot', 'solved', 'policy', 'valid', 'constraint_valid',
                                     'old_valid') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx, model, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(BINDING.reads)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def switch_kernel(timestep, position, velocity, acceleration, inv_mass, valid, rest_length, compliance,
                      constraint_valid, constraint_id, policy, old_step, old_id, old_rest, old_valid, old_multiplier):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, valid, rest_length,
                                       compliance, constraint_valid, constraint_id, policy, old_step, old_id,
                                       old_rest, old_valid, old_multiplier)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:inputs])
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       switch_kernel, shapes[:inputs], types)


def _pack_ids(ids):
    """Three exactly representable limbs; retain the sign of the high limb."""
    wide = ids.astype(np.uint64 if ids.dtype.kind == 'u' else np.int64)
    mask = (1 << 22) - 1
    return np.stack((wide & mask, (wide >> 22) & mask, wide >> 44), axis=-1).astype(np.float32)


def _check_ids(ids, active):
    for row, mask in zip(ids, active, strict=True):
        selected = row[mask]
        if len(np.unique(selected)) != len(selected):
            raise ValueError('duplicate active constraint ID')


def _pairs(endpoints):
    return tuple(map(tuple, endpoints.tolist())) or ((0, 0),)


def pbd_compliance_switch(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance,
                          endpoints, valid, constraint_valid, iterations, constraint_id, policy, *, history=None):
    """Simulate a float32 frame. Pass its position, velocity and snapshot directly to the next call."""
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected finite positive scalar timestep')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if (position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape
            or acceleration.shape != position.shape or inv_mass.shape != position.shape[:2]
            or valid.shape != inv_mass.shape or valid.dtype != np.bool_):
        raise ValueError('expected matching particle arrays and boolean validity')
    floats = (position, velocity, acceleration, inv_mass, rest_length, compliance)
    if any(value.dtype != np.float32 for value in floats):
        raise TypeError('kernel simulation requires float32 arrays')
    envs, particles = valid.shape
    if (endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu'
            or (endpoints < 0).any() or (endpoints >= particles).any()):
        raise ValueError('expected in-range particle pairs')
    shape = (envs, len(endpoints))
    if (policy.shape != shape or policy.dtype.kind not in 'iu' or (policy < 0).any() or (policy > DISABLE).any()):
        raise ValueError('expected integer switch policies')
    if (constraint_valid.shape != shape or constraint_valid.dtype != np.bool_ or rest_length.shape != shape
            or compliance.shape != shape or constraint_id.shape not in (shape, shape[1:])
            or constraint_id.dtype.kind not in 'iu'):
        raise ValueError('incompatible constraint layout')
    ids = np.broadcast_to(constraint_id, shape)
    active = constraint_valid & (policy != DISABLE) & valid[:, endpoints].all(axis=-1)
    _check_ids(ids, active)
    if not (inv_mass[valid] >= 0).all():
        raise ValueError('expected nonnegative inverse mass')
    for values in (rest_length, compliance):
        if not (np.isfinite(values[active]) & (values[active] >= 0)).all():
            raise ValueError('expected finite nonnegative active parameters')
    if history is None or not iterations:
        history = FrameHistory(step[()], ids, endpoints, rest_length, compliance, np.zeros(shape, bool),
                               np.zeros(shape, np.float32))
    old_shape = (envs, len(history.endpoints))
    old_step = np.asarray(history.timestep, np.float32)
    if (old_step.ndim or not np.isfinite(old_step) or old_step <= 0 or history.endpoints.shape != (old_shape[1], 2)
            or history.endpoints.dtype.kind not in 'iu' or history.constraint_id.shape != old_shape
            or history.constraint_id.dtype.kind not in 'iu' or history.valid.shape != old_shape
            or history.valid.dtype != np.bool_):
        raise ValueError('incompatible history layout')
    _check_ids(history.constraint_id, history.valid)
    for values in (history.rest_length, history.compliance, history.multiplier):
        if values.shape != old_shape or values.dtype != np.float32 or not np.isfinite(values[history.valid]).all():
            raise ValueError('incompatible history values')
    if (history.rest_length[history.valid] < 0).any() or (history.compliance[history.valid] < 0).any():
        raise ValueError('invalid history parameters')

    def padded(array):
        return array if array.shape[1] else np.zeros((envs, 1, *array.shape[2:]), array.dtype)

    model = Model(max(1, particles), _pairs(endpoints), _pairs(history.endpoints), int(iterations))
    data = SimpleNamespace(nenv=envs, timestep=np.broadcast_to(step, (envs, 3)), position=padded(position),
                           velocity=padded(velocity), acceleration=padded(acceleration), inv_mass=padded(inv_mass),
                           valid=padded(valid), rest_length=padded(rest_length), compliance=padded(compliance),
                           constraint_valid=padded(constraint_valid), constraint_id=_pack_ids(padded(ids)),
                           policy=padded(policy), old_step=np.broadcast_to(old_step, (envs, 1)),
                           old_id=_pack_ids(padded(history.constraint_id)), old_rest=padded(history.rest_length),
                           old_valid=padded(history.valid), old_multiplier=padded(history.multiplier))
    if not envs:
        snapshot = FrameHistory(step[()], ids.copy(), endpoints.copy(), rest_length.copy(), compliance.copy(),
                                np.empty(shape, bool), np.empty(shape, np.float32))
        return FrameStep(position.copy(), position.copy(), velocity.copy(), np.empty(shape, int),
                         np.empty(shape, np.float32), snapshot)
    kernel = build(model)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    sizes = (particles,) * 3 + (len(endpoints),) * 4
    arrays = [np.concatenate(parts)[:envs].reshape(envs, max(1, size), 3 if index < 3 else 1)[:, :size]
              for index, (parts, size) in enumerate(zip(zip(*batches, strict=True), sizes, strict=True))]
    claimed, initial, solved, multiplier = (array[..., 0] for array in arrays[3:])
    snapshot = FrameHistory(step[()], ids.copy(), endpoints.copy(), rest_length.copy(), compliance.copy(),
                            solved.astype(bool), multiplier)
    return FrameStep(*arrays[:3], claimed.astype(int), initial, snapshot)
