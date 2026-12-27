"""Resident joint differences with runtime type and independent address tables."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_div, emit_div_rounded
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding, JointType, Model, make_data_class

BINDING = Binding('joint_state_delta', ('qpos0', 'qpos1', 'qvel0', 'dt', 'joints', 'joint_id'),
                  ('delta', 'qvel', 'rebuilt_qpos'))
_Data = make_data_class((*BINDING.reads, *BINDING.writes))


def bind(model, qpos0, qpos1, dt, *, qvel0=None, env_ids=None, joint_id=None):
    """Pack joint-difference inputs. Optional joint_id is one joint per environment, -1 for all."""
    tables = (model.jnt_type, model.jnt_qposadr, model.jnt_dofadr)
    if any(table.shape != (model.njnt,) or table.dtype.kind not in 'iu' for table in tables):
        raise ValueError('invalid joint tables')
    if any(int(kind) not in range(4) for kind in tables[0]):
        raise ValueError('unknown joint type')
    for addresses, size, widths in ((tables[1], model.nq, (7, 4, 1, 1)), (tables[2], model.nv, (6, 3, 1, 1))):
        cursor = 0
        for index in np.argsort(addresses):
            if addresses[index] != cursor:
                raise ValueError('overlapping or missing joint range')
            cursor += widths[tables[0][index]]
        if cursor != size:
            raise ValueError('inconsistent joint width')
    if qpos0.ndim != 2 or qpos0.shape[1] != model.nq or qpos1.shape != qpos0.shape:
        raise ValueError('expected two (E,nq) frames')
    count = len(qpos0)
    if qvel0 is None:
        qvel0 = np.zeros((count, model.nv), np.float32)
    if qvel0.shape != (count, model.nv) or any(arg.dtype != np.float32 for arg in (qpos0, qpos1, qvel0)):
        raise ValueError('expected float32 frames and (E,nv) velocity')
    rows = np.arange(count) if env_ids is None else np.asarray(env_ids)
    if rows.ndim != 1 or (rows.size and rows.dtype.kind not in 'iu'):
        raise TypeError('expected integer env_ids')
    if (rows < 0).any() or (rows >= count).any():
        raise IndexError('env_ids out of range')
    rows = rows.astype(np.int64)
    ids = np.asarray(-1 if joint_id is None else joint_id)
    if ids.shape not in ((), (count,)) or ids.dtype.kind not in 'iu' or (ids < -1).any() or (ids >= model.njnt).any():
        raise ValueError('invalid joint_id')
    target = np.full(count, -2, np.int32)
    target[rows] = np.broadcast_to(ids, (count,))[rows]
    dt = np.asarray(dt)
    if dt.shape not in ((), (count,)) or dt.dtype.kind not in 'iuf':
        raise ValueError('expected scalar or (E,) dt')
    duration = np.broadcast_to(dt, (count,))
    times = duration.astype(np.float32)
    if (duration[rows] < 0).any() or ((duration[rows] > 0) & (times[rows] == 0)).any():
        raise ValueError('invalid duration')
    if not all(np.isfinite(array[rows]).all() for array in (times, qpos0, qpos1)):
        raise ValueError('nonfinite selected inputs')
    for kind, address in zip(*tables[:2], strict=True):
        if kind in (JointType.FREE, JointType.BALL):
            start = int(address) + (3 if kind == JointType.FREE else 0)
            if any((frame[rows, start:start + 4] == 0).all(axis=1).any() for frame in (qpos0, qpos1)):
                raise ValueError('zero quaternion')
    joints = np.broadcast_to(np.stack(tables, axis=1).astype(np.int32), (count, model.njnt, 3))
    return _Data(count, np.float32, qpos0, qpos1, qvel0, times, joints, target,
                 np.empty_like(qvel0), np.empty_like(qvel0), np.empty_like(qpos0))


def _custom(cx, kind, dst, src, arg):
    cx.ops.append((kind, dst.ref(), src.ref(), arg))
    cx.instructions['Vector'] += 1


def _equal(cx, src, value):
    result = cx.temp(*src.shape)
    _custom(cx, 'equal', result, src, value)
    return result


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, arg = instruction
        if kind == 'equal':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.equal, operand0=arg, engine=nisa.vector_engine)
        elif kind == 'pick':
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, left)
            mask = _conv._view(slots, arg).view(nl.uint32)
            if src.shape[2] != dst.shape[2]:
                src = src.broadcast(2, dst.shape[2])
            if mask.shape[3] != dst.shape[3]:
                mask = mask.broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=mask)
        elif kind == 'expand':
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=_conv._view(slots, left).broadcast(3, arg),
                             engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _unit(cx, frame, free, rotating):
    quat = cx.binary('copy', frame.cols(0, 4))
    _custom(cx, 'pick', quat, frame.cols(3, 4), free.ref())
    identity = cx.binary('fill', quat, 0.)
    cx.issue('fill', identity.cols(0), identity.cols(0), 1.)
    _custom(cx, 'pick', identity, quat, rotating.ref())
    magnitude = cx.binary('abs', identity)
    cx.issue('neg', magnitude, magnitude)
    maximum = cx.temp(frame.shape[0], 1)
    cx.issue('min_cols', maximum, magnitude)
    cx.issue('neg', maximum, maximum)
    large = cx.binary('ge', maximum, 2.**125)
    small = cx.binary('scale', maximum, 2.**-24)
    cx.issue('copy_if', maximum, small, large)
    cx.issue('scale', quat, identity, 2.**-24)
    _custom(cx, 'pick', identity, quat, large.ref())
    _custom(cx, 'expand', quat, maximum, 4)
    scaled = emit_div(cx, identity, quat)
    _math._release(cx, identity, quat, maximum, magnitude, large, small)
    result = _math._normalize_quat(cx, scaled)
    cx.release(scaled)
    return result


def _rotation(cx, origin, end):
    inverse = _math.emit_quat_inv(cx, origin)
    relative = _math.emit_quat_mul(cx, inverse, end)
    cx.release(inverse)
    vector = relative.cols(1, 3)
    magnitude = cx.binary('abs', vector)
    pivot = cx.binary('copy', vector.cols(0))
    largest = magnitude.cols(0)
    for col in (1, 2):
        bigger = cx.binary('greater', magnitude.cols(col), largest)
        cx.issue('copy_if', pivot, vector.cols(col), bigger)
        cx.issue('copy_if', largest, magnitude.cols(col), bigger)
        cx.release(bigger)
    scalar = relative.cols(0)
    flip = cx.binary('lt', scalar, 0.)
    half = _equal(cx, scalar, 0.)
    axis_negative = cx.binary('lt', pivot, 0.)
    cx.issue('copy_if', flip, axis_negative, half)
    negative = cx.binary('neg', vector)
    _custom(cx, 'pick', vector, negative, flip.ref())
    _math._release(cx, magnitude, pivot, flip, half, axis_negative, negative)
    axis, length = emit_normalize3(cx, vector)
    cosine = cx.binary('abs', scalar)
    angle = emit_atan2(cx, length, cosine)
    cx.issue('scale', angle, angle, 2.)
    result = _math._scale(cx, angle, axis)
    _math._release(cx, angle, cosine, length, axis, relative)
    return result


def _scatter(cx, addresses, valid, pairs):
    """Commit each matching window, masking off columns beyond the joint's width."""
    for offset in range(pairs[0][0].shape[1]):
        width = min(valid.shape[1], pairs[0][0].shape[1] - offset)
        match = _equal(cx, addresses, offset)
        mask = _math._scale(cx, match, valid.cols(0, width))
        for row in range(addresses.shape[0]):
            for dst, src in pairs:
                cx.issue('copy_if', dst.cols(offset, width), src.rows(row, 1).cols(0, width), mask.rows(row, 1))
        _math._release(cx, match, mask)


def emit(cx, model):
    """Gather seven-wide windows, compute all local joints together, then scatter."""
    fields = cx.fields
    count = model.njnt
    kind, pos, dof = (fields['joints'].cols(col) for col in range(3))
    enabled = cx.temp(count, 1)
    all_joints = _equal(cx, fields['joint_id'], -1)
    for row in range(count):
        single = _equal(cx, fields['joint_id'], row)
        cx.issue('add', enabled.rows(row, 1), all_joints, single)
        cx.release(single)
    cx.release(all_joints)
    free = _equal(cx, kind, int(JointType.FREE))
    ball = _equal(cx, kind, int(JointType.BALL))
    rotating = cx.binary('add', free, ball)
    cx.issue('mul', rotating, rotating, enabled)
    frames = [cx.temp(count, 7) for _ in range(2)]
    for frame in frames:
        cx.issue('fill', frame, frame, 0.)
    for offset in range(model.nq):
        match = _equal(cx, pos, offset)
        cx.issue('mul', match, match, enabled)
        width = min(7, model.nq - offset)
        for frame, name in zip(frames, ('qpos0', 'qpos1'), strict=True):
            _custom(cx, 'pick', frame.cols(0, width), fields[name].cols(offset, width), match.ref())
        cx.release(match)
    start, end = frames
    origin = _unit(cx, start, free, rotating)
    target = _unit(cx, end, free, rotating)
    turn = _rotation(cx, origin, target)
    one = cx.binary('fill', free, 1.)
    replay = _math.emit_quat_integrate(cx, origin, turn, one)
    _math._release(cx, one, origin, target)
    change, rebuilt = cx.temp(count, 6), cx.temp(count, 7)
    cx.issue('sub', change.cols(0, 3), end.cols(0, 3), start.cols(0, 3))
    cx.issue('add', rebuilt.cols(0, 3), start.cols(0, 3), change.cols(0, 3))
    cx.issue('copy', change.cols(3, 3), turn)
    cx.issue('copy', rebuilt.cols(3, 4), replay)
    _custom(cx, 'pick', change.cols(0, 3), turn, ball.ref())
    _custom(cx, 'pick', rebuilt.cols(0, 4), replay, ball.ref())
    _math._release(cx, start, end, turn, replay, ball)
    stationary = _equal(cx, fields['dt'], 0.)
    safe = cx.binary('copy', fields['dt'])
    one = cx.binary('fill', safe, 1.)
    cx.issue('copy_if', safe, one, stationary)
    inactive = _equal(cx, fields['joint_id'], -2)
    cx.issue('copy_if', safe, one, inactive)
    cx.release(inactive)
    divisor = cx.temp(count, 6)
    for row in range(count):
        _custom(cx, 'expand', divisor.rows(row, 1), safe, 6)
    velocity = emit_div_rounded(cx, change, divisor, exact=True)
    cx.issue('fill', divisor, divisor, 0.)
    for row in range(count):
        _custom(cx, 'pick', velocity.rows(row, 1), divisor.rows(row, 1), stationary.ref())
    _math._release(cx, divisor, safe, stationary, one)
    cx.issue('copy', fields['rebuilt_qpos'], fields['qpos0'])
    cx.issue('copy', fields['qvel'], fields['qvel0'])
    cx.issue('fill', fields['delta'], fields['delta'], 0.)
    cx.issue('mul', free, free, enabled)
    valid = _math._join(cx, enabled, rotating, rotating, rotating, free, free, free)
    _scatter(cx, pos, valid, [(fields['rebuilt_qpos'], rebuilt)])
    cx.issue('copy', valid.cols(3), free)
    _scatter(cx, dof, valid.cols(0, 6),
             [(fields['delta'], change), (fields['qvel'], velocity)])
    _math._release(cx, valid, enabled, rotating, free, rebuilt, change, velocity)


def build(m, G=1):
    if isinstance(m, Model):
        return m.cache((__name__, G), lambda: _build(m, G))
    return _build(m, G)


def _build(m, G):
    cx = _conv.Context(G)
    sizes = ((1, m.nq), (1, m.nq), (1, m.nv), (1, 1), (m.njnt, 3), (1, 1), (1, m.nv), (1, m.nv), (1, m.nq))
    for index, (name, size) in enumerate(zip((*BINDING.reads, *BINDING.writes), sizes, strict=True)):
        cx.fields[name] = cx.temp(*size, nl.int32 if index in (4, 5) else nl.float32)
    emit(cx, m)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 9

    @nki.jit
    def kernel(qpos0, qpos1, qvel0, dt, joints, joint_id):
        arrays = (qpos0, qpos1, qvel0, dt, joints, joint_id)
        tiles = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(6):
            nisa.dma_copy(dst=tiles[index], src=arrays[index])
        _execute(tiles, ops)
        outputs = [nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in range(6, 9)]
        for index in range(3):
            nisa.dma_copy(dst=outputs[index], src=tiles[index + 6])
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:6], (np.float32,) * 4 + (np.int32,) * 2)


def joint_state_delta(model, *args, G=1, **kwargs):
    data = bind(model, *args, **kwargs)
    result = build(model, G).simulate(data)
    return tuple(getattr(result, name) for name in BINDING.writes)
