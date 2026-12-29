"""Batched signed XBODY motion on runtime-selected reference axes."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3, emit_rotate
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('view_moving_axes', ('xpos', 'xquat', 'subtree_com', 'cvel', 'ref_body', 'obs_body', 'local_axis'),
                  ('world_axis', 'projection', 'projection_rate', 'angular_speed', 'valid'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


class MovingAxes(NamedTuple):
    world_axis: np.ndarray
    projection: np.ndarray
    projection_rate: np.ndarray
    angular_speed: np.ndarray
    valid: np.ndarray


def _unit(cx, axis):
    magnitude = cx.binary('abs', axis)
    finite = cx.binary('lt', magnitude, float('inf'))
    valid = cx.temp(axis.shape[0], 1)
    cx.issue('min_cols', valid, finite)
    cx.release(finite)
    negative = cx.binary('neg', magnitude)
    cx.release(magnitude)
    scale = cx.temp(*valid.shape)
    cx.issue('min_cols', scale, negative)
    cx.release(negative)
    cx.issue('neg', scale, scale)
    positive = cx.binary('ge', scale, 2.**-149)
    cx.issue('mul', valid, valid, positive)
    cx.release(positive)
    safe = cx.select(valid, scale, 1.)
    cx.release(scale)
    small = cx.binary('lt', safe, 2.**-100)
    large = cx.binary('ge', safe, 2.**100)
    power = cx.binary('fill', safe, 2.**64)
    factor = cx.select(small, power, 1.)
    cx.issue('fill', power, power, 2.**-64)
    cx.issue('copy_if', factor, power, large)
    for tile in (small, large, power):
        cx.release(tile)
    cx.issue('mul', safe, safe, factor)
    inverse = emit_recip(cx, safe)
    cx.release(safe)
    scaled = cx.temp(*axis.shape)
    for col in range(3):
        part = cx.select(valid, axis.cols(col), 0.)
        cx.issue('mul', part, part, factor)
        cx.issue('mul', scaled.cols(col), part, inverse)
        cx.release(part)
    cx.release(factor)
    cx.release(inverse)
    unit, length = emit_normalize3(cx, scaled)
    cx.release(scaled)
    cx.release(length)
    return unit, valid


def _motion(cx, metadata, valid, body, reference):
    fields = cx.fields
    extra = (fields['xquat'],) if reference else ()
    position, info, *quat = gather.emit(cx, valid, body, fields['xpos'], metadata, *extra)
    moving = info.cols(1)
    velocity, = gather.emit(cx, moving, body, fields['cvel'])
    center, = gather.emit(cx, valid, info.cols(0), fields['subtree_com'])
    cx.release(info)
    angular = velocity.cols(0, 3)
    offset = cx.binary('sub', position, center)
    cx.release(center)
    linear = emit_cross(cx, angular, offset)
    cx.release(offset)
    cx.issue('add', linear, linear, velocity.cols(3, 3))
    return position, velocity, linear, *quat


def emit(cx, model, metadata):
    fields = cx.fields
    unit, valid = _unit(cx, fields['local_axis'])
    for body in (fields['ref_body'], fields['obs_body']):
        for op, limit in (('ge', 0), ('lt', model.nbody)):
            mask = cx.binary(op, body, limit)
            cx.issue('mul', valid, valid, mask)
            cx.release(mask)
    cx.issue('copy', fields['valid'], valid)
    origin, ref_vel, linear, quat = _motion(cx, metadata, valid, fields['ref_body'], True)
    position, obs_vel, velocity = _motion(cx, metadata, valid, fields['obs_body'], False)
    axis = emit_rotate(cx, unit, quat)
    cx.release(unit)
    cx.release(quat)
    spin = ref_vel.cols(0, 3)
    axis_rate = emit_cross(cx, spin, axis)
    angular = cx.binary('sub', obs_vel.cols(0, 3), spin)
    cx.release(ref_vel)
    cx.release(obs_vel)
    speed = emit_dot3(cx, angular, axis)
    cx.release(angular)
    delta = cx.binary('sub', position, origin)
    relative = cx.binary('sub', velocity, linear)
    for tile in (position, origin, velocity, linear):
        cx.release(tile)
    rate_terms = cx.binary('mul', relative, axis)
    cx.release(relative)
    cx.issue('mul', axis_rate, axis_rate, delta)
    cx.issue('add', rate_terms, rate_terms, axis_rate)
    cx.release(axis_rate)
    rate = cx.binary('add', rate_terms.cols(0), rate_terms.cols(1))
    cx.issue('add', rate, rate, rate_terms.cols(2))
    cx.release(rate_terms)
    projection = emit_dot3(cx, delta, axis)
    cx.release(delta)
    for name, value in zip(BINDING.writes[:4], (axis, projection, rate, speed), strict=True):
        output = fields[name]
        cx.issue('fill', output, output, 0.)
        for col in range(output.shape[1]):
            cx.issue('copy_if', output.cols(col), value.cols(col), valid)
        cx.release(value)
    cx.release(valid)


def build(m, G=1, *, tasks=1):
    if type(tasks) is not int or tasks < 1:
        raise ValueError('expected a positive task count')
    return m.cache((__name__, G, tasks), lambda: _build(m, G, tasks))


def _build(model, group, tasks):
    cx = _conv.Context(group)
    widths = (3, 4, 3, 6, 1, 1, 3, 3, 1, 1, 1, 1)
    for index, name in enumerate(BINDING.reads + BINDING.writes):
        dtype = nl.int32 if name in ('ref_body', 'obs_body', 'valid') else nl.float32
        cx.fields[name] = cx.temp(model.nbody if index < 4 else tasks, widths[index], dtype)
    metadata = cx.temp(model.nbody, 2, nl.int32)
    moving = model.body_dofnum[model.body_weldid] != 0
    table = np.stack((model.body_rootid, moving), axis=1).astype(np.int32)
    constants = np.broadcast_to(table, cx.shapes[metadata.slot]).copy()
    emit(cx, model, metadata)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(widths) + 1
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')
    table_slot = metadata.slot

    @nki.jit
    def kernel(xpos, xquat, subtree_com, cvel, ref_body, obs_body, local_axis):
        slots = [nl.ndarray(shapes[idx], dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        inputs = (xpos, xquat, subtree_com, cvel, ref_body, obs_body, local_axis)
        for idx in range(len(inputs)):
            nisa.dma_copy(dst=slots[idx], src=inputs[idx])
        nisa.dma_copy(dst=slots[table_slot], src=_conv.shared_constant(constants))
        gather.execute_ops(slots, ops)
        outputs = []
        for idx in range(len(inputs), table_slot):
            out = nl.ndarray(shapes[idx], dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    types = (np.float32,) * 4 + (np.int32, np.int32, np.float32)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(types)], types)


def _ids(values, shape):
    ids = np.asarray(values)
    if ids.dtype.kind not in 'iu':
        raise TypeError('body IDs must be integers')
    if ids.shape == shape[:1] and len(shape) == 2:
        ids = ids[:, None]
    if ids.dtype.itemsize > 4 or ids.dtype == np.uint32:
        ids = ids.clip(0 if ids.dtype.kind == 'u' else -2147483648, 2147483647)
    return np.broadcast_to(ids.astype(np.int32, copy=False), shape)


def view_moving_axes(model, data, ref_body, obs_body, local_axis):
    """Run a float32 query without modifying Data or capturing runtime body IDs."""
    if data.dtype != np.float32:
        raise TypeError('kernel simulation requires float32 Data')
    axis = np.asarray(local_axis, np.float32)
    if axis.ndim not in (2, 3) or axis.shape[0] != data.nenv or axis.shape[-1] != 3:
        raise ValueError('local_axis must have shape (nenv, [ntask,] 3)')
    shape = axis.shape[:-1]
    ref, obs = _ids(ref_body, shape), _ids(obs_body, shape)
    state = _Data(data.nenv, data.dtype, data.xpos, data.xquat, data.subtree_com, data.cvel, ref, obs, axis,
                  np.empty_like(axis), *(np.empty(shape, np.float32) for _ in range(3)), np.empty(shape, bool))
    if axis.size:
        state = build(model, tasks=shape[1] if axis.ndim == 3 else 1).simulate(state)
    return MovingAxes(*(getattr(state, name) for name in BINDING.writes))
