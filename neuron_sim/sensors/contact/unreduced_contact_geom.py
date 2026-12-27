# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: batched unreduced geometry writeback.
"""NKI implementation of the unreduced contact geometry writeback."""

import nki.isa as nisa
import nki.language as nl

from neuron_sim.contact.slots import contact_sensor_gather as _contact_sensor_gather
from neuron_sim.sensors.contact.contact_sensor_record_slots import kernel as _contact_sensor_record_slots
from neuron_sim.runtime import conv as _conv
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="unreduced_contact_geom",
    summary="Write the matched unreduced contact geometry records into resident sensor data on the device.",
    reference=(),
    kernel=("emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

__all__ = ('emit', 'execute_ops')


def emit(cx, sensor_adr, capacity, matched, *, dist=None, pos=None, frame=None, flip=None):
    """Borrow matched[1,K] and raw [K,width] tiles; return owned int32 source and valid.

    Update resident sensordata[S,1]. Frames are row-major; flip is a per-record 0/1 bit.
    """
    rows, count = matched.shape
    target = cx.fields['sensordata']
    if rows != 1 or target.shape[1] != 1 or capacity < 0:
        raise ValueError('expected one match row, packed sensordata and nonnegative capacity')
    for field, width in ((dist, 1), (pos, 3), (frame, 9), (flip, 1)):
        if field is not None and field.shape != (count, width):
            raise ValueError('geometry shape does not match source records')
    normal = frame.cols(0, 3) if frame is not None else None
    fields = [field for field in (dist, pos, normal) if field is not None]
    stride = sum(field.shape[1] for field in fields)
    if not stride or sensor_adr < 0 or sensor_adr + capacity * stride > target.shape[0]:
        raise ValueError('missing geometry or sensor interval outside sensordata')

    ids = cx.temp(max(count, 1), 1, nl.int32)
    for record in range(count):
        row = ids.rows(record, 1)
        cx.issue('fill', row, row, record)
    source, valid = _contact_sensor_record_slots.emit(cx, ids.rows(0, count), matched, capacity)
    cx.release(ids)
    if not capacity:
        return source, valid

    reverse = normal is not None and flip is not None
    if reverse:
        fields.append(flip)
    readings = list(_contact_sensor_gather.emit(cx, valid, source, *fields))
    if reverse:
        predicate = readings.pop()
        axis = readings[-1]
        negative = cx.binary('neg', axis)
        for component in range(3):
            cx.issue('copy_if', axis.cols(component), negative.cols(component), predicate)
        cx.release(negative)
        cx.release(predicate)

    _, groups, height, pitch = cx.shapes[target.slot]
    offset = (target.first + sensor_adr) * pitch + target.col
    for field in readings:
        width = field.shape[1]
        pattern = ((groups * height * pitch, 128), (height * pitch, groups), (stride * pitch, capacity), (pitch, width))
        cx.ops.append(('geom_store', target.slot, field.ref(), (offset, pattern)))
        cx.instructions['Vector'] += 1
        offset += width * pitch
        cx.release(field)
    return source, valid


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for op, dst, left, right in ops:
        if op == 'geom_store':
            offset, pattern = right
            nisa.tensor_copy(dst=slots[dst].ap(pattern=pattern, offset=offset), src=_conv._view(slots, left),
                             engine=nisa.vector_engine)
        else:
            _contact_sensor_gather.execute_ops(slots, ((op, dst, left, right),), lower)
