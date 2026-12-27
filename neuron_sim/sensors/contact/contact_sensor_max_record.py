# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: selected contact readout fixture.
"""NKI fusion of the joint maxforce contact record in contact order, without re-matching."""

from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.sensors.contact.sensor_contact_maxforce import kernel as maxforce
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_sensor_max_record",
    summary="Write the full record of the largest-force matched contact for each sensor.",
    reference=(),
    kernel=("emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, matched, forcetorque, dist, pos, frame, addresses, contact_id=None):
    """Write force/dist/pos/normal/tangent per matched sensor; caller owns returned slot and valid tiles."""
    sensors, count = matched.shape
    if len(addresses) != sensors or (dist.shape, pos.shape, frame.shape) != ((count, 1), (count, 3), (count, 9)):
        raise ValueError('expected one record address per sensor and dist/pos/frame per contact')
    target = cx.fields['sensordata']
    index, valid = maxforce.emit(cx, matched, forcetorque, contact_id)
    pieces = gather.emit(cx, valid, index, forcetorque.cols(0, 3), dist, pos, frame.cols(0, 6))
    for sensor, address in enumerate(addresses):
        record = target.rows(int(address), 13)
        offset = 0
        for piece in pieces:
            row = piece.rows(sensor, 1)
            for component in range(row.shape[1]):
                cx.issue('copy', record.rows(offset, 1), row.cols(component))
                offset += 1
    for piece in pieces:
        cx.release(piece)
    return index, valid


def execute_ops(slots, ops, lower=_conv.execute_ops):
    """Lower both inlined emitters and delegate other operations to the caller."""
    def lower_selection(slots, ops):
        maxforce.execute_ops(slots, ops, lower)

    gather.execute_ops(slots, ops, lower_selection)
