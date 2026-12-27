"""Write complete nearest-contact records in contact order in the caller's Context."""

from neuron_sim.contact.slots import contact_sensor_gather as _contact_sensor_gather
from neuron_sim.sensors.core.sensor import kernel as _sensor
from neuron_sim.contact.slots.sensor_contact_match import kernel as _sensor_contact_match
from neuron_sim.sensors.contact.sensor_contact_mindist import kernel as _sensor_contact_mindist
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_nearest_readout",
    summary="Write complete nearest-contact sensor records in contact order.",
    reference=(),
    kernel=("emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, layout, matched, wrench, dist, pos, frame):
    """Borrow resident inputs; return owned (valid, index) for the records written."""
    sensors, count = matched.shape
    if len(layout.sensor_dim) != sensors or any(width != 13 for width in layout.sensor_dim):
        raise ValueError('expected force/dist/pos/normal/tangent for each sensor')
    if wrench.shape not in ((count, 3), (count, 6)) or (pos.shape, frame.shape) != ((count, 3), (count, 9)):
        raise ValueError('expected contact-order force, position and frame per slot')
    valid, index = _sensor_contact_mindist.emit(cx, matched, dist)
    fields = _contact_sensor_gather.emit(cx, valid, index, wrench.cols(0, 3), dist, pos, frame.cols(0, 6))
    packed = cx.temp(13 * sensors, 1)
    offset = 0
    for sensor in range(sensors):
        for field in fields:
            row = field.rows(sensor, 1)
            for component in range(row.shape[1]):
                cx.issue('copy', packed.rows(offset, 1), row.cols(component))
                offset += 1
    for field in fields:
        cx.release(field)
    _sensor.emit_put(cx, layout, packed)
    cx.release(packed)
    return valid, index


def execute_ops(slots, ops, lower=_sensor_contact_match.execute_ops):
    """Lower gather and selection together with the caller's other operations."""
    def selection(slots, ops):
        _sensor_contact_mindist.execute_ops(slots, ops, lower)

    _contact_sensor_gather.execute_ops(slots, ops, selection)
