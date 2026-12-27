"""Refresh resident maxforce records from the current frame's contact slots."""

from neuron_sim.sensors.contact import contact_sensor_max_record as _contact_sensor_max_record
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.slots.sensor_contact_match import kernel as _sensor_contact_match
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_maxforce_refresh",
    summary="Refresh resident maxforce sensor records from the current contact slots.",
    reference=(),
    kernel=("emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, layout, geom, active, wrench, dist, pos, frame, contact_id=None, geom_source=None):
    """Borrow resident tiles; overwrite only the selected 13-component sensor ranges.

    ``geom_source`` (the model's table on decomposed meshes, else ``None``) goes to matching.
    """
    if any(width != 13 for width in layout.sensor_dim):
        raise ValueError('expected force/dist/pos/normal/tangent records')
    matched = _sensor_contact_match.emit(cx, layout, geom, active, geom_source=geom_source)
    index, valid = _contact_sensor_max_record.emit(
        cx, matched, wrench, dist, pos, frame, layout.sensor_adr, contact_id)
    for temporary in (index, valid, matched):
        cx.release(temporary)


def execute_ops(slots, ops, lower=_conv.execute_ops):
    def lower_match(slots, ops):
        _sensor_contact_match.execute_ops(slots, ops, lower)

    _contact_sensor_max_record.execute_ops(slots, ops, lower_match)
