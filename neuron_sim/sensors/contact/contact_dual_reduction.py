"""Fuse two full contact-order readouts over one resident frame."""

from types import SimpleNamespace

from neuron_sim.sensors.contact import contact_sensor_max_record as _contact_sensor_max_record, contact_nearest_readout as _contact_nearest_readout
from neuron_sim.contact.slots.sensor_contact_match import kernel as _sensor_contact_match
from neuron_sim.sensors.contact.sensor_contact_maxforce import kernel as maxforce
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.types import SensorType
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_dual_reduction",
    summary="Fuse the nearest-contact and largest-force readouts over one resident contact frame.",
    reference=(),
    kernel=("emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, model, geom, active, wrench, dist, pos, frame):
    """Borrow contact-order records and update only the two model-declared intervals."""
    sensors = table(model, (SensorType.CONTACT,))
    specs, modes, counts = model.sensor_intprm[sensors.sensor_id].T
    if (sorted(modes) != [1, 2] or any(specs != (2 | 8 | 16 | 32 | 64)) or any(counts != 1)
            or any(sensors.sensor_dim != 13)):
        raise ValueError('expected one full mindist and one full maxforce record')
    matched = _sensor_contact_match.emit(cx, sensors, geom, active, geom_source=model.arrays.get('geom_source'))
    for row, mode in enumerate(modes):
        address = int(sensors.sensor_adr[row])
        mask = matched.rows(row, 1)
        if mode == 1:
            layout = SimpleNamespace(sensor_dim=(13,), address=range(address, address + 13))
            selection = _contact_nearest_readout.emit(cx, layout, mask, wrench, dist, pos, frame)
        else:
            selection = _contact_sensor_max_record.emit(cx, mask, wrench, dist, pos, frame, (address,))
        for tile in selection:
            cx.release(tile)
    cx.release(matched)


def execute_ops(slots, ops, lower=_sensor_contact_match.execute_ops):
    """Lower both selectors, the shared gather operations and contact matching."""
    def selection(slots, ops):
        maxforce.execute_ops(slots, ops, lower)

    _contact_nearest_readout.execute_ops(slots, ops, selection)
