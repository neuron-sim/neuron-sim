"""Write two force/normal/tangent records for one resident contact."""

from neuron_sim.sensors.contact.contact_sensor_flip import kernel as _contact_sensor_flip
from neuron_sim.sensors.contact import selected_contact_force_reading as _selected_contact_force_reading
from neuron_sim.contact.slots.sensor_contact_match import kernel as _sensor_contact_match
from neuron_sim.contact.slots.sensor_contact_match.kernel import execute_ops
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="opposite_contact_readings",
    summary="Write two force, normal and tangent contact sensor records for one resident contact.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

__all__ = ('emit', 'execute_ops')


def emit(cx, sensors, contact_geom, valid, force, axes, geom_source=None):
    """Borrow one geometry pair, validity bit, local force and two frame axes; update sensordata in place.

    ``geom_source`` (the model's table on decomposed meshes, else ``None``) goes to matching and direction.
    """
    if contact_geom.shape != (1, 2) or tuple(sensors.sensor_dim) != (9, 9):
        raise ValueError('expected one contact and two nine-component sensors')
    matched = _sensor_contact_match.emit(cx, sensors, contact_geom, valid, geom_source=geom_source)
    reverse = _contact_sensor_flip.emit(cx, sensors, contact_geom, matched, geom_source=geom_source)
    for index, address in enumerate(sensors.sensor_adr):
        _selected_contact_force_reading.emit(cx, force, axes, matched.rows(index, 1), reverse.rows(index, 1),
                                            int(address))
    cx.release(reverse)
    cx.release(matched)
