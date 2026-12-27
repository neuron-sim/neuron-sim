"""Write force-only CONTACT net readings into the caller's resident sensordata."""

from neuron_sim.sensors.contact import contact_sensor_oriented_net as _contact_sensor_oriented_net
from neuron_sim.sensors.core.sensor import kernel as _sensor
from neuron_sim.sensors.contact.contact_sensor_oriented_net import execute_ops
from neuron_sim.types import SensorType
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_net_force_write",
    summary="Write force-only net contact readings into resident sensor data.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

__all__ = ('emit', 'execute_ops')


def emit(cx, sensors, contact_geom, selected, contact_frame, contact_force, geom_source=None):
    """Borrow matched slots and a CONTACT net-force layout; update its addresses in place.

    ``geom_source`` (the model's table on decomposed meshes, else ``None``) goes to the direction bits.
    """
    if any(sensors.sensor_type != SensorType.CONTACT) or any(sensors.sensor_dim != 3):
        raise ValueError('expected three force components per CONTACT sensor')
    net = _contact_sensor_oriented_net.emit(cx, sensors, contact_geom, selected, contact_frame, contact_force,
                                            geom_source=geom_source)
    packed = cx.temp(len(sensors.address), 1)
    for sensor in range(net.shape[0]):
        row = net.rows(sensor, 1)
        for axis in range(3):
            cx.issue('copy', packed.rows(3 * sensor + axis, 1), row.cols(axis))
    cx.release(net)
    _sensor.emit_put(cx, sensors, packed)
    cx.release(packed)
