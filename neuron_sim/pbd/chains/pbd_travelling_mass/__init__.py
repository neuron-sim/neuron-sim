"""Moving point loads on a shared open particle polyline."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_travelling_mass",
    summary="Point loads travel by arc length along a shared polyline, transfer mass and momentum, then hard distances.",
    reference=("TravellingMassStep", "pbd_travelling_mass"),
    kernel=("build", "Model", "LoadHistory", "TravellingMassStep", "BINDING", "emit", "bind", "unpack",
            "pbd_travelling_mass"),
    static=("LoadHistory",),
    host=(),
    device_entry="pbd_travelling_mass",
    status="chip",
    internal=False,
)
