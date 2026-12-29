"""Bounded axial creep of PBD edges under prescribed stress, followed by a compliant step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_axial_creep",
    summary="One axial creep update of permanent edge lengths followed by ordered XPBD projections.",
    reference=("AxialCreepStep", "pbd_axial_creep"),
    kernel=("build", "BINDING", "AxialCreepHistory", "AxialCreepStep", "emit", "bind", "unpack", "pbd_axial_creep"),
    static=("AxialCreepHistory",),
    host=(),
    device_entry="pbd_axial_creep",
    status="chip",
    internal=False,
)
