"""Explicit impulse exchange between MPM grid nodes and bound FEM triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_fem_coupling",
    summary="One grid and triangle impulse exchange followed by particle velocity transfer and advection.",
    reference=("MpmFemCoupling", "mpm_fem_coupling"),
    kernel=("build", "BINDING", "emit", "mpm_fem_coupling"),
    static=(),
    host=(),
    device_entry="mpm_fem_coupling",
    status="chip",
    internal=False,
)
