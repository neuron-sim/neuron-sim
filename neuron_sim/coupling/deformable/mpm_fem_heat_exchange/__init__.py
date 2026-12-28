"""Conservative thermal contact between MPM grid nodes and points on FEM triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_fem_heat_exchange",
    summary="One explicit MPM grid and FEM surface heat exchange with static mesh topology.",
    reference=("MpmFemHeatExchange", "mpm_fem_heat_exchange"),
    kernel=("build", "BINDING", "emit", "mpm_fem_heat_exchange"),
    static=(),
    host=(),
    device_entry="mpm_fem_heat_exchange",
    status="chip",
    internal=False,
)
