"""Conservative heat exchange between SPH particles and MPM grid nodes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_mpm_heat_exchange",
    summary="Exchange heat between SPH particles and MPM grid nodes on a runtime stencil with capped exposure.",
    reference=("HeatExchange", "sph_mpm_heat_exchange"),
    kernel=("build", "BINDING", "emit", "execute_ops", "sph_mpm_heat_exchange"),
    static=(),
    host=(),
    device_entry="sph_mpm_heat_exchange",
    status="chip",
    internal=False,
)
