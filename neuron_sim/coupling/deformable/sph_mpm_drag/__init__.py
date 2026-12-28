"""Conservative SPH-MPM drag on a supplied particle-to-grid stencil."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_mpm_drag",
    summary="Exchange momentum between SPH particles and MPM grid node-phases with a capped drag impulse.",
    reference=("Drag", "sph_mpm_drag"),
    kernel=("build", "BINDING", "execute_ops", "emit", "sph_mpm_drag"),
    static=(),
    host=(),
    device_entry="sph_mpm_drag",
    status="chip",
    internal=False,
)
