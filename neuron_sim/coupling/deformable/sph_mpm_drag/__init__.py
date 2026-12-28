"""Conservative SPH-MPM drag on a supplied particle-to-grid stencil."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_mpm_drag",
    summary="Exchange momentum between SPH particles and MPM grid node-phases with a capped drag impulse.",
    reference=("Drag", "sph_mpm_drag"),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    # Its kernel passes the simulator tests in the NKI simulator and on a NeuronCore (tests/chip/coupling/
    # test_sph_mpm_drag.py), but the kernel is ports only (no device entry for ns.ops.run), so the coupling
    # topic runs the term on cpu only and refuses it on the simulator (solver._REFERENCE_ONLY): reference.
    status="reference",
    internal=False,
)
