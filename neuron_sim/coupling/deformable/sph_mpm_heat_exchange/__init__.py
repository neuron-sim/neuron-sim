"""Conservative heat exchange between SPH particles and MPM grid nodes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_mpm_heat_exchange",
    summary="Exchange heat between SPH particles and MPM grid nodes on a runtime stencil with capped exposure.",
    reference=("HeatExchange", "sph_mpm_heat_exchange"),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    # Its kernel passes the simulator tests in the NKI simulator and on a NeuronCore (tests/chip/coupling/
    # test_sph_mpm_heat_exchange.py), but the kernel is ports only (no device entry for ns.ops.run), so the coupling
    # topic runs the term on cpu only and refuses it on the simulator (solver._REFERENCE_ONLY): reference.
    status="reference",
    internal=False,
)
