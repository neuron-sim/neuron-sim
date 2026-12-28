"""Conservative thermal contact between MPM grid nodes and points on FEM triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_fem_heat_exchange",
    summary="One explicit MPM grid and FEM surface heat exchange with static mesh topology.",
    reference=("MpmFemHeatExchange", "mpm_fem_heat_exchange"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    # Its kernel passes the simulator tests in the NKI simulator and on a NeuronCore (tests/chip/coupling/
    # test_mpm_fem_heat_exchange.py), but the kernel is ports only (no device entry for ns.ops.run), so the coupling
    # topic runs the term on cpu only and refuses it on the simulator (solver._REFERENCE_ONLY): reference.
    status="reference",
    internal=False,
)
