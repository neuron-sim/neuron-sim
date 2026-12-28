"""Conservative heat exchange between SPH particles and a tetrahedral surface."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_fem_heat_exchange",
    summary="Exchange heat between SPH particles and tetrahedral surface samples with capped power.",
    reference=("sph_fem_heat_exchange",),
    kernel=("build", "BINDING", "emit", "prepare"),
    static=(),
    host=(),
    device_entry=None,
    # Its kernel passes the simulator tests in the NKI simulator and on a NeuronCore (tests/chip/coupling/
    # test_sph_fem_heat_exchange.py), but the kernel is ports only (no device entry for ns.ops.run), so the coupling
    # topic runs the term on cpu only and refuses it on the simulator (solver._REFERENCE_ONLY): reference.
    status="reference",
    internal=False,
)
