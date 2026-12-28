"""Explicit impulse exchange between MPM grid nodes and bound FEM triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_fem_coupling",
    summary="One grid and triangle impulse exchange followed by particle velocity transfer and advection.",
    reference=("MpmFemCoupling", "mpm_fem_coupling"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    # Its kernel passes the simulator tests in the NKI simulator and on a NeuronCore (tests/chip/coupling/
    # test_mpm_fem_coupling.py), but the kernel is ports only (no device entry for ns.ops.run), so the coupling
    # topic runs the term on cpu only and refuses it on the simulator (solver._REFERENCE_ONLY): reference.
    status="reference",
    internal=False,
)
