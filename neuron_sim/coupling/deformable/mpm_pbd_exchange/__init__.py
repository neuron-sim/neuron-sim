"""Velocity-level compliant coupling of an MPM grid and PBD material points."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_pbd_exchange",
    summary="Ordered compliant impulse exchange between a runtime MPM grid stencil and bound PBD particles.",
    reference=("Exchange", "mpm_pbd_exchange"),
    kernel=("build", "BINDING", "ExchangeData", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    # Its kernel passes the simulator tests in the NKI simulator and on a NeuronCore (tests/chip/coupling/
    # test_mpm_pbd_exchange.py), but the kernel is ports only (no device entry for ns.ops.run), so the coupling
    # topic runs the term on cpu only and refuses it on the simulator (solver._REFERENCE_ONLY): reference.
    status="reference",
    internal=False,
)
