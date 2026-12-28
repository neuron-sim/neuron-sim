"""Torque-limited differential coupling of three maximal-coordinate shafts."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_differential",
    summary="One torque-limited differential row on three maximal-coordinate shafts.",
    reference=("DifferentialResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
