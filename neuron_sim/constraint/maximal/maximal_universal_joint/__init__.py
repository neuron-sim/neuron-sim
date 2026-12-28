"""Four-row maximal-coordinate universal joint projection."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_universal_joint",
    summary="Four-row maximal-coordinate universal joint projection.",
    reference=("UniversalJointResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
