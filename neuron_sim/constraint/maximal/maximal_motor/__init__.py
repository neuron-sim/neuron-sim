"""One projected velocity-motor update per maximal-coordinate pair."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_motor",
    summary="One projected velocity-motor update per maximal-coordinate pair.",
    reference=("MotorResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
