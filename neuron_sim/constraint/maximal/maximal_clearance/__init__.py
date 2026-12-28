"""Runtime distance stops between two world-space rigid body anchors."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_clearance",
    summary="Two unilateral implicit stops on the distance between rigid body anchors.",
    reference=("ClearanceResult", "run"),
    kernel=("build", "ClearanceResult", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
