"""Transfer and replay maximal-coordinate joint impulses between frames."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_joint_warmstart",
    summary="Transfer and replay maximal-coordinate joint impulses between frames.",
    reference=("JointFrame", "JointHistory", "WarmStart", "save_history", "run"),
    kernel=("build", "BINDING", "WarmStart", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
