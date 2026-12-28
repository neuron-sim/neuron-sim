"""Ordered maximal-coordinate joint sweeps followed by a single pose update."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_mixed_joint_step",
    summary="Free motion, ordered maximal-coordinate joint sweeps and a single pose update.",
    reference=("Joint", "MixedJointStepResult", "run"),
    kernel=("build", "BINDING", "POSE", "MixedJointStepResult", "emit", "build_pose", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
