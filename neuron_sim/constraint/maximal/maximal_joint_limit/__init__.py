"""Batched unilateral limits on one free maximal-coordinate joint axis."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_joint_limit",
    summary="Batched unilateral limits on one free maximal-coordinate joint axis.",
    reference=("JointLimitResult", "run"),
    kernel=("build", "BINDING", "JointLimitResult", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
