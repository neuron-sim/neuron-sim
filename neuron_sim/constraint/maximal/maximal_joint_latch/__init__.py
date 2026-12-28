"""Bilateral latch on the free axis of a maximal-coordinate hinge or slide."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_joint_latch",
    summary="Bilateral latch on the free axis of a maximal-coordinate hinge or slide.",
    reference=("JointLatchResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
