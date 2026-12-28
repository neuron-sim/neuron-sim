"""Batched rack and pinion projection with two unilateral flanks."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_rack_joint",
    summary="Batched rack and pinion projection with two unilateral flanks.",
    reference=("RackJointResult", "run"),
    kernel=("build", "BINDING", "RackJointResult", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
