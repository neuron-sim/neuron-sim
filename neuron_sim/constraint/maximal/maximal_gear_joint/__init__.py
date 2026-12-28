"""Bilateral gear coupling between two maximal-coordinate joints."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_gear_joint",
    summary="One bilateral gear constraint between two maximal-coordinate joints.",
    reference=("GearJointResult", "run"),
    kernel=("build", "BINDING", "GearJointResult", "GearModel", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
