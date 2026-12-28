"""Unilateral swing cone and twist interval for a maximal-coordinate pair."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_swing_twist_limits",
    summary="Swing cone and twist interval sweeps for independent maximal-coordinate pairs.",
    reference=("SwingTwistResult", "solve"),
    kernel=("build", "BINDING", "SwingTwistResult", "emit", "solve"),
    static=(),
    host=(),
    device_entry="solve",
    status="chip",
    internal=False,
    reference_entry="solve",
)
