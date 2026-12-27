"""First Newton direction for unilateral limits, after choosing the lower-cost start."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="newton_initial_limit_direction",
    summary="First Newton direction for unilateral limit rows from the lower-cost of the warm and smooth starts.",
    reference=("InitialLimitDirection", "newton_initial_limit_direction"),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
