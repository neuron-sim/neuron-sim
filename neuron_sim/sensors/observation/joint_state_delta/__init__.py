"""Joint position differences, velocities and replayed positions between two state frames."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="joint_state_delta",
    summary="Difference two joint position frames into generalized deltas, velocities and replayed positions.",
    reference=("joint_state_delta",),
    kernel=("build", "BINDING", "bind", "emit", "joint_state_delta"),
    static=(),
    host=(),
    device_entry="joint_state_delta",
    status="chip",
    internal=False,
)
