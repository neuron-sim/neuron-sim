"""Environment cloning: copy or reset Data rows from source to destination environments."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="environment_clone",
    summary="Clone environment rows into distinct destinations, inheriting or resetting named fields.",
    reference=("CloneResult", "environment_clone"),
    kernel=("build", "CloneResult", "BINDING", "emit", "environment_clone"),
    static=(),
    host=(),
    device_entry="environment_clone",
    status="chip",
    internal=False,
    standalone=True,
)
