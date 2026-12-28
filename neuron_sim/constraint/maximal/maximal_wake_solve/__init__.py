"""Wake sleeping components before the first ordered maximal-coordinate joint sweep."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_wake_solve",
    summary="Device wake decision, history ownership and ordered maximal-coordinate projection.",
    reference=("History", "WakeSolveResult", "run"),
    kernel=("build", "History", "WakeSolveResult", "emit", "Spec", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
