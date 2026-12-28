"""One maximal-coordinate step with ordered block sweeps and persistent failure clocks."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_breakable_joint",
    summary="Fixed-frame block sweeps with irreversible, per-joint load failure.",
    reference=("BreakState", "BreakableResult", "initial_state", "run"),
    kernel=("build", "BreakState", "BreakableResult", "BINDING", "emit", "initial_state", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
