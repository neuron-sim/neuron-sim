"""Newton direction and its row projection for equality rows and one elliptic contact."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="newton_eq_cone_direction",
    summary="Newton direction and its row rates for equality rows with a single elliptic contact block.",
    reference=("eq_cone_direction",),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
