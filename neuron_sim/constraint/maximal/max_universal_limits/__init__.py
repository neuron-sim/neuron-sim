"""Universal joint step with two bounded material angles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="max_universal_limits",
    summary="Universal joint step with two bounded material angles.",
    reference=("UniversalLimitsResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
