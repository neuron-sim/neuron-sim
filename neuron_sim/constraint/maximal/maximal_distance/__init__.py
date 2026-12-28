"""Distance links between static endpoint pairs of maximal-coordinate bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_distance",
    summary="Implicit distance springs on a batch of maximal-coordinate body graphs.",
    reference=("DistanceResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
