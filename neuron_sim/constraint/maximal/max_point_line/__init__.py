"""Two transverse constraints between a body-fixed line and a moving point."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="max_point_line",
    summary="Two transverse constraints between a body-fixed line and a moving point.",
    reference=("PointLineResult", "run"),
    kernel=("build", "PointLineResult", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
