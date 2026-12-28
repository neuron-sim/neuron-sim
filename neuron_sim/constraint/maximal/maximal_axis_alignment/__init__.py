"""Two-body angular projection on independent maximal-coordinate pairs."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_axis_alignment",
    summary="Two-row compliant alignment of directed body axes.",
    reference=("AxisAlignmentResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
