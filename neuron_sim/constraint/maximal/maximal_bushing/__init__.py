"""Resident two-body bushing and world-space semi-implicit step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_bushing",
    summary="Six-axis bushings between pairs of maximal-coordinate bodies.",
    reference=("BushingResult", "run"),
    kernel=("build", "BINDING", "BushingResult", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
