"""Batched five-row screw projection in maximal coordinates."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_screw",
    summary="One maximal-coordinate screw pair per lane, with signed lead per turn.",
    reference=("ScrewResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
