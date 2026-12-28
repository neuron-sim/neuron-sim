"""Batched maximal-coordinate planar joint velocity projection."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_planar",
    summary="Three coupled planar joint rows, one body pair per environment.",
    reference=("PlanarResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
