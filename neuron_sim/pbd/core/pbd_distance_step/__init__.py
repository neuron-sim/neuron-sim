"""Batched PBD distance step with simultaneous constraint updates."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_distance_step",
    summary="One PBD step of prediction, Jacobi distance projections scaled per row by their nodes' row counts, and velocity recovery.",
    reference=("DistanceStep", "pbd_distance_step"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
