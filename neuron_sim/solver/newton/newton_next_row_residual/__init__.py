"""Rebuild the next Newton round's row residual from the accepted acceleration record."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="newton_next_row_residual",
    summary="Next Newton round row residual from the accepted acceleration record.",
    reference=("newton_next_row_residual",),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
