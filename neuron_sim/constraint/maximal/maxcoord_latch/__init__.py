"""Switchable fixed-frame projection, without pose integration or warm starting."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maxcoord_latch",
    summary="Switchable fixed-frame projection, without pose integration or warm starting.",
    reference=("LatchResult", "run"),
    kernel=("build", "execute_ops", "emit"),
    static=("STAGES", "CAPACITY", "NBODY", "NROW", "HISTORY", "BINDING", "FIELDS"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
