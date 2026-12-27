"""Capsule-capsule contact candidates from two segment witnesses per static pair."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_capsule_capsule",
    summary="Two segment-witness capsule-capsule candidates per pair, compacted into the contact buffer.",
    reference=("candidates", "run"),
    kernel=("build", "prepare_constants", "emit", "execute_ops", "sbuf_bytes"),
    static=("STAGES", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
