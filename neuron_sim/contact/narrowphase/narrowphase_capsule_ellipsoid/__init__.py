"""Capsule–ellipsoid contact candidates, one slot per pair, without compacting contacts."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_capsule_ellipsoid",
    summary="Capsule-ellipsoid contact candidates, one slot per pair, through the shared candidate emitter.",
    reference=("candidates", "run"),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
