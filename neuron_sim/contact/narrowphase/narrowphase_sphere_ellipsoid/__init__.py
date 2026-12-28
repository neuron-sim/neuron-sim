"""Sphere–ellipsoid contact candidates, one slot per pair, scattered into the candidate tiles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_sphere_ellipsoid",
    summary="Sphere-ellipsoid contact candidates, one slot per pair, scattered into the candidate tiles.",
    reference=("run", "candidates"),
    kernel=("build", "emit", "execute_ops", "sbuf_bytes"),
    static=("BINDING",),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
