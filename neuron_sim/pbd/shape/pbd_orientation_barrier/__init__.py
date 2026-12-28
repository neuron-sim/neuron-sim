"""Unilateral XPBD lower bound on signed tetrahedral volume ratios."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_orientation_barrier",
    summary="Resident unilateral tetrahedron projections with per-node averaged Jacobi corrections.",
    reference=("OrientationBarrierStep", "pbd_orientation_barrier"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
