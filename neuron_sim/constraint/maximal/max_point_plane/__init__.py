"""One bilateral point-on-plane row per maximal-coordinate pair."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="max_point_plane",
    summary="One bilateral point-on-plane row per maximal-coordinate pair.",
    reference=("PointPlaneResult", "run"),
    kernel=("build", "BINDING", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
