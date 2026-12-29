"""Screen-space ambient occlusion for pinhole rasters."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="screen_occlusion",
    summary="Screen-space ambient occlusion from twelve hemisphere probes per receiver with a 3x3 filter.",
    reference=("ScreenOcclusion", "lenses", "screen_occlusion"),
    kernel=("build", "BINDING", "TILE", "Spec", "ScreenOcclusion", "bind", "execute_ops", "emit", "screen_occlusion"),
    static=(),
    host=(),
    device_entry="screen_occlusion",
    status="chip",
    internal=False,
)
