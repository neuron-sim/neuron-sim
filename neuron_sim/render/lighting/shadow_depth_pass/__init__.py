"""Light-space depth rasterization for shadow_filter."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="shadow_depth_pass",
    summary="Two-sided homogeneous shadow rasterization on environment partitions.",
    reference=("ShadowDepth", "shadow_depth_pass"),
    kernel=("build", "BINDING", "TILE", "ShadowDepth", "emit", "ShadowKernel", "BAND_READS", "centers"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
