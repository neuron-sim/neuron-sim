"""Camera-space triangle and plane coefficients binned into screen tiles ahead of pixel evaluation."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="raster_setup",
    summary="Camera-space triangle and plane coefficients binned into screen tiles ahead of pixel evaluation.",
    reference=("CameraVertices", "BinResult", "transform", "coefficients", "bin", "record_overflow"),
    kernel=("build", "BINDING", "ResidentContext", "resident_slots", "emit_coefficients", "emit_tile",
            "coefficient_probe", "execute_ops", "Segment", "emit", "frame_coordinates", "FrameKernel"),
    static=("CURVED", "RasterTiles", "ray_pitch", "make_raster_tiles", "drawn_primitives"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
