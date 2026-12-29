"""One XPBD distance step that warm-starts from the preceding step's history."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_frame_history",
    summary="One resident prediction, history transfer, ordered XPBD solve and commit.",
    reference=("FrameStep", "pbd_frame_history"),
    kernel=("build", "BINDING", "FrameHistory", "FrameStep", "emit", "pbd_frame_history"),
    static=("FrameHistory",),
    host=(),
    device_entry="pbd_frame_history",
    status="chip",
    internal=False,
)
