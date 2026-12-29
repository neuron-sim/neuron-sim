"""Per-edge material switches for one XPBD distance step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_compliance_switch",
    summary="One resident XPBD frame with dynamic material and force-history policies.",
    reference=("pbd_compliance_switch",),
    kernel=("build", "KEEP_FORCE", "RESET", "DISABLE", "BINDING", "Model", "FrameHistory", "FrameStep", "emit",
            "pbd_compliance_switch"),
    static=("KEEP_FORCE", "RESET", "DISABLE"),
    host=(),
    device_entry="pbd_compliance_switch",
    status="chip",
    internal=False,
)
