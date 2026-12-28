"""XPBD sweeps over distance, angle and area constraints in a scheduled order of family groups."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_mixed_schedule",
    summary="Resident XPBD sweeps with per-environment ordered groups of family IDs, averaged per node in a group.",
    reference=("ScheduleFamily", "MixedScheduleStep", "pbd_mixed_schedule"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
