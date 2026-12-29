"""Identity-based cloth batch snapshots with transactional restore and history loads."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_batch_state",
    summary="Identity-based cloth batch snapshots with transactional restore and history loads.",
    reference=("ClothBinding", "ClothBatch", "bind", "create", "restore", "loads"),
    kernel=("build", "BINDING", "Bound", "Table", "emit", "prepare", "restore", "build_loads", "loads"),
    static=(),
    host=(),
    device_entry="restore",
    status="chip",
    internal=False,
    reference_entry="restore",
    entries=(("loads", "loads", "Advance crease and seam histories of a validated batch by one frame."),),
)
