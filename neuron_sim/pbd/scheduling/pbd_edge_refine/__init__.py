"""Atomic, fixed-capacity chain refinement and one warm-started XPBD step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_edge_refine",
    summary="Atomic per-lane chain edits followed by one slot-ordered XPBD sweep.",
    reference=("RefineStep", "pbd_edge_refine"),
    kernel=("build", "BINDING", "Model", "EdgeHistory", "RefineStep", "emit", "prepare", "unpack",
            "pbd_edge_refine"),
    static=("Chain", "Refinement"),
    host=(),
    device_entry="pbd_edge_refine",
    status="chip",
    internal=False,
)
