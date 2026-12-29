"""Collapse independent internal nodes of batched open chains."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_chain_collapse",
    summary="Removal of requested internal chain nodes with mass and momentum transfer, then compliant projection.",
    reference=("CollapseStep", "pbd_chain_collapse"),
    kernel=("build", "Model", "ChainState", "CollapseStep", "BINDING", "emit", "prepare", "unpack",
            "pbd_chain_collapse"),
    static=("ChainState",),
    host=(),
    device_entry="pbd_chain_collapse",
    status="chip",
    internal=False,
)
