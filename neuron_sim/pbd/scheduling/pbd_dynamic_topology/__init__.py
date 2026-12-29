"""Batched distance topology rebuild and warm-started compliant projection."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_dynamic_topology",
    summary="Resident dynamic PBD frame with runtime slots, ordered keys and history.",
    reference=("DynamicTopologyStep", "pbd_dynamic_topology"),
    kernel=("build", "BINDING", "Model", "EdgeHistory", "DynamicTopologyStep", "emit", "bind", "unpack",
            "pbd_dynamic_topology"),
    static=("EdgeHistory",),
    host=(),
    device_entry="pbd_dynamic_topology",
    status="chip",
    internal=False,
)
