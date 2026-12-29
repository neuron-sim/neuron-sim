"""Simultaneous material transport followed by warm-started XPBD distances."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_mass_transfer",
    summary="Simultaneous mass transfer between particles followed by warm-started XPBD distance projection.",
    reference=("MassTransferStep", "pbd_mass_transfer"),
    kernel=("build", "Model", "TransferHistory", "MassTransferStep", "BINDING", "emit", "prepare", "unpack",
            "pbd_mass_transfer"),
    static=("TransferHistory",),
    host=(),
    device_entry="pbd_mass_transfer",
    status="chip",
    internal=False,
)
