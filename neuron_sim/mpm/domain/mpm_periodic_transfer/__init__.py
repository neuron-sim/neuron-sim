"""Quadratic APIC transfer with independently periodic grid axes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_periodic_transfer",
    summary="One resident quadratic APIC step with periodic image reduction and crossing counts.",
    reference=("Transfer", "run"),
    kernel=("build", "BINDING", "ParticleData", "Transfer", "Grid", "emit", "execute_ops", "pack", "unpack",
            "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
