"""Two-sided impulse exchange between a quadratic MPM grid and cloth."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_cloth_exchange",
    summary="Quadratic PIC and ordered two-sided cloth contacts with Coulomb friction.",
    reference=("Exchange", "mpm_cloth_exchange"),
    kernel=("build", "BINDING", "ExchangeData", "Model", "prepare", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="prepared",
    prepare="prepare",
    reference_entry="mpm_cloth_exchange",
)
