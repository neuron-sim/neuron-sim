"""Cylindrical projection on independent pairs of maximal bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_cylindrical",
    summary="Coupled cylindrical joint projection and maximal-coordinate pose step.",
    reference=("CylindricalResult", "run"),
    kernel=("build", "BINDING", "CylindricalResult", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
