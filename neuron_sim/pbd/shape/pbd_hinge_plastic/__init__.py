"""Continuous signed bending with plastic rest angles and compliant projection."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_hinge_plastic",
    summary="Resident Jacobi bending sweeps with continuous angles and plastic memory.",
    reference=("PlasticHingeStep", "pbd_hinge_plastic"),
    kernel=("build", "BINDING", "HingeHistory", "PlasticHingeStep", "emit", "pbd_hinge_plastic"),
    static=("HingeHistory",),
    host=(),
    device_entry="pbd_hinge_plastic",
    status="chip",
    internal=False,
)
