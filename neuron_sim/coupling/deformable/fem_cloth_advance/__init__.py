"""Advance one domain of a combined FEM and cloth simulation through its local ports."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_cloth_advance",
    summary="Advance one domain of a combined FEM and cloth simulation through its local ports.",
    reference=("BINDING", "run"),
    kernel=("build", "BINDING"),
    static=(),
    host=(),
    device_entry=None,
    # It builds no kernel of its own: the cloth ports run the leaf of cloth_step_entry, the FEM ports the leaf of
    # fem_step_entry (both "chip"). Its simulator test passes on a NeuronCore too, but the fem-cloth link refuses
    # device "trainium" at attach (step_fem_cloth.declare), so its only public reach is cpu and the simulator.
    status="simulator",
    internal=False,
    pattern="segment",
)
