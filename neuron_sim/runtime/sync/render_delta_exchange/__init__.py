"""Lossless device exchange of fixed-layout, external-slot-ordered snapshots."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_delta_exchange",
    summary="Lossless device exchange of fixed-layout, external-slot-ordered snapshots.",
    reference=("Snapshot", "Record", "Move", "Update", "Delta", "snapshot", "render_delta_exchange", "replay"),
    kernel=("build", "BINDING", "ExchangeSpec", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)
