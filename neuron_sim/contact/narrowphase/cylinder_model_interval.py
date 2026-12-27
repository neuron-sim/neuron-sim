"""Build-time candidate intervals, keyed by global cylinder pair index."""

from typing import NamedTuple

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import make_contact_layout

OPERATOR = Operator(
    name="cylinder_model_interval",
    summary="Candidate slot intervals of every cylinder pair in a model, keyed by pair index.",
    reference=(),
    kernel=("build", "Interval"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


class Interval(NamedTuple):
    start: int
    width: int
    next_start: int


def build(model):
    """Bind only this model's cylinder pairs; the final successor is ncand."""
    layout = make_contact_layout(model)
    slots = {pair: (start, width) for entries in layout.candidates.values() for pair, start, width in entries}
    return {
        pair: Interval(*slots[pair], slots[pair + 1][0] if pair + 1 < layout.npair else layout.ncand)
        for family in layout.families if family.name == 'cylinder_cylinder'
        for pair in range(family.pairs.start, family.pairs.stop)
    }
