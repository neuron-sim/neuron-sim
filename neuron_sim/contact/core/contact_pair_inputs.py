"""Model-only gather indices for resident narrowphase inputs."""

from dataclasses import dataclass
from types import MappingProxyType

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.types import GeomType
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_pair_inputs",
    summary="Model-only gather rows of geometry, pair and slot indices for each narrowphase family.",
    reference=(),
    kernel=(),
    static=(),
    host=("GeomInput", "PairInput", "make_contact_pair_inputs"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True, slots=True)
class GeomInput:
    """geom indexes both pose and geom_* parameters; geom_dataid selects the typed asset."""

    geom: int
    geom_type: GeomType
    geom_dataid: int


@dataclass(frozen=True, slots=True)
class PairInput:
    """first/second follow broadphase_geom columns, already in narrowphase order.

    pair_hit indexes the device mask for every environment. pair_id selects
    explicit pair_* parameters (-1 for geom mixing). flipped compares against
    model pair order, or increasing geom ID for ordinary pairs. slots indexes
    the existing candidate and expanded contact parameter tables.
    """

    first: GeomInput
    second: GeomInput
    pair_hit: int
    pair_id: int
    flipped: bool
    slots: slice


def _build(model):
    layout = make_contact_layout(model)
    spans = {pair: slice(start, start + width) for entries in layout.candidates.values()
             for pair, start, width in entries}
    geoms = {geom: GeomInput(geom, GeomType(model.geom_type[geom]), int(model.geom_dataid[geom]))
             for geom in set(map(int, layout.pair_geom.flat))}

    def row(pair):
        first, second = map(int, layout.pair_geom[pair])
        pair_id = int(layout.pair_id[pair])
        flipped = first != int(model.pair_geom1[pair_id]) if pair_id >= 0 else first > second
        return PairInput(geoms[first], geoms[second], pair, pair_id, flipped, spans[pair])

    return MappingProxyType({family.name: tuple(row(pair) for pair in range(family.pairs.start, family.pairs.stop))
                             for family in layout.families})


def make_contact_pair_inputs(model) -> MappingProxyType[str, tuple[PairInput, ...]]:
    """Return immutable [family name][local pair] rows for the model's nonempty families."""
    return model.cache(('contact', 'pair_inputs'), lambda: _build(model))
