"""Stage-local contact_cand codes and provenance of already selected contacts."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import ContactLayout, make_contact_layout

OPERATOR = Operator(
    name="contact_candidate_identity",
    summary="Encode stage-local contact candidate codes and resolve selected slots back to their source pairs.",
    reference=(),
    kernel=(),
    static=(),
    host=("Source", "FinalContact", "FinalMap", "CandidateTable", "build"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


def _index(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f'invalid {name}: {value!r}')
    return int(value)


@dataclass(frozen=True, slots=True)
class Source:
    """Pair is a layout row, not the possibly shared implicit pair_id (-1)."""

    stage: str
    family: str
    pair: int
    geom: tuple[int, int]
    local: int


@dataclass(frozen=True, slots=True)
class FinalContact:
    batch: int
    env: int
    slot: int
    cand: int
    geom: tuple[int, int]
    source: Source


@dataclass(frozen=True)
class FinalMap:
    """Immutable snapshot. Supply the current generation even when reusing buffers."""

    stage: str
    batch: int
    rows: tuple[tuple[FinalContact | None, ...], ...]

    def resolve(self, stage, batch, env, slot):
        if stage != self.stage or _index(batch, 'batch') != self.batch:
            raise ValueError('stale stage or batch')
        return self.rows[_index(env, 'env')][_index(slot, 'slot')]

    def verify(self, contact: FinalContact):
        current = self.resolve(contact.source.stage, contact.batch, contact.env, contact.slot)
        if current != contact:
            raise ValueError('final contact source mismatch')


@dataclass(frozen=True, eq=False)
class CandidateTable:
    stage: str
    layout: ContactLayout
    sources: tuple[Source, ...]
    codes: MappingProxyType

    def encode(self, source: Source) -> int:
        """Return the physical contact_cand value within this stage only."""
        _index(source.pair, 'pair')
        _index(source.local, 'local')
        for geom in source.geom:
            _index(geom, 'geom')
        try:
            return self.codes[source]
        except KeyError as error:
            raise ValueError('undeclared candidate source') from error

    def decode(self, cand) -> Source:
        return self.sources[_index(cand, 'cand')]

    def bind(self, batch, contact_cand, contact_geom, *, candidate_valid=None) -> FinalMap:
        """Read final slots in environment order, without ranking or filling holes.

        batch must be a fresh generation per reuse. Only -1 denotes an empty
        slot: its geometry may still contain static contact parameters.
        """
        batch = _index(batch, 'batch')
        cand = np.asarray(contact_cand)
        geom = np.asarray(contact_geom)
        layout = self.layout
        if cand.dtype.kind not in 'iu' or cand.ndim != 2 or cand.shape[1] != layout.ncon_max:
            raise ValueError('invalid contact_cand')
        if geom.dtype.kind not in 'iu' or geom.shape != (*cand.shape, 2):
            raise ValueError('invalid contact_geom')
        if candidate_valid is not None:
            candidate_valid = np.asarray(candidate_valid)
            if candidate_valid.dtype.kind != 'b' or candidate_valid.shape != (len(cand), layout.ncand):
                raise ValueError('invalid candidate_valid')
        rows = []
        for env, indices in enumerate(cand):
            row = [None] * layout.ncon_max
            seen = set()
            for slot, value in enumerate(indices):
                code = int(value)
                if code == -1:
                    continue
                source = self.decode(code)
                if code in seen:
                    raise ValueError('duplicate candidate')
                seen.add(code)
                if candidate_valid is not None and not candidate_valid[env, code]:
                    raise ValueError('inactive candidate')
                dim = layout.contact_dim[slot]
                if layout.pair_dim[source.pair] != dim:
                    raise ValueError('wrong contact dimension')
                fixed = layout.uncapped_candidates.get(dim)
                if fixed is not None and fixed[slot - layout.contact_dim.searchsorted(dim)] != code:
                    raise ValueError('wrong uncapped slot')
                observed = tuple(map(int, geom[env, slot]))
                if observed not in (source.geom, source.geom[::-1]):
                    raise ValueError('wrong geometry pair')
                row[slot] = FinalContact(batch, env, slot, code, observed, source)
            rows.append(tuple(row))
        return FinalMap(self.stage, batch, tuple(rows))


def build(model, stage: str) -> CandidateTable:
    """Use the declared intervals, including unequal widths within one family."""
    if not isinstance(stage, str) or not stage:
        raise ValueError('expected a nonempty stage name')
    layout = make_contact_layout(model)
    sources = [None] * layout.ncand
    for entries in layout.candidates.values():
        for pair, start, width in entries:
            family = layout.families[layout.pair_family[pair]]
            geom = tuple(map(int, layout.pair_geom[pair]))
            for local in range(width):
                sources[start + local] = Source(stage, family.name, pair, geom, local)
    codes = {source: code for code, source in enumerate(sources)}
    if None in codes or len(codes) != layout.ncand:
        raise ValueError('candidate layout is not bijective')
    return CandidateTable(stage, layout, tuple(sources), MappingProxyType(codes))
