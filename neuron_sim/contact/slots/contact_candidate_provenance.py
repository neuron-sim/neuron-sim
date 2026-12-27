"""Static narrow-phase origins and an audit of an existing assembly result."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import ContactLayout, make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params

OPERATOR = Operator(
    name="contact_candidate_provenance",
    summary="Trace each compacted contact slot back to its narrow-phase candidate and check the compaction.",
    reference=(),
    kernel=(),
    static=(),
    host=("UNAVAILABLE", "TRUNCATED", "Source", "Trace", "Provenance", "build"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)

UNAVAILABLE = -1
TRUNCATED = -2


@dataclass(frozen=True, slots=True)
class Source:
    candidate: int
    family: str
    family_local: int
    pair: int
    pair_local: int
    geom: tuple[int, int]
    dim: int


@dataclass(frozen=True)
class Trace:
    """[env][contact slot] -> source or None; [env, candidate] -> slot or negative state."""

    contacts: tuple[tuple[Source | None, ...], ...]
    candidate_slot: np.ndarray


@dataclass(frozen=True)
class Provenance:
    layout: ContactLayout
    sources: tuple[Source, ...]
    includemargin: np.ndarray

    def recover(self, before, after) -> Trace:
        """Audit one invocation from its candidate snapshot and compacted Data, without ranking inputs."""
        layout = self.layout
        nenv = before.nenv
        inputs = (nenv, layout.ncand)
        outputs = (nenv, layout.ncon_max)
        ids = after.contact_cand
        if (after.nenv != nenv or ids.shape != outputs or ids.dtype.kind != 'i' or after.ncon.shape != (nenv,)
                or after.ncon.dtype.kind not in 'iu' or before.cand_dist.shape != inputs
                or before.pair_hit.shape != (nenv, layout.npair)):
            raise ValueError('invalid candidate or contact axes or index dtype')
        hits = before.pair_hit
        if hits.dtype.kind not in 'biu' or np.any((hits != 0) & (hits != 1)):
            raise ValueError('pair_hit must contain bits')
        if np.any((ids < -1) | (ids >= layout.ncand)):
            raise ValueError('contact_cand outside candidate layout')
        active = ids >= 0
        if not np.array_equal(active.sum(axis=1), after.ncon):
            raise ValueError('ncon disagrees with active slots')

        owners = np.fromiter((source.pair for source in self.sources), dtype=np.intp)
        valid = (before.cand_dist < self.includemargin) & hits.astype(bool, copy=False)[:, owners]
        env, slot = np.nonzero(active)
        chosen = ids[env, slot]
        if not valid[env, chosen].all():
            raise ValueError('unavailable candidate')
        inverse = np.full(inputs, UNAVAILABLE, np.int32)
        inverse[valid] = TRUNCATED
        inverse[env, chosen] = slot
        if not np.array_equal(inverse[env, chosen], slot):
            raise ValueError('duplicate candidate in one environment')

        dims = layout.pair_dim[owners]
        if not np.array_equal(dims[chosen], layout.contact_dim[slot]):
            raise ValueError('candidate in wrong condim group')
        depths = np.full(outputs, np.inf, before.cand_dist.dtype)
        depths[env, slot] = before.cand_dist[env, chosen]
        for dim in np.unique(dims):
            slots = np.flatnonzero(layout.contact_dim == dim)
            fixed = layout.uncapped_candidates.get(dim)
            if fixed is not None:
                if not np.array_equal(ids[:, slots], np.where(valid[:, fixed], fixed, -1)):
                    raise ValueError('incorrect fixed slot')
            elif len(slots):
                count = np.minimum(valid[:, dims == dim].sum(axis=1), len(slots))
                if not np.array_equal(active[:, slots], np.arange(len(slots)) < count[:, None]):
                    raise ValueError('incorrect capped occupancy')
                ranked = depths[:, slots]
                dropped = (inverse == TRUNCATED) & (dims == dim)
                if (np.any(ranked[:, 1:] < ranked[:, :-1])
                        or np.any(dropped & (before.cand_dist < ranked[:, -1:]))):
                    raise ValueError('inconsistent compacted depth')

        for name, tail in (('dist', ()), ('pos', (3,)), ('frame', (3, 3))):
            original = getattr(before, 'cand_' + name)
            record = getattr(after, 'contact_' + name)
            if (original.shape != inputs + tail or record.shape != outputs + tail
                    or not np.array_equal(record[env, slot], original[env, chosen])):
                raise ValueError(f'contact_{name} disagrees with source')
        for name, values in (('geom', layout.pair_geom), ('dim', layout.pair_dim)):
            record = getattr(after, 'contact_' + name)
            if (record.shape != outputs + values.shape[1:]
                    or not np.array_equal(record[env, slot], values[owners[chosen]])):
                raise ValueError(f'contact_{name} disagrees with source')
        inverse.flags.writeable = False
        contacts = tuple(tuple(self.sources[index] if index >= 0 else None for index in row) for row in ids)
        return Trace(contacts, inverse)


def build(model) -> Provenance:
    """Use the effective assembly model (including its precision) and its actual pair windows."""
    layout = make_contact_layout(model)
    sources = [None] * layout.ncand
    for entries in layout.candidates.values():
        for pair, start, width in entries:
            family = layout.families[layout.pair_family[pair]]
            geom = tuple(map(int, layout.pair_geom[pair]))
            for local in range(width):
                index = start + local
                sources[index] = Source(index, family.name, index - family.slots.start, pair, local,
                                        geom, int(layout.pair_dim[pair]))
    return Provenance(layout, tuple(sources), make_contact_params(model).includemargin)
