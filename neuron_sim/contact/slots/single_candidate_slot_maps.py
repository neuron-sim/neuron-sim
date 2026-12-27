"""Map a valid packed prefix of unique contacts in one static condim group."""

import nki.language as nl

from neuron_sim.contact.slots.sensor_contact_match.kernel import _slot_row
from neuron_sim.contact.slots.sensor_contact_match.kernel import execute_ops as execute_ops
from neuron_sim.contact.slots.single_pair_candidate_lookup import _entries
from neuron_sim.contact.slots.uncapped_contact_slot_indices import slot_index
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="single_candidate_slot_maps",
    summary="Map packed contact records to fixed slots and back for one uncapped condim group.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
    pattern="emitter",
)


def emit(cx, layout, dim, contact_geom, ncon):
    """Borrow int32 [R,2], [1,1]; return owned int32 [1,R], [1,ncon_max]."""
    records, width = contact_geom.shape
    if (width != 2 or ncon.shape != (1, 1)
            or any(cx.dtypes[tile.slot] != nl.int32 for tile in (contact_geom, ncon))):
        raise ValueError('expected int32 geometry pairs [R,2] and contact count [1,1]')
    entries = [(first, second, position) for first, second, group, position in _entries(layout) if group == dim]
    if len(entries) != sum(group == dim for _, _, group in layout.candidates):
        raise ValueError('expected an uncapped group of unique single-candidate pairs')
    forward = cx.temp(1, records, nl.int32)
    inverse = cx.temp(1, layout.ncon_max, nl.int32)
    for table in (forward, inverse):
        if table.shape[1]:
            cx.issue('fill', table, table, -1)
    if not records or not entries:
        return forward, inverse

    active, ordinal = (cx.temp(1, records) for _ in range(2))
    for record in range(records):
        cx.issue('ge', active.cols(record), ncon, record + 1)
        cx.issue('fill', ordinal.cols(record), ordinal.cols(record), record + 1)

    start = int(layout.contact_dim.searchsorted(dim))
    for first, second, position in entries:
        slot = slot_index(start, position)
        left, right = contact_geom.cols(0), contact_geom.cols(1)
        match, swapped = _slot_row(cx, left, first), _slot_row(cx, left, second)
        for mask, endpoint in ((match, second), (swapped, first)):
            other = _slot_row(cx, right, endpoint)
            cx.issue('mul', mask, mask, other)
            cx.release(other)
        cx.issue('copy_if', match, swapped, swapped)
        cx.release(swapped)
        cx.issue('mul', match, match, active)
        value = cx.temp(1, records, nl.int32)
        cx.issue('fill', value, value, slot)
        cx.issue('copy_if', forward, value, match)
        cx.release(value)

        cx.issue('mul', match, match, ordinal)
        dest = inverse.cols(slot)
        cx.issue('sum_cols', dest, match)
        cx.issue('offset', dest, dest, -1)
        cx.release(match)
    cx.release(ordinal)
    cx.release(active)
    return forward, inverse
