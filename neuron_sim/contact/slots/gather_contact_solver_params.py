"""Restore both resident solver fields in current-frame C record order."""

import nki.language as nl

from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.contact.core.contact_gather_geometry import execute_ops as execute_ops
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="gather_contact_solver_params",
    summary="Gather fixed-slot contact solref and solimp into this frame's compact C record order with a count.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, record_to_slot, contact_solref, contact_solimp):
    """Borrow [1,R], [S,2], [S,5]; return owned count and two zero-tailed dense fields."""
    slots = contact_solref.shape[0]
    if (record_to_slot.shape[0] != 1 or cx.dtypes[record_to_slot.slot] != nl.int32
            or contact_solref.shape != (slots, 2) or contact_solimp.shape != (slots, 5)
            or any(cx.dtypes[field.slot] != nl.float32 for field in (contact_solref, contact_solimp))):
        raise ValueError('expected int32 [1,R] inverse and float32 [S,2], [S,5] slot fields')

    records = record_to_slot.shape[1]
    capacity = min(records, slots)
    count = cx.temp(1, 1, nl.int32)
    cx.issue('fill', count, count, 0)
    if not capacity:
        return count, cx.temp(0, 2), cx.temp(0, 5)

    index, ordinal, match = (cx.temp(capacity, 1, nl.int32) for _ in range(3))
    cx.issue('fill', index, index, -1)
    for row in range(capacity):
        rank = ordinal.rows(row, 1)
        cx.issue('fill', rank, rank, row)
    keep = cx.temp(1, 1, nl.int32)
    for row in range(records):
        slot = record_to_slot.cols(row)
        cx.ops.append(('rank_matches', match.ref(), count.ref(), ordinal.ref()))
        cx.ops.append(('place_slot', index.ref(), slot.ref(), match.ref()))
        cx.instructions['Vector'] += 2
        cx.issue('ge', keep, slot, 0)
        cx.issue('add', count, count, keep)
    cx.release(keep)
    cx.release(ordinal)
    cx.issue('ge', match, index, 0)
    solref, solimp = gather.emit(cx, match, index, contact_solref, contact_solimp)
    cx.release(match)
    cx.release(index)
    return count, solref, solimp
