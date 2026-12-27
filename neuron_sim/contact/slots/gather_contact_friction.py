"""Gather fixed-slot friction in compact C contact order."""

import nki.language as nl

from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.contact.core.contact_gather_geometry import execute_ops as execute_ops
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="gather_contact_friction",
    summary="Gather fixed-slot contact friction into this frame's compact C record order with a count.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, contact_friction, record_to_slot):
    """Borrow [S,5] friction and this frame's [1,R] inverse map.

    Return owned [1,1] counts and [min(S,R),5] friction, zero after count.
    Each nonnegative map entry names a distinct live slot in that environment.
    """
    slots, width = contact_friction.shape
    rows, records = record_to_slot.shape
    if (width != 5 or cx.dtypes[contact_friction.slot] != nl.float32 or rows != 1
            or cx.dtypes[record_to_slot.slot] != nl.int32):
        raise ValueError('expected float32 contact_friction[S,5] and int32 record_to_slot[1,R]')
    capacity = min(records, slots)
    count = cx.temp(1, 1, nl.int32)
    cx.issue('fill', count, count, 0)
    if not capacity:
        return count, cx.temp(0, 5)

    index, ordinal, mask = (cx.temp(capacity, 1, nl.int32) for _ in range(3))
    cx.issue('fill', index, index, -1)
    for row in range(capacity):
        rank = ordinal.rows(row, 1)
        cx.issue('fill', rank, rank, row)
    keep = cx.temp(1, 1, nl.int32)
    for record in range(records):
        slot = record_to_slot.cols(record)
        cx.ops.append(('rank_matches', mask.ref(), count.ref(), ordinal.ref()))
        cx.ops.append(('place_slot', index.ref(), slot.ref(), mask.ref()))
        cx.instructions['Vector'] += 2
        cx.issue('ge', keep, slot, 0)
        cx.issue('add', count, count, keep)
    cx.release(keep)
    cx.release(ordinal)

    cx.issue('ge', mask, index, 0)
    dense, = gather.emit(cx, mask, index, contact_friction)
    cx.release(mask)
    cx.release(index)
    return count, dense
