"""Scatter ordered legacy CCD cylinder records without compacting trial slots."""

from operator import index

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _masked_write

OPERATOR = Operator(
    name="cylinder_fifth_slot",
    summary="Write five ordered cylinder candidate records into their resident slots in place.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, cand_dist, cand_pos, cand_frame, interval, valid, dist, pos, frame, *, includemargin=0.):
    """Update five resident slots in place. Input tiles must not alias the tables.

    Local rows are the primary and four ordered trials, including invalid rows.
    Frames are row-major; valid is a per-environment column of 0/1 flags.
    """
    start, width = map(index, interval)
    capacity = cand_dist.shape[0]
    if width != 5 or not 0 <= start <= capacity - width:
        raise ValueError('expected a five-slot interval inside the candidate table')
    fields = ((cand_dist, dist, 1, max(CONTACT_INACTIVE_DIST, includemargin)),
              (cand_pos, pos, 3, 0.), (cand_frame, frame, 9, 0.))
    if valid.shape != (width, 1) or any(table.shape != (capacity, cols) or record.shape != (width, cols)
                                        for table, record, cols, _ in fields):
        raise ValueError('unexpected candidate table or record shape')
    for table, record, _, inactive in fields:
        _masked_write(cx, table.rows(start, width), record, valid, inactive)
