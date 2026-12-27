# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0).
# Changes: batched NumPy, static condim groups.
"""NKI force-only REDUCE_NONE writeback, decoding raw rows after source selection."""

import nki.language as nl

from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.sensors.contact.contact_sensor_record_slots import kernel as mapping
from neuron_sim.contact.core import contact_slot_force_rows as rows
from neuron_sim.contact.slots.contact_sensor_gather import execute_ops as execute_ops
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_sensor_sparse_force",
    summary="Write force-only unreduced contact sensor records from raw solver rows after source selection.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, matched, intervals, properties, force, *, width, pyramidal, capacity, address):
    """Borrow match[1,K], [start,stop) per slot, [mu0,mu1,flip] per slot and raw force[R,1].

    Intervals are active row ranges (empty for inactive rows), at most width long.
    Only the capacity consecutive force triples at address in sensordata are overwritten.
    """
    count = matched.shape[1]
    if intervals.shape != (count, 2) or properties.shape != (count, 3) or width < 1 or capacity < 0:
        raise ValueError('invalid slot metadata, row width or capacity')
    dest = cx.fields['sensordata'].rows(address, 3 * capacity)
    if not capacity:
        return
    if not count:
        cx.issue('fill', dest, dest, 0.)
        return

    slot_ids = cx.temp(count, 1, nl.int32)
    for slot in range(count):
        entry = slot_ids.rows(slot, 1)
        cx.issue('fill', entry, entry, slot)
    source, valid = mapping.emit(cx, slot_ids, matched, capacity)
    cx.release(slot_ids)
    bounds, props = gather.emit(cx, valid, source, intervals, properties)
    cx.release(valid)
    index, live, raw = rows.emit(cx, source, bounds.cols(0), bounds.cols(1), force, width)
    for tile in (source, bounds, index):
        cx.release(tile)

    reading = cx.temp(capacity, 3)
    cx.issue('fill', reading, reading, 0.)
    if pyramidal:
        cx.issue('sum_cols', reading.cols(0), raw)
        for tangent in range(min(2, width // 2)):
            first = 2 * tangent
            delta = cx.binary('sub', raw.cols(first), raw.cols(first + 1))
            cx.issue('mul', delta, delta, props.cols(tangent))
            cx.issue('copy_if', reading.cols(tangent + 1), delta, live.cols(first + 1))
            cx.release(delta)
    else:
        components = min(width, 3)
        cx.issue('copy', reading.cols(0, components), raw.cols(0, components))
    cx.release(raw)
    cx.release(live)
    last = reading.cols(2)
    flipped = cx.binary('neg', last)
    cx.issue('copy_if', last, flipped, props.cols(2))
    cx.release(flipped)
    cx.release(props)
    for record in range(capacity):
        for component in range(3):
            cx.issue('copy', dest.rows(3 * record + component, 1), reading.rows(record, 1).cols(component))
    cx.release(reading)
