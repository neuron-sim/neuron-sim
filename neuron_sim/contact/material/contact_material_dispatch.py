"""Commit the current batch's four material fields without rewriting contact records."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.contact.material.contact_material_step import kernel as contact_material_step
from neuron_sim.contact.material.contact_material_step.static import candidate_pairs
from neuron_sim.contact.material.material_response_step.static import BINDING, rule
from neuron_sim.contact.slots import contact_sensor_gather as _contact_sensor_gather
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.layout_contact import make_contact_layout

OPERATOR = Operator(
    name="contact_material_dispatch",
    summary="Commit the current batch's four material fields without rewriting contact records.",
    reference=(),
    kernel=("build", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)


def emit(cx, model, constants):
    enabled = cx.temp(*cx.fields['contact_cand'].shape)
    cx.issue('fill', enabled, enabled, 1.)
    cx.fields['enabled'] = enabled
    outputs = contact_material_step.emit(cx, constants, rule(model))
    cx.release(cx.fields.pop('enabled'))
    fields = dict(zip(contact_material_step.BINDING.writes, outputs, strict=True))
    for name, tile in fields.items():
        if name not in BINDING.writes:
            cx.release(tile)
    return tuple(fields[name] for name in BINDING.writes)


def _build(model, group):
    cx = _conv.Context(group)
    if rule(model) is None:
        return _conv.Schedule(())
    layout = make_contact_layout(model)
    if not layout.ncon_max:
        return _conv.Schedule(())
    tables = dict(cvel=(model.nbody, 6), subtree_com=(model.nbody, 3), geom_material=(model.ngeom, 2))
    for name in BINDING.reads:
        count, width = tables.get(name, (layout.ncon_max, contact_material_step._WIDTH.get(name, 1)))
        cx.fields[name] = cx.temp(count, width, nl.int32 if name in contact_material_step._INT else nl.float32)
    inputs = len(BINDING.reads)
    pairs = candidate_pairs(model)
    candidates = np.column_stack((layout.pair_geom[pairs], layout.pair_id[pairs]))
    body = model.geom_bodyid
    priority = np.unique(model.geom_priority, return_inverse=True)[1]
    metadata = np.column_stack((body, model.body_rootid[body], priority))
    tables = (candidates, metadata)
    constants = tuple(cx.temp(len(table), 3, nl.int32) for table in tables)
    values = tuple(np.broadcast_to(table.astype(np.int32), cx.shapes[tile.slot]).copy()
                   for table, tile in zip(tables, constants, strict=True))
    targets = tuple(tile.slot for tile in emit(cx, model, constants))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = inputs + len(values) + len(targets)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(cand, geom, dist, pos, frame, dim, margin, friction, solref, friction_ref, solimp, cvel, com, material):
        args = (cand, geom, dist, pos, frame, dim, margin, friction, solref, friction_ref, solimp, cvel, com, material)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        for index in range(len(values)):
            nisa.dma_copy(dst=slots[inputs + index], src=_conv.shared_constant(values[index]))
        _contact_sensor_gather.execute_ops(slots, ops, contact_material_step._lower)
        results = tuple(nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm) for slot in targets)
        for index, slot in enumerate(targets):
            nisa.dma_copy(dst=results[index], src=slots[slot])
        return results

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:inputs], tuple(np.dtype(dtype) for dtype in types[:inputs]))


def build(model, G=1):
    return model.cache((__name__, G), lambda: _build(model, G))


def run(model, data):
    return _conv.run_segment(model, data, 'contact_material_dispatch')[0]
