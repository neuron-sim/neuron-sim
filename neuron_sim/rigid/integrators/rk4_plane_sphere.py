"""Plane–sphere candidate rows for one RK4 stage, without contact compaction."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.rigid.integrators.rk4_stage_state import kernel as _rk4_stage_state
from neuron_sim.contact.core.broadphase import kernel as broadphase
from neuron_sim.rigid.core.kinematics import kernel as kinematics
from neuron_sim.contact.narrowphase.narrowphase_plane_sphere import kernel as narrowphase_plane_sphere
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="rk4_plane_sphere",
    summary="Plane and sphere contact candidates at the position of one RK4 stage.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_rk4_plane_sphere',
                  ('qpos', 'qvel', 'act', 'time', 'position_rate', 'qacc', 'act_dot', 'mocap_pos', 'mocap_quat'),
                  ('qpos', 'pair_hit', 'cand_valid', 'cand_dist', 'cand_pos', 'cand_frame'))


def execute_ops(slots, ops):
    for instruction in ops:
        if instruction[0] == 'stage_column':
            dst, src = instruction[1], instruction[2]
            nisa.tensor_copy(dst=slots[dst], src=slots[src].reshape(slots[dst].shape), engine=nisa.vector_engine)
        else:
            broadphase.execute_ops(slots, (instruction,), narrowphase_plane_sphere.execute_ops)


def emit(cx, model, stage, state, rates, fk_constants, bounds):
    """Borrow whole step-start tiles, three-row rate histories and static constants.

    Position aliases the input at stage zero; other results own their backing
    slots (only the plane–sphere slice of the collision fields is initialized).
    """
    position = state[0]
    if stage:
        step = (.5, .5, 1.)[stage - 1] * model.opt.timestep
        position, *unused = _rk4_stage_state.emit(cx, model, *state, *(rate.rows(stage - 1, 1) for rate in rates), step)
        for tile in unused:
            cx.release(tile)
    layout = make_contact_layout(model)
    family = next((item for item in layout.families if item.name == 'plane_sphere'), None)
    if family is None:
        return (position,)

    outer = cx.fields
    cx.fields = {key: outer[key] for key in ('mocap_pos', 'mocap_quat') if key in outer}
    try:
        return _geometry(cx, model, position, fk_constants, bounds, layout, family)
    finally:
        cx.fields = outer


def _geometry(cx, model, position, fk_constants, bounds, layout, family):
    fields = cx.fields
    fields['qpos'] = cx.temp(model.nq, 1)
    cx.ops.append(('stage_column', fields['qpos'].slot, position.slot, None))
    cx.instructions['Vector'] += 1
    shapes = ((model.nbody, 3), (model.nbody, 4), (model.nbody, 9), (model.nbody, 3), (model.nbody, 9),
              (model.njnt, 3), (model.njnt, 3), (model.ngeom, 3), (model.ngeom, 9), (model.nsite, 3), (model.nsite, 9))
    for name, shape in zip(kinematics.BINDING.writes, shapes, strict=True):
        fields[name] = cx.temp(*shape)
    kinematics.emit(cx, model, fk_constants)
    for name in ('qpos', *kinematics.BINDING.writes):
        if name not in broadphase.BINDING.reads:
            cx.release(fields.pop(name))

    fields['pair_hit'] = cx.temp(layout.npair, 1, nl.int32)
    broadphase.emit(cx, model, bounds)
    candidates = narrowphase_plane_sphere.BINDING.writes[:3]
    for name, width in zip(candidates, (1, 3, 9), strict=True):
        fields[name] = cx.temp(layout.ncand, width)
    narrowphase_plane_sphere.emit(cx, model)
    for name in broadphase.BINDING.reads:
        cx.release(fields[name])
    count = family.slots.stop - family.slots.start
    records = tuple(fields[name].rows(family.slots.start, count) for name in candidates)
    hits = fields['pair_hit'].rows(family.pairs.start, count)
    valid = cx.temp(count, 1, nl.int32)
    margins = make_contact_params(model).includemargin[family.slots]
    cx.issue('fill', valid, valid, 0)
    for row, margin in enumerate(margins):
        passing = cx.temp(1, 1, nl.int32)
        cx.issue('lt', passing, records[0].rows(row, 1), float(margin))
        cx.issue('copy_if', valid.rows(row, 1), passing, hits.rows(row, 1))
        cx.release(passing)
    return position, hits, valid, *records


def _build(model, group, stage):
    model = model.cast(np.float32)
    cx = _conv.Context(group)
    widths = (model.nq, model.nv, model.na, 1)
    state = [cx.temp(1, width) for width in (widths if stage else widths[:1])]
    rates = [cx.temp(3, width) for width in (model.nv, model.nv, model.na)] if stage else []
    ports = list(zip(BINDING.reads[:len(state) + len(rates)], state + rates, strict=True))
    for name, width in zip(BINDING.reads[-2:], (3, 4), strict=True):
        if model.nmocap:
            cx.fields[name] = cx.temp(model.nmocap, width)
            ports.append((name, cx.fields[name]))
    ports = [(name, tile) for name, tile in ports if all(tile.shape)]

    values = []

    def constant(value):
        tile = cx.temp(*value.shape)
        values.append((tile.slot, np.broadcast_to(value, cx.shapes[tile.slot]).copy()))
        return tile

    constants = {}
    for name in ('body_pos', 'body_quat', 'body_ipos', 'body_iquat', 'jnt_pos', 'jnt_axis', 'qpos0',
                 'geom_pos', 'geom_quat', 'site_pos', 'site_quat'):
        value = getattr(model, name)
        if len(value):
            constants[name] = constant(value.reshape(len(value), -1))
    bounds = [constant(value) for value in broadphase.coefficients(model)[:2] if value.size]
    result = emit(cx, model, stage, state, rates, constants, bounds)
    outputs = tuple(tile.ref() for tile in result)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = tuple(tile.slot for _, tile in ports)
    cx.instructions['DMA'] += len(inputs) + len(outputs) + len(values)

    @nki.jit
    def kernel(first, second=None, third=None, fourth=None, fifth=None, sixth=None, seventh=None,
               eighth=None, ninth=None):
        args = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) if shape[2] and shape[3] else None
                 for index, shape in enumerate(shapes)]
        for index, slot in enumerate(inputs):
            nisa.dma_copy(dst=slots[slot], src=args[index])
        for slot, value in values:
            nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(value))
        execute_ops(slots, ops)
        arrays = []
        for slot, start, stop, col, end in outputs:
            out = nl.ndarray((128, group, stop - start, end - col), dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot][:, :, start:stop, col:end])
            arrays.append(out)
        return tuple(arrays)

    names = tuple(name for name, _ in ports)
    return _conv.Kernel(BINDING.segment, names, BINDING.writes[:len(result)], group, cx.instructions,
                        cx.peak, kernel, tuple(shapes[index] for index in inputs))


def build(m, G=1, stage=1):
    """Specialize on 0 (step start), 1/2 (half step), or 3 (full step)."""
    if type(stage) is not int or stage not in range(4):
        raise ValueError('RK4 stage must be 0, 1, 2 or 3')
    return m.cache((__name__, G, stage), lambda: _build(m, G, stage))
