"""RK4 solver-input rows for a fixed plane and a free sphere."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.rigid.integrators import rk4_plane_sphere as collision
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.constraint.contact_rows.pyramid_row_pair import kernel as _pyramid_row_pair
from neuron_sim.contact.core.broadphase import kernel as broadphase
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import Binding, ConstraintType, JointType

OPERATOR = Operator(
    name="rk4_stage_sphere_rows",
    summary="Active flags and pyramid Jacobian rows of a free sphere on a plane at one RK4 stage.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_rk4_stage_sphere_rows', collision.BINDING.reads, ('efc_active', 'efc_J'))


def emit(cx, model, candidate, friction):
    """Project the free joint at this stage's contact, then mask the pyramid edges."""
    position, _, valid, _, point, frame = candidate
    axes = friction.shape[0]
    offset = cx.binary('sub', point, position.cols(0, 3))
    quat = _math._normalize_quat(cx, position.cols(3, 4))
    rotation = _math.emit_quat_to_mat(cx, quat)
    cx.release(quat)
    directions = cx.temp((axes + 1) * model.nv, 1)
    for axis in range(axes + 1):
        direction = frame.cols(3 * (axis % 3), 3)
        moment = _math.emit_cross(cx, offset, direction) if axis < 3 else direction
        angular = _math.emit_mat_t_vec(cx, rotation, moment)
        row = directions.rows(axis * model.nv, model.nv)
        for col in range(3):
            linear = row.rows(col, 1)
            if axis < 3:
                cx.issue('copy', linear, direction.cols(col))
            else:
                cx.issue('fill', linear, linear, 0.)
            cx.issue('copy', row.rows(col + 3, 1), angular.cols(col))
        cx.release(angular)
        if axis < 3:
            cx.release(moment)
    cx.release(offset)
    cx.release(rotation)
    edges = _pyramid_row_pair.emit(cx, directions.rows(0, model.nv), directions.rows(model.nv, axes * model.nv),
                                   friction)
    cx.release(directions)
    active = cx.temp(2 * axes, 1, nl.int32)
    cx.issue('fill', active, active, 1)
    cx.issue('mul_rows', active, active, valid)
    mask = cx.temp(*edges.shape)
    cx.issue('fill', mask, mask, 1.)
    cx.issue('mul_rows', mask, mask, valid)
    rows = cx.select(mask, edges, 0.)
    cx.release(mask)
    cx.release(edges)
    return active, rows


def _build(model, group, stage):
    model = model.cast(np.float32)
    layout = make_contact_layout(model)
    constraints = make_constraint_layout(model)
    if not (model.jnt_type.tolist() == [JointType.FREE] and layout.npair == layout.ncon_max == 1
            and layout.families[0].name == 'plane_sphere'
            and model.geom_bodyid[layout.pair_geom[0]].tolist() == [0, model.jnt_bodyid[0]]
            and constraints.nefc_max
            and all(kind == ConstraintType.CONTACT_PYRAMIDAL for kind in constraints.efc_type)):
        raise NotImplementedError('expected a world plane, a free sphere, and only pyramidal contact rows')

    cx = _conv.Context(group)
    widths = (model.nq, model.nv, model.na, 1)
    state = [cx.temp(1, width) for width in (widths if stage else widths[:1])]
    rates = [cx.temp(3, width) for width in (model.nv, model.nv, model.na)] if stage else []
    ports = list(zip(BINDING.reads, state + rates, strict=False))
    if model.nmocap:
        for name, width in zip(BINDING.reads[-2:], (3, 4), strict=True):
            cx.fields[name] = cx.temp(model.nmocap, width)
            ports.append((name, cx.fields[name]))
    ports = [(name, tile) for name, tile in ports if all(tile.shape)]
    values = []

    def constant(value):
        tile = cx.temp(*value.shape)
        values.append((tile.slot, np.broadcast_to(value, cx.shapes[tile.slot]).copy()))
        return tile

    constants = {name: constant(value.reshape(len(value), -1)) for name in (
        'body_pos', 'body_quat', 'body_ipos', 'body_iquat', 'jnt_pos', 'jnt_axis', 'qpos0',
        'geom_pos', 'geom_quat', 'site_pos', 'site_quat') if len(value := getattr(model, name))}
    bounds = [constant(value) for value in broadphase.coefficients(model)[:2] if value.size]
    friction = constant(make_contact_params(model).friction[0, :layout.contact_dim[0] - 1, None])
    candidate = collision.emit(cx, model, stage, state, rates, constants, bounds)
    active, rows = emit(cx, model, candidate, friction)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = tuple(tile.slot for _, tile in ports)
    outputs = (active.slot, rows.slot)
    cx.instructions['DMA'] += len(inputs) + len(values) + len(outputs)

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
        collision.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, tuple(name for name, _ in ports), BINDING.writes, group, cx.instructions,
                        cx.peak, kernel, tuple(shapes[index] for index in inputs))


def build(m, G=1, stage=1):
    if type(stage) is not int or stage not in range(4):
        raise ValueError('RK4 stage must be 0, 1, 2 or 3')
    return m.cache((__name__, G, stage), lambda: _build(m, G, stage))
