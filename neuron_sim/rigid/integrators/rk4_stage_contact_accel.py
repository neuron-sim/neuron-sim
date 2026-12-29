# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""One smooth-start CG update for an RK4 stage with a single free sphere.

RK histories start at the beginning of the step. Mass, factors and the
nonconstraint force inputs to acceleration belong to the requested stage.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.rigid.integrators import rk4_plane_sphere as collision
from neuron_sim.constraint.core import constraint_finish as finish
from neuron_sim.runtime import conv as _conv
from neuron_sim.rigid.integrators import rk4_stage_sphere_rows as _rk4_stage_sphere_rows
from neuron_sim.rigid.integrators.rk4_stage_state import kernel as _rk4_stage_state
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.rigid.core.acceleration import kernel as acceleration
from neuron_sim.contact.core.broadphase import kernel as broadphase
from neuron_sim.solver.cg import cg_iteration
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import Binding, ConstraintType, JointType

OPERATOR = Operator(
    name="rk4_stage_contact_accel",
    summary="Contact rows and one smooth-start CG acceleration for an RK4 stage of a free sphere on a plane.",
    reference=(),
    kernel=("build", "BINDING", "dynamics", "parameters", "emit", "execute_ops", "wrap"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = Binding('rk4_stage_contact_accel', (*collision.BINDING.reads, *acceleration.BINDING.reads, 'M'),
                  ('efc_active', 'efc_J', 'qacc'))


def _reshape(cx, source, rows, width):
    target = cx.temp(rows, width)
    cx.ops.append(('stage_column', target.slot, source.slot, None))
    cx.instructions['Vector'] += 1
    return target


def _round(cx, model, fields, valid):
    fields['qacc'] = fields['qacc_smooth']
    fields.update(_solver.emit_init_context(cx, model, fields))
    grad = cx.binary('sub', fields['Ma'], fields['qfrc_smooth'])
    cx.issue('sub', grad, grad, fields['qfrc_constraint'])
    history = cx.binary('fill', grad, 0.)
    counter = cx.temp(1, 1, nl.int32)
    cx.issue('fill', counter, counter, 0)
    fields.update(grad=grad, gradold=history, Mgradold=history, searchold=history, entry_active=valid,
                  rounds=counter, solver_niter=counter)
    mode = 'training' if model.opt.tolerance == 0 else 'validation'
    return cg_iteration.emit(cx, model, fields, mode=mode)['qacc']


def dynamics(cx, model):
    sizes = dict(xfrc_applied=(model.nbody, 6), xipos=(model.nbody, 3), subtree_com=(model.nbody, 3),
                 cdof=(model.nv, 6), qLD=(model.nC, 1), M=(model.nC, 1))
    return {name: cx.temp(*sizes.get(name, (model.nv, 1))) for name in (*acceleration.BINDING.reads, 'M')}


def parameters(cx, model, values):
    layout = make_contact_layout(model)
    constraints = make_constraint_layout(model)
    if not (model.jnt_type.tolist() == [JointType.FREE] and layout.npair == layout.ncon_max == 1
            and layout.families[0].name == 'plane_sphere'
            and model.geom_bodyid[layout.pair_geom[0]].tolist() == [0, model.jnt_bodyid[0]]
            and constraints.nefc_max and all(kind == ConstraintType.CONTACT_PYRAMIDAL
                                              for kind in constraints.efc_type)):
        raise NotImplementedError('expected a world plane, a free sphere, and only pyramid rows')

    def constant(value):
        tile = cx.temp(*value.shape)
        values.append((tile.slot, np.broadcast_to(value, cx.shapes[tile.slot]).copy()))
        return tile

    params = make_contact_params(model)
    count = constraints.nefc_max
    axes = int(layout.contact_dim[0]) - 1
    constants = {'friction': constant(params.friction[0, :axes, None])}
    for name in ('solimp', 'solref'):
        value = getattr(params, name)[0]
        constants['efc_' + name] = constant(np.broadcast_to(value, (count, len(value))))
    constants.update({name: constant(value.reshape(len(value), -1)) for name in (
        'body_pos', 'body_quat', 'body_ipos', 'body_iquat', 'jnt_pos', 'jnt_axis', 'qpos0',
        'geom_pos', 'geom_quat', 'site_pos', 'site_quat') if len(value := getattr(model, name))})
    bounds = [constant(value) for value in broadphase.coefficients(model)[:2] if value.size]
    return constants, bounds


def emit(cx, model, constants, bounds):
    """Borrow current qpos/qvel rows and dynamics; return owned active, J and qacc tiles."""
    outer = cx.fields
    live = set(range(len(cx.shapes))) - cx.free
    cx.fields = dict(outer, efc_solimp=constants['efc_solimp'], efc_solref=constants['efc_solref'])
    try:
        outputs = _stage(cx, model, constants, bounds)
    finally:
        cx.fields = outer
    live.update(tile.slot for tile in outputs)
    for slot in set(range(len(cx.shapes))) - cx.free - live:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))
    return outputs


def _stage(cx, model, constants, bounds):
    fields = cx.fields
    layout = make_contact_layout(model)
    params = make_contact_params(model)
    count = make_constraint_layout(model).nefc_max
    start = len(cx.ops)
    candidate = collision.emit(cx, model, 0, (fields['qpos'],), (), constants, bounds)
    active, edges = _rk4_stage_sphere_rows.emit(cx, model, candidate, constants['friction'])
    fields['efc_active'] = active
    fields['efc_J'] = _reshape(cx, edges, count, model.nv)
    cx.release(edges)
    fields['qvel'] = _reshape(cx, fields['qvel'], model.nv, 1)
    geometry_end = len(cx.ops)

    for name in acceleration.BINDING.writes:
        fields[name] = cx.temp(model.nv, 1)
    acceleration.emit(cx, model)
    weight = model.body_invweight0[model.geom_bodyid[layout.pair_geom[0]], 0].sum()
    mu2 = float(params.friction[0, 0]) ** 2
    position = cx.temp(count, 1)
    _solver._issue(cx, 'ls_expand', position, candidate[3])
    fields.update(efc_pos=position, efc_margin=cx.binary('fill', position, float(params.includemargin[0])),
                  efc_invweight=cx.binary('fill', position, float(weight * (1 + mu2) * 2 * mu2 / model.opt.impratio)),
                  efc_frictionloss=cx.binary('fill', position, 0.))
    fields['efc_pos_imp'] = cx.binary('sub', position, fields['efc_margin'])
    for name in finish.BINDING.writes:
        fields[name] = cx.temp(count, 1)
    finish_start = len(cx.ops)
    finish.emit(cx, model)
    finish_end = len(cx.ops)
    result = _round(cx, model, fields, active.rows(0, 1))
    cx.ops[start:] = [('contact_stage', tuple(cx.ops[start:geometry_end]), tuple(cx.ops[geometry_end:finish_start]),
                       tuple(cx.ops[finish_start:finish_end]), tuple(cx.ops[finish_end:]))]
    return active, fields['efc_J'], result


def execute_ops(slots, ops):
    for instruction in ops:
        if instruction[0] == 'contact_stage':
            collision.execute_ops(slots, instruction[1])
            cg_iteration.execute_ops(slots, instruction[2])
            finish.execute_ops(slots, instruction[3])
            cg_iteration.execute_ops(slots, instruction[4])
        else:
            collision.execute_ops(slots, (instruction,))


def _build(model, group, stage):
    model = model.cast(np.float32)
    cx = _conv.Context(group)
    state = [cx.temp(1, width) for width in (model.nq, model.nv, model.na, 1)]
    rates = [cx.temp(3, width) for width in (model.nv, model.nv, model.na)]
    ports = dict(zip(collision.BINDING.reads[:7], state + rates, strict=True))
    if model.nmocap:
        for name, width in zip(collision.BINDING.reads[-2:], (3, 4), strict=True):
            cx.fields[name] = cx.temp(model.nmocap, width)
    cx.fields.update(dynamics(cx, model))
    ports.update(cx.fields)
    values = []
    constants, bounds = parameters(cx, model, values)
    step = (.5, .5, 1.)[stage - 1] * model.opt.timestep
    selected = [rate.rows(stage - 1, 1) for rate in rates]
    position, velocity, _, _ = _rk4_stage_state.emit(cx, model, *state, *selected, step)
    cx.fields.update(qpos=position, qvel=velocity)
    outputs = tuple(tile.slot for tile in emit(cx, model, constants, bounds))
    return wrap(cx, BINDING, ports, values, outputs)


def wrap(cx, binding, ports, values, outputs):
    names = tuple(key for key, tile in ports.items() if all(tile.shape))
    inputs = tuple(ports[key].slot for key in names)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(values) + len(outputs)

    @nki.jit
    def kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12,
               arg13=None, arg14=None, arg15=None, arg16=None, arg17=None, arg18=None, arg19=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12,
                arg13, arg14, arg15, arg16, arg17, arg18, arg19)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if all(shape) else None
                 for index, shape in enumerate(shapes)]
        for index, slot in enumerate(inputs):
            nisa.dma_copy(dst=slots[slot], src=args[index])
        for slot, value in values:
            nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(value))
        execute_ops(slots, ops)
        results = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(binding.segment, names, binding.writes, cx.G, cx.instructions, cx.peak, kernel,
                        tuple(shapes[slot] for slot in inputs))


def build(m, G=1, stage=1):
    if type(stage) is not int or stage not in (1, 2, 3):
        raise ValueError('expected RK4 stage 1, 2 or 3')
    return m.cache((__name__, G, stage), lambda: _build(m, G, stage))
