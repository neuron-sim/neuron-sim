# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
"""RK4 velocity of a free sphere through transient contact, adapted from engine_forward.c, mj_RungeKutta.

Normal motion of a centered undamped free sphere without external wrenches.
Mass, factors, gravity bias and force projections are invariant under translation.
The four symmetric edges give a single normal search direction, so one cold
CG update with the two-iteration line-search budget suffices.
"""

from dataclasses import replace

import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.rigid.integrators import rk4_final_increment as _rk4_final_increment
from neuron_sim.rigid.integrators.rk4_final_velocity import kernel as _rk4_final_velocity
from neuron_sim.rigid.integrators.rk4_stage_state import kernel as _rk4_stage_state
from neuron_sim.rigid.core.acceleration import kernel as acceleration
from neuron_sim.rigid.integrators import rk4_stage_contact_accel as contact
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="rk4_transient_contact_velocity",
    summary="RK4 end velocity and contact counts of a centered free sphere through a transient contact.",
    reference=(),
    kernel=("build", "BINDING"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = Binding('rk4_transient_contact_velocity', ('qpos', 'qvel', 'time', *acceleration.BINDING.reads, 'M'),
                  ('ncon', 'qvel'))


def _build(model, group):
    model = model.cast(np.float32)
    if (model.nmocap or model.nu or any(model.dof_damping) or any(model.jnt_stiffness)
            or any(model.body_ipos.flat) or any(model.geom_pos[model.geom_bodyid != 0].flat)):
        raise NotImplementedError('expected a centered undamped free sphere without actuators')
    model = replace(model, opt=replace(model.opt, ls_iterations=min(model.opt.ls_iterations, 2)))
    cx = _conv.Context(group)
    ports = dict(qpos=cx.temp(1, model.nq), qvel=cx.temp(1, model.nv), time=cx.temp(1, 1))
    ports.update(contact.dynamics(cx, model))
    cx.fields.update(ports)
    values = []
    constants, bounds = contact.parameters(cx, model, values)
    empty = cx.temp(1, 0)
    initial = ports['qpos'], ports['qvel'], empty, ports['time']
    counts = cx.temp(4, 1, nl.int32)
    history = cx.temp(4, model.nv)
    velocity = ports['qvel']
    for stage, fraction in enumerate((0., .5, .5, 1.)):
        if stage:
            position, velocity, act, time = _rk4_stage_state.emit(
                cx, model, *initial, velocity, history.rows(stage - 1, 1), empty, fraction * model.opt.timestep)
            cx.fields.update(qpos=position, qvel=velocity)
            cx.release(act)
            cx.release(time)
        active, jacobian, qacc = contact.emit(cx, model, constants, bounds)
        cx.issue('copy', counts.rows(stage, 1), active.rows(0, 1))
        rate = contact._reshape(cx, qacc, 1, model.nv)
        cx.issue('copy', history.rows(stage, 1), rate)
        for tile in (active, jacobian, qacc, rate):
            cx.release(tile)
    delta = _rk4_final_increment._reduce(cx, history, float(model.opt.timestep))
    result = _rk4_final_velocity.emit(cx, ports['qvel'], delta)
    return contact.wrap(cx, BINDING, ports, values, (counts.slot, result.slot))


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))
