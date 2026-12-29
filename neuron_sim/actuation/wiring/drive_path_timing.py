"""Ctrl-stage member ``drive_path_timing``: time a joint path under velocity and force limits.

The path is the user's: inputs ``drive_path_timing_path_qpos``, ``drive_path_timing_tangent`` and
``drive_path_timing_curvature`` (q, dq/dphase and d2q/dphase2 per degree of freedom at the phase in state)
and ``drive_path_timing_endpoint`` (``Options(initial=...)`` and ``Solver.write``; refresh them at the
returned phase each step). The operator advances state ``phase`` and ``speed`` with the joint inertia ``M``
and ``qfrc_bias`` of the step and gives the joint targets (state ``target_qpos``, ``target_qvel``,
``target_qacc``), the requested joint force (state ``qfrc_inverse``) and ``feasible``. Constants
``velocity_min``, ``velocity_max``, ``force_min``, ``force_max`` (scalar or per degree of freedom),
``dofs`` and ``actuators`` (equal-length index arrays): the control of ``actuators[k]`` becomes the
selected output at ``dofs[k]``; the other controls are kept. Optional constants ``command``
(``"qfrc_inverse"``, the default, ``"target_qpos"``, ``"target_qvel"`` or ``"target_qacc"``) and
``enabled`` (per degree of freedom).

On the simulator the step runs the operator's kernel (built once per degree-of-freedom count, launched port by
port); on cpu its NumPy reference.
"""

import functools

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.primitives.support import reference as _support

STAGE = 'ctrl'
READS = ('M', 'qfrc_bias')
CONSTANTS = ('velocity_min', 'velocity_max', 'force_min', 'force_max', 'dofs', 'actuators')
OPTIONAL = ('command', 'enabled')
INPUTS = ('path_qpos', 'tangent', 'curvature', 'endpoint')
COMMANDS = ('qfrc_inverse', 'target_qpos', 'target_qvel', 'target_qacc')


def state(constants):
    return (('path_qpos', ('nv',), 'real'), ('tangent', ('nv',), 'real'), ('curvature', ('nv',), 'real'),
            ('endpoint', (1,), 'real'), ('phase', (1,), 'real'), ('speed', (1,), 'real'),
            ('feasible', (1,), 'bool'), ('target_qpos', ('nv',), 'real'), ('target_qvel', ('nv',), 'real'),
            ('target_qacc', ('nv',), 'real'), ('qfrc_inverse', ('nv',), 'real'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    dofs, actuators = (np.asarray(constants[name]) for name in ('dofs', 'actuators'))
    if (dofs.ndim != 1 or dofs.shape != actuators.shape or dofs.dtype.kind not in 'iu'
            or actuators.dtype.kind not in 'iu' or np.any((dofs < 0) | (dofs >= model.nv))
            or np.any((actuators < 0) | (actuators >= model.nu)) or len(set(actuators.tolist())) != actuators.size):
        raise OptionsError('actuation Options.inserts: drive_path_timing needs dofs and actuators, equal-length index '
                           'arrays '
                           'with distinct actuators')
    if constants.get('command', 'qfrc_inverse') not in COMMANDS:
        raise OptionsError(f"actuation Options.inserts: drive_path_timing command is one of {', '.join(COMMANDS)}")
    # what the reference refuses at the step, refused here for every device (the kernel does not check them)
    name = 'drive_path_timing'
    # each constant broadcasts to (nenv, nv), as the reference and the kernel's launch broadcast it
    shape = (model.nv,)
    for low, high in (('velocity_min', 'velocity_max'), ('force_min', 'force_max')):
        chain.bracket(name, low, chain.constant(name, low, constants[low], shape, env=nenv), high,
                      chain.constant(name, high, constants[high], shape, env=nenv))
    if 'enabled' in constants:
        chain.constant(name, 'enabled', chain.boolean(name, 'enabled', constants['enabled']), shape, env=nenv)


@functools.cache
def _kernel(nv):
    return ops.build('drive_path_timing', nv=nv)


def _launch(device, inertia, qpos, tangent, curvature, qfrc_bias, phase, speed, endpoint, timestep, velocity_min,
            velocity_max, force_min, force_max, *, enabled):
    """The kernel's outputs by output name, shaped as the reference's (per environment (nenv,), per degree of
    freedom (nenv, nv); ``feasible`` boolean): every joint value broadcast to (nenv, nv), the timestep to (nenv,)."""
    nenv, nv = qpos.shape
    if not all(np.isfinite(value).all() for value in (inertia, qpos, tangent, curvature, qfrc_bias, phase, speed,
                                                       endpoint)):
        raise ValueError('drive_path_timing: expected finite inertia and path data')   # as the reference refuses
    joint = {name: np.broadcast_to(value, (nenv, nv)) for name, value in (
        ('velocity_min', velocity_min), ('velocity_max', velocity_max), ('force_min', force_min),
        ('force_max', force_max), ('enabled', np.asarray(enabled, dtype=bool)))}
    outputs = ops.launch(_kernel(nv), device=device, inertia=inertia, qpos=qpos, tangent=tangent,
                         curvature=curvature, qfrc_bias=qfrc_bias, phase=phase, speed=speed, endpoint=endpoint,
                         timestep=np.broadcast_to(timestep, (nenv,)), **joint)
    result = {}
    for name, value in outputs.items():
        value = value.reshape(nenv, -1)
        value = value.astype(bool) if name == 'feasible' else value.astype(qpos.dtype)
        result[name] = value if name in COMMANDS else value[:, 0]
    return result


def apply(m, d, ctrl, force, state, *, velocity_min, velocity_max, force_min, force_max, dofs, actuators,
          command='qfrc_inverse', enabled=True, device='reference'):
    dtype = ctrl.dtype
    arguments = (_support.full_m(m, d).astype(dtype, copy=False), state['path_qpos'], state['tangent'],
                 state['curvature'], d.qfrc_bias.astype(dtype, copy=False), state['phase'][:, 0], state['speed'][:, 0],
                 state['endpoint'][:, 0], np.asarray(m.opt.timestep, dtype=dtype), velocity_min, velocity_max,
                 force_min, force_max)
    if device != 'reference':
        outputs = _launch(device, *arguments, enabled=enabled)
    else:
        outputs = ops.reference('drive_path_timing')(*arguments, enabled=enabled)._asdict()
    applied = ctrl.copy()
    applied[:, np.asarray(actuators)] = outputs[command][:, np.asarray(dofs)]
    return {'ctrl': applied}, {'phase': outputs['phase'], 'speed': outputs['speed'], 'feasible': outputs['feasible'],
                               **{name: outputs[name] for name in COMMANDS}}
