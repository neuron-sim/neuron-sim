"""PD law ``pd_rotation_curve``: a cubic rotation segment per ball joint, tracked with implicit ball-joint PD.

The model has at least one ball joint. For each ball joint, in joint order, the law samples its rotation
segment (start and end orientation and body rates at start and end time) at the simulation time,
holding the endpoints outside the segment, and drives the joint quaternion toward the sample with the
3x3 block of the joint inertia ``M`` at the joint's degrees of freedom and the held load there
(``qfrc_applied`` plus the joint loads of ordinary actuation); its torque, in the joint's local axes, is
added to ``qfrc_actuator`` at those degrees of freedom. Optional constants ``force_min``, ``force_max``
(scalar or per axis). Inputs per ball joint (``ImplicitPD(initial=...)`` and ``Solver.write``):
``pd_rotation_curve_start_time``, ``_end_time`` (seconds; end after start), ``_start_qpos``, ``_end_qpos``
(nonzero wxyz quaternions; give them before the first step), ``_start_qvel``, ``_end_qvel``, ``_kp``,
``_kd`` and ``_enabled`` (per axis). State ``pd_rotation_curve_target_qpos``, ``_target_qvel`` (the
sampled orientation and body rate), ``_rotation_error``, ``_force`` and ``_valid``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, implicit_pd_ball, pd_law

READS = ('M', 'qpos', 'qfrc_applied', 'time')
WRITES = ('qfrc_actuator',)
CONSTANTS = ()
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('start_time', 'end_time', 'start_qpos', 'end_qpos', 'start_qvel', 'end_qvel', 'kp', 'kd', 'enabled')


def state(constants):
    count = implicit_pd_ball._count
    return (('start_time', (count,), 'real'), ('end_time', (count,), 'real'), ('start_qpos', (count, 4), 'real'),
            ('end_qpos', (count, 4), 'real'), ('start_qvel', (count, 3), 'real'), ('end_qvel', (count, 3), 'real'),
            ('kp', (count, 3), 'real'), ('kd', (count, 3), 'real'), ('enabled', (count, 3), 'bool'),
            ('target_qpos', (count, 4), 'real'), ('target_qvel', (count, 3), 'real'),
            ('rotation_error', (count, 3), 'real'), ('force', (count, 3), 'real'), ('valid', (count, 3), 'bool'))


def check(model, constants):
    from neuron_sim.errors import OptionsError

    if not implicit_pd_ball._count(model):
        raise OptionsError('actuation Options.pd_law: pd_law pd_rotation_curve needs a model with a ball joint')
    # what the reference refuses at the step, refused here for every device (the kernel's bind also refuses them)
    chain.ordered('pd_rotation_curve', 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf))


def apply(m, d, state, *, device='reference', **optional):
    mass, load = pd_law.inertia(m, d), pd_law.held_load(d)
    qfrc = d.qfrc_actuator.copy()
    changed = {field: np.zeros_like(state[field]) for field in
               ('target_qpos', 'target_qvel', 'rotation_error', 'force', 'valid')}
    for index, joint in enumerate(implicit_pd_ball._balls(m)):
        pos, dof = int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint])
        axes = slice(dof, dof + 3)
        result = ops.run('pd_rotation_curve',
            np.ascontiguousarray(mass[:, axes, axes]), d.qpos[:, pos:pos + 4], d.qvel[:, axes], d.time,
            *(state[field][:, index] for field in INPUTS[:8]), pd_law.timestep(m, d),
            enabled=state['enabled'][:, index], qfrc_applied=load[:, axes], device=device, **optional)
        changed['target_qpos'][:, index] = result.target_qpos
        changed['target_qvel'][:, index] = result.target_qvel
        changed['rotation_error'][:, index] = result.rotation_error
        changed['force'][:, index] = result.actuator_force
        changed['valid'][:, index] = result.valid
        qfrc[:, axes] += result.actuator_force
    return {'qfrc_actuator': qfrc}, changed
