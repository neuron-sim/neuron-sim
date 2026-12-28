"""PD law ``pd_rotation_slew``: a rate- and acceleration-limited ball-joint reference, then implicit ball-joint PD.

The model has at least one ball joint. For each ball joint, in joint order, the law moves its reference
orientation from the last one toward the commanded orientation along the shortest arc in the parent
frame, within the angular speed and acceleration bounds, and drives the joint quaternion toward it with
the 3x3 block of the joint inertia ``M`` at the joint's degrees of freedom and the held load there
(``qfrc_applied`` plus the joint loads of ordinary actuation); its torque, in the joint's local axes, is
added to ``qfrc_actuator`` at those degrees of freedom. Constants ``velocity_max`` and
``acceleration_max`` (bounds on the norms; scalar or per environment); optional ``force_min``,
``force_max`` (scalar or per axis). Inputs per ball joint (``ImplicitPD(initial=...)`` and
``Solver.write``): ``pd_rotation_slew_command`` (a nonzero wxyz quaternion; give it before the first
step), ``_kp``, ``_kd`` and ``_enabled`` (per axis; the reference moves regardless). State carried from step
to step: ``pd_rotation_slew_previous_qpos``, ``_previous_qvel`` (the last reference and its parent-frame
angular velocity) and ``_started`` (false: the reference starts at the measured orientation at rest, as
after ``Solver.reset``); further ``_rotation_error``, ``_force`` and ``_valid``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, implicit_pd_ball, pd_law

READS = ('M', 'qpos', 'qfrc_applied')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('velocity_max', 'acceleration_max')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('command', 'kp', 'kd', 'enabled')


def state(constants):
    count = implicit_pd_ball._count
    return (('command', (count, 4), 'real'), ('kp', (count, 3), 'real'), ('kd', (count, 3), 'real'),
            ('enabled', (count, 3), 'bool'), ('previous_qpos', (count, 4), 'real'),
            ('previous_qvel', (count, 3), 'real'), ('started', (1,), 'bool'), ('rotation_error', (count, 3), 'real'),
            ('force', (count, 3), 'real'), ('valid', (count, 3), 'bool'))


def check(model, constants):
    from neuron_sim.errors import OptionsError

    if not implicit_pd_ball._count(model):
        raise OptionsError('actuation Options.pd_law: pd_law pd_rotation_slew needs a model with a ball joint')
    # what the reference refuses at the step, refused here for every device (the kernel does not check them)
    name = 'pd_rotation_slew'
    for key in ('velocity_max', 'acceleration_max'):
        chain.values(name, key, constants[key], nonnegative=True)
    chain.bracket(name, 'force_min', constants.get('force_min', -np.inf), 'force_max', constants.get('force_max', np.inf))


def apply(m, d, state, *, velocity_max, acceleration_max, device='reference', **optional):
    mass, load = pd_law.inertia(m, d), pd_law.held_load(d)
    qfrc = d.qfrc_actuator.copy()
    cold = ~state['started'][:, 0]
    changed = {field: np.zeros_like(state[field]) for field in
               ('previous_qpos', 'previous_qvel', 'rotation_error', 'force', 'valid')}
    for index, joint in enumerate(implicit_pd_ball._balls(m)):
        pos, dof = int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint])
        axes = slice(dof, dof + 3)
        result = ops.run('pd_rotation_slew',
            np.ascontiguousarray(mass[:, axes, axes]), d.qpos[:, pos:pos + 4], d.qvel[:, axes],
            state['command'][:, index], state['previous_qpos'][:, index], state['previous_qvel'][:, index],
            state['kp'][:, index], state['kd'][:, index], pd_law.timestep(m, d), velocity_max, acceleration_max,
            reset=cold, enabled=state['enabled'][:, index], qfrc_applied=load[:, axes], device=device, **optional)
        changed['previous_qpos'][:, index], changed['previous_qvel'][:, index] = result.history
        changed['rotation_error'][:, index] = result.rotation_error
        changed['force'][:, index] = result.actuator_force
        changed['valid'][:, index] = result.valid
        qfrc[:, axes] += result.actuator_force
    changed['started'] = np.ones_like(state['started'])
    return {'qfrc_actuator': qfrc}, changed
