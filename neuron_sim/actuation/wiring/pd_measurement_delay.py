"""PD law ``pd_measurement_delay``: coupled implicit joint PD on delayed, extrapolated joint measurements.

Every joint is a hinge or a slide. Each step records the simulation time, ``qpos`` and ``qvel`` in a
ring of ``capacity`` frames, then feeds back, per degree of freedom, the newest frame at least ``delay``
seconds old, extrapolated to now at its recorded velocity. A degree of freedom without such a frame, or
with one older than ``max_age``, gets no force. The law solves with the joint inertia ``M`` and the held
load (``qfrc_applied`` plus the joint loads of ordinary actuation) and adds its clipped force to
``qfrc_actuator``. Constants ``capacity`` and ``delay`` (seconds, scalar or per degree of freedom);
optional ``max_age``, ``force_min``, ``force_max``. Inputs per degree of freedom
(``ImplicitPD(initial=...)`` and ``Solver.write``): ``pd_measurement_delay_target_qpos``,
``_target_qvel``, ``_kp``, ``_kd`` and ``_enabled``. State ``pd_measurement_delay_ring`` (capacity,
1 + 2 nv), ``_cursor`` and ``_length`` (carried from step to step; zero is an empty ring), the frame used
``_index``, ``_measurement_time``, ``_measured_qpos``, ``_measured_qvel``, ``_stale``, ``_valid``, the
extrapolated ``_feedback_qpos``, ``_feedback_qvel``, and ``_force``, ``_unlimited_force``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.pd.pd_measurement_delay.reference import History
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'qpos', 'qfrc_applied', 'time')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('capacity', 'delay')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('max_age', 'force_min', 'force_max')
INPUTS = ('target_qpos', 'target_qvel', 'kp', 'kd', 'enabled')
RESULTS = ('measurement_time', 'measured_qpos', 'measured_qvel', 'feedback_qpos', 'feedback_qvel',
           'unlimited_force')


def frame(model):
    """Width of one recorded frame: time, qpos and qvel."""
    return 1 + 2 * model.nv


def state(constants):
    capacity = int(constants['capacity'])
    return (*((field, ('nv',), 'real') for field in INPUTS[:4]), ('enabled', ('nv',), 'bool'),
            ('ring', (capacity, frame), 'real'), ('cursor', (1,), 'int'), ('length', (1,), 'int'),
            ('index', ('nv',), 'int'), *((field, ('nv',), 'real') for field in RESULTS),
            ('stale', ('nv',), 'bool'), ('valid', ('nv',), 'bool'), ('force', ('nv',), 'real'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    pd_law.joint_space(model, 'pd_measurement_delay')
    if int(constants['capacity']) < 1:
        raise OptionsError('actuation Options.pd_law: pd_law pd_measurement_delay needs a positive capacity')
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses them too,
    # with other messages)
    name = 'pd_measurement_delay'
    shape = (model.nv,)
    chain.constant(name, 'delay', constants['delay'], shape, nonnegative=True, env=nenv)
    chain.constant(name, 'max_age', constants.get('max_age', np.inf), shape, nonnegative=True, infinite='+',
                   env=nenv)
    chain.ordered(name, 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf))


def apply(m, d, state, *, capacity, delay, device='reference', **optional):
    result = ops.run('pd_measurement_delay',
        pd_law.inertia(m, d), d.qpos, d.qvel, state['target_qpos'], state['target_qvel'], state['kp'], state['kd'],
        pd_law.held_load(d), pd_law.timestep(m, d), d.time, delay,
        History(state['ring'], state['cursor'][:, 0], state['length'][:, 0]), enabled=state['enabled'],
        device=device, **optional)
    changed = {field: getattr(result, field) for field in RESULTS}
    changed.update(ring=result.history.ring, cursor=result.history.cursor, length=result.history.length,
                   index=result.index, stale=result.stale, valid=result.valid, force=result.actuator_force)
    return {'qfrc_actuator': d.qfrc_actuator + result.actuator_force}, changed
