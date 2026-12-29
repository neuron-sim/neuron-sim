"""PD law ``pd_gain_transition``: coupled implicit joint PD that blends without a jump when gains change.

Every joint is a hinge or a slide. When the gains of a degree of freedom change or it is enabled again,
the law matches its feedback to the last delivered force and lets the offset decay to zero over the
input duration. It solves with the joint inertia ``M`` and the held load (``qfrc_applied`` plus the joint
loads of ordinary actuation) and adds its clipped force to ``qfrc_actuator``. Optional constants
``force_min``, ``force_max``. Inputs per degree of freedom (``ImplicitPD(initial=...)`` and
``Solver.write``): ``pd_gain_transition_target_qpos``, ``_target_qvel``, ``_kp``, ``_kd``, ``_enabled``
and ``_duration`` (seconds; zero switches at once). State carried from step to step:
``pd_gain_transition_last_kp``, ``_last_kd``, ``_last_enabled``, ``_last_force``, ``_bias``,
``_remaining`` and ``_started`` (false: the next step starts cold, without a transition, as after
``Solver.reset``); further ``_applied_bias``, ``_unlimited_force`` and ``_force``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.pd.pd_gain_transition.reference import History
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'qpos', 'qfrc_applied')
WRITES = ('qfrc_actuator',)
CONSTANTS = ()
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('force_min', 'force_max')
INPUTS = ('target_qpos', 'target_qvel', 'kp', 'kd', 'enabled', 'duration')


def state(constants):
    return (*((field, ('nv',), 'real') for field in INPUTS[:4]), ('enabled', ('nv',), 'bool'),
            ('duration', ('nv',), 'real'), ('last_kp', ('nv',), 'real'), ('last_kd', ('nv',), 'real'),
            ('last_enabled', ('nv',), 'bool'), ('last_force', ('nv',), 'real'), ('bias', ('nv',), 'real'),
            ('remaining', ('nv',), 'real'), ('started', (1,), 'bool'), ('applied_bias', ('nv',), 'real'),
            ('unlimited_force', ('nv',), 'real'), ('force', ('nv',), 'real'))


def check(model, constants):
    pd_law.joint_space(model, 'pd_gain_transition')
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses it too,
    # with another message)
    chain.bracket('pd_gain_transition', 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf))


def apply(m, d, state, *, device='reference', **optional):
    started = state['started']
    history = History(state['last_kp'], state['last_kd'], started & state['last_enabled'], state['last_force'],
                      state['bias'], state['remaining'])
    result = ops.run('pd_gain_transition',
        pd_law.inertia(m, d), d.qpos, d.qvel, state['target_qpos'], state['target_qvel'], state['kp'],
        state['kd'], pd_law.held_load(d), pd_law.timestep(m, d),
        np.where(started, state['duration'], 0).astype(state['duration'].dtype), history,
        enabled=state['enabled'], device=device, **optional)
    following = result.history
    changed = {'last_kp': following.kp, 'last_kd': following.kd, 'last_enabled': following.enabled,
               'last_force': following.actuator_force, 'bias': following.bias, 'remaining': following.remaining,
               'started': np.ones_like(started), 'applied_bias': result.bias,
               'unlimited_force': result.unlimited_force, 'force': result.actuator_force}
    return {'qfrc_actuator': d.qfrc_actuator + result.actuator_force}, changed
