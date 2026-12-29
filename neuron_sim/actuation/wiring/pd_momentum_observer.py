"""PD law ``pd_momentum_observer``: coupled implicit joint PD with a momentum disturbance observer.

Every joint is a hinge or a slide. The law compares the measured momentum ``M @ qvel`` with the momentum
it predicted at the previous step from its own force and the known load, filters the difference into a
disturbance estimate, and compensates it in the joint PD. It solves with the joint inertia ``M`` and the
known load (``qfrc_applied`` plus the joint loads of ordinary actuation, minus ``qfrc_bias``) and adds
its clipped force to ``qfrc_actuator``. Constant ``time_constant`` (seconds; zero: no filtering);
optional ``compensation_limit``, ``force_min``, ``force_max`` and ``observing`` (false: PD only). Inputs
per degree of freedom (``ImplicitPD(initial=...)`` and ``Solver.write``):
``pd_momentum_observer_target_qpos``, ``_target_qvel``, ``_kp``, ``_kd`` and ``_enabled`` (false: no
force, the observer starts again). State carried from step to step: ``pd_momentum_observer_prediction``,
``_elapsed`` (per environment), ``_estimate`` and ``_observed`` (all zero: the observer starts from the
measured momentum, as after ``Solver.reset``); further ``_momentum``, ``_residual``, ``_compensation``,
``_unlimited_force`` and ``_force``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.pd.pd_momentum_observer.reference import History
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'qpos', 'qfrc_applied', 'qfrc_bias')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('time_constant',)
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('compensation_limit', 'force_min', 'force_max', 'observing')
INPUTS = ('target_qpos', 'target_qvel', 'kp', 'kd', 'enabled')


def state(constants):
    return (*((field, ('nv',), 'real') for field in INPUTS[:4]), ('enabled', ('nv',), 'bool'),
            ('prediction', ('nv',), 'real'), ('elapsed', (1,), 'real'), ('estimate', ('nv',), 'real'),
            ('observed', ('nv',), 'bool'), ('momentum', ('nv',), 'real'), ('residual', ('nv',), 'real'),
            ('compensation', ('nv',), 'real'), ('unlimited_force', ('nv',), 'real'), ('force', ('nv',), 'real'))


def check(model, constants, nenv=None):
    pd_law.joint_space(model, 'pd_momentum_observer')
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses them too,
    # with other messages)
    name = 'pd_momentum_observer'
    shape = (model.nv,)
    chain.constant(name, 'time_constant', constants['time_constant'], shape, nonnegative=True, env=nenv)
    chain.constant(name, 'compensation_limit', constants.get('compensation_limit', np.inf), shape,
                   nonnegative=True, infinite='+', env=nenv)
    chain.bracket(name, 'force_min', constants.get('force_min', -np.inf), 'force_max',
                  constants.get('force_max', np.inf))


def apply(m, d, state, *, time_constant, device='reference', **optional):
    history = History(state['prediction'], state['elapsed'], state['estimate'], state['observed'])
    result = ops.run('pd_momentum_observer',
        pd_law.inertia(m, d), d.qpos, d.qvel, state['target_qpos'], state['target_qvel'], state['kp'],
        state['kd'], pd_law.timestep(m, d), time_constant, history, qfrc_applied=pd_law.held_load(d),
        qfrc_bias=d.qfrc_bias, enabled=state['enabled'], device=device, **optional)
    following = result.history
    return ({'qfrc_actuator': d.qfrc_actuator + result.qfrc_actuator},
            {'prediction': following.prediction, 'elapsed': following.timestep, 'estimate': following.estimate,
             'observed': following.valid, 'momentum': result.momentum, 'residual': result.residual,
             'compensation': result.compensation, 'unlimited_force': result.unlimited_force,
             'force': result.qfrc_actuator})
