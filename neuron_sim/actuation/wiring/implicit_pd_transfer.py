"""PD law ``implicit_pd_transfer``: transmission PD with a primary and a standby drive per actuator.

Each actuator has two drives, primary first; the first available one with positive ``gain`` times
derating delivers the force. On a change the new drive starts from the last delivered force (bumpless
transfer). Activation follows the PD demand with a first-order lag ``tau`` and is limited by range and
slew. The law solves with the joint inertia ``M`` and the held load (``qfrc_applied`` plus the joint
loads of the actuators it does not drive). The enabled actuators get the law's force in place of their
ordinary force; ``qfrc_actuator`` is recomputed through the standard transmission with the model's tendon
and joint force limits and gravity compensation (``pd_law.replace_forces``). Constants ``gain``
and ``tau`` (scalar or (nu, 2)); optional ``act_min``, ``act_max``, ``rate_down``, ``rate_up``. Inputs
(``ImplicitPD(initial=...)`` and ``Solver.write``): per actuator ``implicit_pd_transfer_target_length``,
``_target_velocity``, ``_kp``, ``_kd`` and ``_enabled`` (false: the actuator keeps its ordinary force
and the law treats both its drives as unavailable); per drive (nu, 2) ``_available`` and ``_derating``
(in [0, 1]). An actuator in a group turned off by ``opt.disableactuator`` is never enabled: it gives
zero force, as in ordinary actuation. State per drive ``implicit_pd_transfer_act`` and ``_active``
(carried from step to step), ``_initial_act``; per actuator ``_force`` (the delivered force, the start
of the next transfer) and ``_unlimited_force``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'actuator_length', 'actuator_velocity', 'qfrc_applied')
WRITES = ('actuator_force', 'qfrc_actuator')
CONSTANTS = ('gain', 'tau')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('act_min', 'act_max', 'rate_down', 'rate_up')
INPUTS = ('target_length', 'target_velocity', 'kp', 'kd', 'enabled', 'available', 'derating')


def state(constants):
    return (*((field, ('nu',), 'real') for field in INPUTS[:4]), ('enabled', ('nu',), 'bool'),
            ('available', ('nu', 2), 'bool'), ('derating', ('nu', 2), 'real'), ('act', ('nu', 2), 'real'),
            ('active', ('nu', 2), 'bool'), ('initial_act', ('nu', 2), 'real'), ('force', ('nu',), 'real'),
            ('unlimited_force', ('nu',), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the law cannot run with when the step is declared: ``gain`` and ``tau`` finite and
    nonnegative, ``act_min <= 0 <= act_max``, nonnegative rates; each scalar or per drive (nu, 2), with at most
    one leading environment axis of ``nenv`` rows."""
    from neuron_sim.errors import OptionsError

    shape = (len(pd_law.outputs(model)), 2)
    for key in CONSTANTS:
        chain.constant('implicit_pd_transfer', key, constants[key], shape, nonnegative=True, env=nenv)
    for key, sign in (('rate_down', '+'), ('rate_up', '+')):
        chain.constant('implicit_pd_transfer', key, constants.get(key, np.inf), shape, nonnegative=True,
                       infinite=sign, env=nenv)
    for key, sign in (('act_min', '-'), ('act_max', '+')):
        default = -np.inf if sign == '-' else np.inf
        value = chain.constant('implicit_pd_transfer', key, constants.get(key, default), shape, infinite=sign,
                               env=nenv)
        bad = value > 0 if sign == '-' else value < 0
        if bad.any():
            side = 'at most' if sign == '-' else 'at least'
            raise OptionsError(f'actuation Options.pd_law: implicit_pd_transfer constant {key} must be {side} zero '
                               '(the '
                               f'activation range must include zero), got {value[bad].flat[0]!r}')


def apply(m, d, state, *, gain, tau, device='reference', **limits):
    slots = pd_law.outputs(m)
    # actuators of disabled groups give no force, so the law does not count on them
    enabled = state['enabled'] & pd_law.switched_on(m)
    result = ops.run('implicit_pd_transfer',
        pd_law.inertia(m, d), d.actuator_moment[:, slots], d.actuator_length[:, slots],
        d.actuator_velocity[:, slots], state['target_length'], state['target_velocity'], state['kp'], state['kd'],
        pd_law.timestep(m, d), available=state['available'] & enabled[..., None], derating=state['derating'],
        gain=gain, act=state['act'], active=state['active'], previous_force=state['force'], tau=tau,
        qfrc_applied=pd_law.actuator_load(m, d, enabled, device), device=device, **limits)
    return (pd_law.replace_forces(m, d, enabled, result.actuator_force, device),
            {'act': result.act, 'active': result.active, 'initial_act': result.initial_act,
             'force': result.actuator_force, 'unlimited_force': result.unlimited_force})
