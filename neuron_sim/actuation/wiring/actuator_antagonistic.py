"""Force-stage member ``actuator_antagonistic``: two tension-only drives on one joint system.

``pair`` names the two actuators (agonist, antagonist). Their tensions are solved implicitly with the
joint inertia ``M`` and ``qfrc_applied``; each pulls, so its actuator force is the negative tension and the
other actuators keep their force. ``actuator_antagonistic_differential`` is an input per environment
(``Options(initial=...)`` and ``Solver.write``). State ``actuator_antagonistic_tension``,
``actuator_antagonistic_active`` and ``actuator_antagonistic_delta_qvel``, the joint velocity change the
operator predicts for the pair alone (the step integrates with all forces itself).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.primitives.support import reference as _support

STAGE = 'force'
READS = ('M', 'qfrc_applied')
CONSTANTS = ('pair', 'rest_length', 'kp', 'kd')
OPTIONAL = ('preload', 'force_max')
INPUTS = ('differential',)


def state(constants):
    return (('differential', (1,), 'real'), ('tension', (2,), 'real'), ('active', (2,), 'bool'),
            ('delta_qvel', ('nv',), 'real'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    pair = np.asarray(constants['pair'])
    if (pair.shape != (2,) or pair.dtype.kind not in 'iu' or pair[0] == pair[1]
            or np.any((pair < 0) | (pair >= model.nu))):
        raise OptionsError('actuation Options.inserts: actuator_antagonistic needs pair, two distinct actuator indices')
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses them too,
    # with another message): branch constants broadcasting to (nenv, 2), finite in float32, kp and kd nonnegative,
    # force_max nonnegative (+inf allowed); preload finite, scalar or per environment
    name = 'actuator_antagonistic'
    chain.constant(name, 'rest_length', constants['rest_length'], (2,), env=nenv)
    for key in ('kp', 'kd'):
        chain.constant(name, key, constants[key], (2,), nonnegative=True, env=nenv)
    chain.constant(name, 'force_max', constants.get('force_max', np.inf), (2,), nonnegative=True, infinite='+',
                   env=nenv)
    preload = chain.values(name, 'preload', constants.get('preload', 0))
    rows = preload.shape[:1]
    if (preload.ndim > 2 or preload.shape[1:] not in ((), (1,))
            or (rows and nenv is not None and rows[0] not in (1, nenv))):
        chain.refuse(name, f'constant preload must be a scalar or one value per environment, got shape '
                           f'{preload.shape}')


def apply(m, d, ctrl, force, state, *, pair, rest_length, kp, kd, preload=0, device='reference', **optional):
    pair = np.asarray(pair)
    candidate = force['actuator_force']
    result = ops.run(
        'actuator_antagonistic', _support.full_m(m, d), d.actuator_moment[:, pair], d.actuator_length[:, pair],
        d.actuator_velocity[:, pair], rest_length, kp, kd, preload, state['differential'][:, 0],
        np.asarray(m.opt.timestep, dtype=candidate.dtype), qfrc_applied=d.qfrc_applied, **optional, device=device)
    after = candidate.copy()
    after[:, pair] = -result.tension
    return ({'actuator_force': after},
            {'tension': result.tension, 'active': result.active, 'delta_qvel': result.delta_qvel})
