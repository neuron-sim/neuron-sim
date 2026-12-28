"""Force-stage member ``drive_presliding``: presliding friction with a Stribeck limit at the actuator side.

The command of each drive is the actuator force of the law; the friction force is subtracted from it.
Actuators that ``enabled`` switches off keep their force. State ``drive_presliding_displacement`` (the
bristle displacement, fed back on the next step; starting values with ``Options(initial=...)``) and
``drive_presliding_friction_force``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('stiffness', 'static_friction', 'dynamic_friction', 'stribeck_velocity', 'viscous')
OPTIONAL = ('enabled',)


def state(constants):
    return (('displacement', ('nu',), 'real'), ('friction_force', ('nu',), 'real'))


def check_friction(name, constants, nu):
    """Refuse friction constants of the insert ``name`` that the operator refuses: each finite and scalar or per
    actuator (no environment axis); ``stiffness`` and ``stribeck_velocity`` positive, ``viscous`` nonnegative and
    ``static_friction >= dynamic_friction >= 0``."""
    for key in ('stiffness', 'stribeck_velocity'):
        chain.constant(name, key, constants[key], (nu,), positive=True, env=False)
    chain.constant(name, 'viscous', constants['viscous'], (nu,), nonnegative=True, env=False)
    dynamic = chain.constant(name, 'dynamic_friction', constants['dynamic_friction'], (nu,), nonnegative=True,
                             env=False)
    static = chain.constant(name, 'static_friction', constants['static_friction'], (nu,), env=False)
    chain.ordered(name, 'dynamic_friction', dynamic, 'static_friction', static)


def check(model, constants):
    """Refuse constants the insert cannot run with when the step is declared (``check_friction``)."""
    check_friction('drive_presliding', constants, model.nu)


def apply(m, d, ctrl, force, state, *, stiffness, static_friction, dynamic_friction, stribeck_velocity, viscous,
          enabled=True, device='reference'):
    candidate = force['actuator_force']
    dtype, nu = candidate.dtype, candidate.shape[1]
    model = (np.array(np.broadcast_to(np.asarray(value, dtype=dtype), (nu,)))
             for value in (stiffness, static_friction, dynamic_friction, stribeck_velocity, viscous))
    mask = np.broadcast_to(np.asarray(enabled, dtype=bool), candidate.shape)
    result = ops.run('drive_presliding', d.actuator_moment, d.qvel, candidate, state['displacement'],
                     np.asarray(m.opt.timestep, dtype=dtype), *model, enabled=mask, device=device)
    return ({'actuator_force': np.where(mask, result.actuator_force, candidate)},
            {'displacement': result.displacement, 'friction_force': result.friction_force})
