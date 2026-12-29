"""Force-stage member ``drive_overload_budget``: an I^2-t overload reserve that limits motor current.

The requested current of each actuator is its law force over ``torque_constant`` (zero where the
constant is zero). Above ``rated_current`` the drive spends its reserve (``capacity``, A^2 s) and may
reach ``peak_current``; below it the reserve recovers at ``recovery``. The force becomes
``torque_constant * current``. State ``drive_overload_budget_spent`` (reserve used, ``capacity`` minus the
reserve; zero: full reserve) is fed back on the next step; ``_current_limit``, ``_current`` and
``_limited`` report the step.
"""

import numpy as np

from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import parameters, timestep

STAGE = 'force'
READS = ()
CONSTANTS = ('rated_current', 'peak_current', 'capacity', 'recovery', 'torque_constant')
OPTIONAL = ('enabled',)


def state(constants):
    return (('spent', ('nu',), 'real'), ('current_limit', ('nu',), 'real'), ('current', ('nu',), 'real'),
            ('limited', ('nu',), 'bool'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant: all finite
    and nonnegative; ``capacity`` and ``torque_constant`` scalar or per actuator (no environment axis),
    ``rated_current``, ``peak_current`` and ``recovery`` also per environment; ``peak_current >= rated_current``."""
    name, shape = 'drive_overload_budget', (model.nu,)
    for key in ('capacity', 'torque_constant'):
        chain.constant(name, key, constants[key], shape, nonnegative=True, env=False)
    rated, peak, _ = (chain.constant(name, key, constants[key], shape, nonnegative=True, env=nenv)
                      for key in ('rated_current', 'peak_current', 'recovery'))
    chain.ordered(name, 'rated_current', rated, 'peak_current', peak)
    # what the reference refuses at the step (reference.py:37, enabled broadcasting to (nenv, nu)), refused here for
    # every device (the kernel's bind too, with another message); apply casts it to boolean
    chain.constant(name, 'enabled', np.asarray(constants.get('enabled', True), dtype=bool), shape, env=nenv)


def apply(m, d, ctrl, force, state, *, capacity, torque_constant, enabled=True, device='reference', **constants):
    candidate = force['actuator_force']
    dtype, nu = candidate.dtype, candidate.shape[1]
    capacity, constant = parameters(dtype, (nu,), capacity, torque_constant)
    requested = np.divide(candidate, constant, out=np.zeros_like(candidate), where=constant != 0)
    result = chain.run(
        'drive_overload_budget', capacity - state['spent'], requested, timestep(m, dtype), capacity=capacity,
        torque_constant=constant, enabled=np.asarray(enabled, dtype=bool), device=device, **constants)
    return ({'actuator_force': result.actuator_force},
            {'spent': capacity - result.budget, 'current_limit': result.current_limit, 'current': result.current,
             'limited': result.limited})
