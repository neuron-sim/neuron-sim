"""Force-stage member ``drive_torque_ripple``: cogging and current ripple added to the actuator force.

The shaft angle is ``actuator_length``. ``drive_torque_ripple_current`` is an input (``Options(initial=...)``
and ``Solver.write``); ``drive_torque_ripple_work`` holds the shaft work of the last step.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('pole_pairs', 'initial_phase', 'orders', 'cogging_amplitude', 'cogging_phase',
             'current_amplitude', 'current_phase')
INPUTS = ('current',)


def state(constants):
    return (('current', ('nu',), 'real'), ('work', ('nu',), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant: integer
    ``pole_pairs`` (nu,) and ``orders`` (nu, nh), all positive; ``cogging_amplitude``, ``cogging_phase``,
    ``current_amplitude`` and ``current_phase`` finite, of the shape of ``orders``; ``initial_phase`` finite,
    scalar, per actuator or per environment."""
    name, nu = 'drive_torque_ripple', model.nu
    if np.shape(constants['pole_pairs']) != (nu,):
        chain.refuse(name, f'constant pole_pairs must have shape ({nu},), got {np.shape(constants["pole_pairs"])}')
    chain.integer(name, 'pole_pairs', constants['pole_pairs'], (nu,), minimum=1, env=False)
    orders = np.shape(constants['orders'])
    if len(orders) != 2 or orders[0] != nu:
        chain.refuse(name, f'constant orders must have shape (nu, harmonics) = ({nu}, h), got shape {orders}')
    chain.integer(name, 'orders', constants['orders'], orders, minimum=1, env=False)
    for key in ('cogging_amplitude', 'cogging_phase', 'current_amplitude', 'current_phase'):
        chain.table(name, key, constants[key], orders)
    chain.constant(name, 'initial_phase', constants['initial_phase'], (nu,), env=nenv)


def apply(m, d, ctrl, force, state, *, pole_pairs, initial_phase, orders, cogging_amplitude, cogging_phase,
          current_amplitude, current_phase, device='reference'):
    dtype = d.qvel.dtype
    real = (np.asarray(value, dtype=dtype) for value in (cogging_amplitude, cogging_phase,
                                                          current_amplitude, current_phase))
    result = ops.run('drive_torque_ripple', d.actuator_moment, d.qvel, d.actuator_length, state['current'],
                     force['actuator_force'], np.asarray(pole_pairs), initial_phase, np.asarray(orders), *real,
                     np.asarray(m.opt.timestep, dtype=dtype), device=device)
    return {'actuator_force': result.actuator_force}, {'work': result.mechanical_work}
