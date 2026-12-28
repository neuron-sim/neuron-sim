"""Force-stage member ``drive_flux_curve``: DC windings with a tabulated saturating flux linkage.

The law actuator force is the commanded terminal voltage (as for ``motor_current``). Each winding's
flux linkage advances by the voltage balance over the step; its current follows from the flux through
the strictly increasing ``current_table`` / ``flux_table`` curve (final knot axis, broadcast over
actuators), and the force is ``torque_constant * current``. An environment with an invalid curve gets
zero force. State ``drive_flux_curve_flux`` (fed back on the next step; the starting flux goes in
``Options(initial=...)``), ``_current``, ``_magnetic_energy`` and ``_bad``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('resistance', 'current_table', 'flux_table', 'emf_constant', 'torque_constant')


def state(constants):
    return (('flux', ('nu',), 'real'), ('current', ('nu',), 'real'), ('magnetic_energy', ('nu',), 'real'),
            ('bad', (1,), 'bool'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant:
    ``resistance`` finite and nonnegative, ``emf_constant`` and ``torque_constant`` finite, each scalar, per
    actuator or per environment; ``current_table`` and ``flux_table`` with the same number (at least two) of
    knots on their last axis, broadcasting to (nu, knots) or (nenv, nu, knots), finite and strictly increasing.
    The operator would instead zero every environment with such a table and only set ``bad``."""
    name, nu = 'drive_flux_curve', model.nu
    chain.constant(name, 'resistance', constants['resistance'], (nu,), nonnegative=True, env=nenv)
    for key in ('emf_constant', 'torque_constant'):
        chain.constant(name, key, constants[key], (nu,), env=nenv)
    knots = np.shape(constants['current_table'])[-1:]
    if not knots or knots[0] < 2 or np.shape(constants['flux_table'])[-1:] != knots:
        chain.refuse(name, f'constants current_table and flux_table need the same number (at least two) of knots '
                           f'on their last axis, got shapes {np.shape(constants["current_table"])} and '
                           f'{np.shape(constants["flux_table"])}')
    for key in ('current_table', 'flux_table'):
        chain.increasing(name, key, chain.constant(name, key, constants[key], (nu, knots[0]), env=nenv))


def apply(m, d, ctrl, force, state, *, resistance, current_table, flux_table, emf_constant, torque_constant,
          device='reference'):
    voltage = force['actuator_force']
    result = ops.run('drive_flux_curve', d.actuator_moment, d.qvel, state['flux'], voltage, resistance,
                     np.asarray(current_table), np.asarray(flux_table), timestep(m, voltage.dtype), emf_constant,
                     torque_constant, device=device)
    return ({'actuator_force': result.actuator_force},
            {'flux': result.flux, 'current': result.current, 'magnetic_energy': result.magnetic_energy,
             'bad': result.bad_env})
