"""Force-stage member ``actuator_flux_feedback``: DC windings with temperature-dependent magnet flux.

The law actuator force is the commanded terminal voltage (as for ``motor_current``). Input
``actuator_flux_feedback_temperature`` (winding temperature in degrees Celsius per actuator,
``Options(initial=...)`` and ``Solver.write``) sets the flux; heat above ``demag_onset`` removes flux
for good. The force is ``flux * current``. State ``actuator_flux_feedback_current`` (fed back on the
next step), ``_flux_loss`` (one minus the retained flux fraction; zero at the start, so the magnets start
whole), ``_flux``, ``_shaft_power`` and ``_copper_loss``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import check_winding, parameters, timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('resistance', 'inductance', 'voltage_limit', 'current_limit', 'nominal_flux', 'flux_range',
             'reference_temperature', 'temperature_coeff', 'demag_onset', 'demag_coeff')
INPUTS = ('temperature',)
MOTOR = ('resistance', 'inductance', 'voltage_limit', 'current_limit', 'nominal_flux', 'reference_temperature',
         'temperature_coeff', 'demag_onset', 'demag_coeff')


def state(constants):
    return (('temperature', ('nu',), 'real'), ('current', ('nu',), 'real'), ('flux_loss', ('nu',), 'real'),
            ('flux', ('nu',), 'real'), ('shaft_power', ('nu',), 'real'), ('copper_loss', ('nu',), 'real'))


def check(model, constants):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant; each finite
    and scalar or per actuator, with no environment axis: ``resistance`` positive; ``inductance``,
    ``voltage_limit``, ``current_limit``, ``nominal_flux`` and ``demag_coeff`` nonnegative; ``flux_range``
    (nu, 2) with ``0 <= lower <= upper``."""
    name, shape = 'actuator_flux_feedback', (model.nu,)
    check_winding(name, constants, model.nu, ('resistance', 'inductance', 'voltage_limit', 'current_limit'))
    for key in ('nominal_flux', 'demag_coeff'):
        chain.constant(name, key, constants[key], shape, nonnegative=True, env=False)
    for key in ('reference_temperature', 'temperature_coeff', 'demag_onset'):
        chain.constant(name, key, constants[key], shape, env=False)
    flux_range = np.broadcast_to(chain.constant(name, 'flux_range', constants['flux_range'], (model.nu, 2),
                                                nonnegative=True, env=False), (model.nu, 2))
    chain.ordered(name, 'flux_range[:, 0]', flux_range[:, 0], 'flux_range[:, 1]', flux_range[:, 1])


def apply(m, d, ctrl, force, state, *, flux_range, device='reference', **constants):
    voltage = force['actuator_force']
    dtype, nu = voltage.dtype, voltage.shape[1]
    motor = dict(zip(MOTOR, parameters(dtype, (nu,), *(constants[name] for name in MOTOR)), strict=True))
    (flux_range,) = parameters(dtype, (nu, 2), flux_range)
    one = dtype.type(1)
    result = ops.run('actuator_flux_feedback', d.actuator_moment, d.qvel, voltage, state['current'],
                     state['temperature'], one - state['flux_loss'], timestep(m, dtype), flux_range=flux_range, **motor,
                     device=device)
    return ({'actuator_force': result.actuator_force},
            {'current': result.history, 'flux_loss': one - result.retention, 'flux': result.flux,
             'shaft_power': result.shaft_power, 'copper_loss': result.copper_loss})
