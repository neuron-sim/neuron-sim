"""Force-stage member ``motor_current``: a DC motor winding driven by the law output as voltage.

The law actuator force is the commanded terminal voltage of each actuator's winding (``actuator_force =
gain * ctrl`` makes ``ctrl`` the voltage for a unit-gain motor actuator). The winding current, advanced
at the step's speed over one timestep, gives the force ``torque_constant * current``. State
``motor_current_current`` (fed back on the next step), ``_power`` (terminal electrical power) and
``_loss`` (winding heat).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('resistance', 'inductance', 'torque_constant', 'voltage_limit', 'current_limit')


def parameters(dtype, shape, *values):
    """Motor parameters as independent arrays of ``shape`` in the step's precision."""
    return tuple(np.array(np.broadcast_to(np.asarray(value, dtype=dtype), shape)) for value in values)


def timestep(m, dtype):
    return np.asarray(m.opt.timestep, dtype=dtype)


def state(constants):
    return (('current', ('nu',), 'real'), ('power', ('nu',), 'real'), ('loss', ('nu',), 'real'))


WINDING = {'resistance': dict(positive=True), 'inductance': dict(nonnegative=True), 'torque_constant': {},
           'voltage_limit': dict(nonnegative=True), 'current_limit': dict(nonnegative=True)}


def check_winding(name, constants, nu, keys=tuple(WINDING)):
    """Refuse winding constants of the insert ``name`` that ``motor_current`` refuses: each finite in float32 and
    scalar or per actuator (no environment axis: the insert passes (nu,) arrays); ``resistance`` positive,
    ``inductance``, ``voltage_limit`` and ``current_limit`` nonnegative. Raises ``ns.errors.OptionsError``."""
    for key in keys:
        chain.constant(name, key, constants[key], (nu,), env=False, **WINDING[key])


def check(model, constants):
    """Refuse winding constants at attach (``check_winding``), not at the first step."""
    check_winding('motor_current', constants, model.nu)


def apply(m, d, ctrl, force, state, *, resistance, inductance, torque_constant, voltage_limit, current_limit,
          device='reference'):
    voltage = force['actuator_force']
    dtype, nu = voltage.dtype, voltage.shape[1]
    params = parameters(dtype, (nu,), resistance, inductance, torque_constant, voltage_limit, current_limit)
    result = ops.run('motor_current', d.actuator_moment, d.qvel, voltage, state['current'], timestep(m, dtype), *params,
                     device=device)
    return ({'actuator_force': result.actuator_force},
            {'current': result.history, 'power': result.electrical_power, 'loss': result.copper_loss})
