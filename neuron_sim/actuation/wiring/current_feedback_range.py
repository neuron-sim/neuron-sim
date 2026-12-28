"""Force-stage member ``current_feedback_range``: two-range quantized current sensing in a PI winding loop.

The target current of each actuator is its law force over ``torque_constant`` (zero where the constant
is zero); the back EMF is ``torque_constant * actuator_velocity``. The winding current is sampled by a
two-range converter with hysteresis (``thresholds``, ``zero``, ``gain``, ``max_code``), a PI controller
(``kp``, ``ki``, ``voltage_limit``) sets the voltage and the RL winding (``resistance``, ``inductance``)
advances over the step; the force becomes ``torque_constant * current``. State
``current_feedback_range_current``, ``_wide`` and ``_integral`` (volts; fed back on the next step),
``_code`` (-1 on an invalid row), ``_measured``, ``_voltage``, ``_saturated``, ``_limited`` and ``_valid``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import parameters, timestep

STAGE = 'force'
READS = ()
CONSTANTS = ('thresholds', 'zero', 'gain', 'max_code', 'kp', 'ki', 'voltage_limit', 'resistance', 'inductance',
             'torque_constant')


def state(constants):
    return (('current', ('nu',), 'real'), ('wide', ('nu',), 'bool'), ('integral', ('nu',), 'real'),
            ('code', ('nu',), 'int'), ('measured', ('nu',), 'real'), ('voltage', ('nu',), 'real'),
            ('saturated', ('nu',), 'bool'), ('limited', ('nu',), 'bool'), ('valid', (1,), 'bool'))


def check(model, constants, dtype=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant: every
    setting scalar or per actuator with no environment axis; ``kp``, ``ki``, ``voltage_limit``, ``inductance``
    finite and nonnegative, ``resistance`` positive, ``torque_constant`` finite; ``thresholds`` (nu, 2)
    nonnegative with low below high; ``gain`` (nu, 2, 2) positive; integer ``zero`` (nu, 2) and ``max_code``
    (nu,) with ``0 < zero < max_code <= 2**nmant`` of the Sim precision (float32 when ``dtype`` is not given)."""
    name, nu = 'current_feedback_range', model.nu
    for key in ('kp', 'ki', 'voltage_limit', 'inductance'):
        chain.constant(name, key, constants[key], (nu,), nonnegative=True, env=False)
    chain.constant(name, 'resistance', constants['resistance'], (nu,), positive=True, env=False)
    chain.constant(name, 'torque_constant', constants['torque_constant'], (nu,), env=False)
    thresholds = np.broadcast_to(chain.constant(name, 'thresholds', constants['thresholds'], (nu, 2),
                                                nonnegative=True, env=False), (nu, 2))
    chain.ordered(name, 'thresholds[:, 0]', thresholds[:, 0], 'thresholds[:, 1]', thresholds[:, 1], strict=True)
    chain.constant(name, 'gain', constants['gain'], (nu, 2, 2), positive=True, env=False)
    limit = 2 ** np.finfo(np.float32 if dtype is None else dtype).nmant
    max_code = np.broadcast_to(chain.integer(name, 'max_code', constants['max_code'], (nu,), maximum=limit,
                                             env=False), (nu,))
    zero = np.broadcast_to(chain.integer(name, 'zero', constants['zero'], (nu, 2), minimum=1, env=False), (nu, 2))
    if np.any(zero >= max_code[:, None]):
        chain.refuse(name, f'constant zero must be below max_code, got zero={constants["zero"]!r}, '
                           f'max_code={constants["max_code"]!r}')


def apply(m, d, ctrl, force, state, *, thresholds, zero, gain, max_code, kp, ki, voltage_limit, resistance,
          inductance, torque_constant, device='reference'):
    candidate = force['actuator_force']
    dtype, nu = candidate.dtype, candidate.shape[1]
    kp, ki, voltage_limit, resistance, inductance, constant = parameters(
        dtype, (nu,), kp, ki, voltage_limit, resistance, inductance, torque_constant)
    (thresholds,) = parameters(dtype, (nu, 2), thresholds)
    (gain,) = parameters(dtype, (nu, 2, 2), gain)
    zero = np.array(np.broadcast_to(np.asarray(zero), (nu, 2)))
    max_code = np.array(np.broadcast_to(np.asarray(max_code), (nu,)))
    target = np.divide(candidate, constant, out=np.zeros_like(candidate), where=constant != 0)
    result = ops.run(
        'current_feedback_range', state['current'], state['wide'], state['integral'], target,
        constant * d.actuator_velocity, timestep(m, dtype), thresholds=thresholds, zero=zero, gain=gain,
        max_code=max_code, kp=kp, ki=ki, voltage_limit=voltage_limit, resistance=resistance, inductance=inductance,
        device=device)
    return ({'actuator_force': constant * result.current},
            {'current': result.current, 'wide': result.wide, 'integral': result.integral, 'code': result.code,
             'measured': result.measured, 'voltage': result.voltage, 'saturated': result.saturated,
             'limited': result.limited, 'valid': result.valid})
