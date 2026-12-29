"""Force-stage member ``current_gain_schedule``: PI current control with gains scheduled on speed and heat.

The target current of each actuator is its law force over ``torque_constant`` (zero where the constant
is zero). The PI gains are interpolated from ``kp_table`` and ``ki_table`` over ``speed_grid`` (absolute
actuator speed) and ``temperature_grid``; input ``current_gain_schedule_temperature`` (degrees Celsius per
actuator, ``Options(initial=...)`` and ``Solver.write``) is the winding temperature. The force is
``torque_constant * current``. State ``current_gain_schedule_current``, ``_bias`` (integral volts) and
``_kp`` (the last active gain; ``_primed`` is false until a slot was first active, so the zero initial
state is a cold start) are fed back on the next step; ``_ki``, ``_voltage``, ``_saturated`` and
``_disabled`` report the step.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.drives.current_gain_schedule.reference import CurrentHistory
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import check_winding, timestep

STAGE = 'force'
READS = ()
CONSTANTS = ('speed_grid', 'temperature_grid', 'kp_table', 'ki_table', 'resistance', 'inductance',
             'torque_constant', 'voltage_limit')
OPTIONAL = ('enabled',)
INPUTS = ('temperature',)


def state(constants):
    return (('temperature', ('nu',), 'real'), ('current', ('nu',), 'real'), ('bias', ('nu',), 'real'),
            ('kp', ('nu',), 'real'), ('primed', ('nu',), 'bool'), ('ki', ('nu',), 'real'),
            ('voltage', ('nu',), 'real'), ('saturated', ('nu',), 'bool'), ('disabled', ('nu',), 'bool'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant: the winding
    (``resistance``, ``inductance``, ``torque_constant``, ``voltage_limit``) as ``motor_current.check_winding``;
    ``speed_grid`` and ``temperature_grid`` one-dimensional, finite, at least two strictly increasing knots,
    speed knots nonnegative; ``kp_table`` and ``ki_table`` finite, nonnegative, (speed knots, temperature
    knots)."""
    name = 'current_gain_schedule'
    check_winding(name, constants, model.nu, ('resistance', 'inductance', 'torque_constant', 'voltage_limit'))
    grids = []
    for key in ('speed_grid', 'temperature_grid'):
        if np.ndim(constants[key]) != 1:
            chain.refuse(name, f'constant {key} must be one-dimensional, got shape {np.shape(constants[key])}')
        grid = chain.constant(name, key, constants[key], np.shape(constants[key]), env=False)
        grids.append(chain.increasing(name, key, grid))
    if grids[0][0] < 0:
        chain.refuse(name, f'constant speed_grid knots must be nonnegative (absolute speed), got {grids[0][0]!r}')
    for key in ('kp_table', 'ki_table'):
        chain.table(name, key, constants[key], (len(grids[0]), len(grids[1])), nonnegative=True)
    # what the reference refuses at the step, refused here for every device (the kernel refuses it too): enabled
    # (made boolean by apply) broadcasting to (nenv, nu)
    chain.constant(name, 'enabled', np.asarray(constants.get('enabled', True), dtype=bool), (model.nu,), env=nenv)


def apply(m, d, ctrl, force, state, *, torque_constant, enabled=True, device='reference', **constants):
    candidate = force['actuator_force']
    dtype, nu = candidate.dtype, candidate.shape[1]
    constant = np.array(np.broadcast_to(np.asarray(torque_constant, dtype=dtype), (nu,)))
    target = np.divide(candidate, constant, out=np.zeros_like(candidate), where=constant != 0)
    previous = CurrentHistory(state['current'], state['bias'],
                              np.where(state['primed'], state['kp'], dtype.type(-1)))
    result = ops.run('current_gain_schedule', target, d.actuator_velocity, state['temperature'], previous,
                     timestep(m, dtype), torque_constant=constant, enabled=np.asarray(enabled, dtype=bool), **constants,
                     device=device)
    return ({'actuator_force': result.actuator_force},
            {'current': result.history.current, 'bias': result.history.bias, 'kp': result.history.kp,
             'primed': result.history.kp != -1, 'ki': result.ki, 'voltage': result.voltage,
             'saturated': result.saturated, 'disabled': result.disabled})
