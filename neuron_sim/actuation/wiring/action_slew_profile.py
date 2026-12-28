"""Ctrl-stage member ``action_slew_profile``: acceleration, rate and amplitude limits on the control.

The working control is limited against the two controls executed before (state
``action_slew_profile_history``, oldest first, and their separation ``action_slew_profile_previous_dt``;
both zero at the start: start from rest). The elapsed time is the simulation timestep. The amplitude
bounds are the model's control range where the actuator is limited, else unbounded. ``flags`` holds the
operator's per-channel bits (acceleration 4, rate 2, amplitude 1; 0 when no stage changed the control). Constants ``max_rate``, ``max_accel``
(scalar or per actuator, nonnegative). An environment whose control or history is not finite is held
for the step: its control is the last executed one, its history and previous_dt are kept and its flags are 8
(the operator's HELD value, never combined with a stage bit).
"""

import numpy as np

from neuron_sim.actuation.wiring import chain

STAGE = 'ctrl'
READS = ()
CONSTANTS = ('max_rate', 'max_accel')


def state(constants):
    return (('history', (2, 'nu'), 'real'), ('previous_dt', (1,), 'real'), ('flags', ('nu',), 'int'))


def bounds(m, dtype):
    """Control range per actuator: the model's where limited, else unbounded."""
    limited = np.asarray(m.actuator_ctrllimited, dtype=bool)[:, None]
    return np.where(limited, np.asarray(m.actuator_ctrlrange, dtype=dtype),
                    np.array([-np.inf, np.inf], dtype=dtype)).astype(dtype)


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant:
    ``max_rate`` and ``max_accel`` nonnegative (+inf allowed, NaN refused), scalar, per actuator or per
    environment."""
    for key in CONSTANTS:
        chain.constant('action_slew_profile', key, constants[key], (model.nu,), nonnegative=True, infinite='+',
                       env=nenv)


def apply(m, d, ctrl, force, state, *, max_rate, max_accel, device='reference'):
    dtype, nenv = ctrl.dtype, ctrl.shape[0]
    result = chain.run(
        'action_slew_profile', ctrl, np.full(nenv, m.opt.timestep, dtype=dtype), state['history'],
        state['previous_dt'][:, 0], bounds(m, dtype), max_rate, max_accel, device=device)
    return {'ctrl': result.ctrl}, {'history': result.history, 'previous_dt': result.previous_dt,
                                   'flags': result.flags.astype(np.int32)}
