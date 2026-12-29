"""Ctrl-stage member ``control_clock``: sample-and-hold of the control on a tick clock per environment.

Each step is one tick. A due environment samples the working control; the others hold the last sample
(zero before the first). Constant ``period`` (positive integer ticks, scalar or per environment) is the
requested period; state ``control_clock_period`` and ``control_clock_phase`` are the running clock (a zero
period, the initial state, starts at the requested period; stagger starts with ``Options(initial=...)``
phases in ``[0, period)``). Inputs ``control_clock_paused`` (hold the clock) and
``control_clock_terminated`` (freeze until reset) are per environment (``Solver.write``). State
``last``, ``valid``, ``frozen`` and ``accepted`` (sampled this step).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.core.control_clock.reference import ClockState
from neuron_sim.actuation.wiring import chain

STAGE = 'ctrl'
READS = ()
CONSTANTS = ('period',)
INPUTS = ('paused', 'terminated')


def state(constants):
    return (('paused', (1,), 'bool'), ('terminated', (1,), 'bool'), ('period', (1,), 'int'),
            ('phase', (1,), 'int'), ('last', ('nu',), 'real'), ('valid', (1,), 'bool'),
            ('frozen', (1,), 'bool'), ('accepted', (1,), 'bool'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    period = np.asarray(constants['period'])
    if period.dtype.kind not in 'iu' or period.ndim > 1 or np.any(period < 1):
        raise OptionsError('actuation Options.inserts: control_clock needs period, positive integer ticks (scalar or '
                           'per environment)')
    # what the reference refuses at the step, refused here for every device (the kernel refuses it too): period
    # one value or one per environment (apply broadcasts it to (nenv,)), each within int64
    chain.integer('control_clock', 'period', period, (), minimum=1, maximum=np.iinfo(np.int64).max, env=nenv)


def apply(m, d, ctrl, force, state, *, period, device='reference'):
    nenv = ctrl.shape[0]
    requested = np.broadcast_to(np.asarray(period), (nenv,))
    running = state['period'][:, 0]
    clock = ClockState(np.where(running == 0, requested, running), state['phase'][:, 0], state['last'],
                       state['valid'][:, 0], state['frozen'][:, 0])
    result = ops.run('control_clock', ctrl, clock, period=requested, active=~state['paused'][:, 0],
                     terminated=state['terminated'][:, 0], device=device)
    kept = result.state
    return {'ctrl': result.ctrl}, {'period': kept.period, 'phase': kept.phase, 'last': kept.last,
                                   'valid': kept.valid, 'frozen': kept.frozen, 'accepted': result.accepted}
