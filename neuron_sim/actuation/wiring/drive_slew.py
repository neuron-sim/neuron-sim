"""Ctrl-stage member ``drive_slew``: asymmetric rate limit from the last applied control.

State ``drive_slew_applied`` is the control applied in the previous step (zero, or ``Options(initial=...)``,
at the start; it must lie within ``[lower, upper]``) and ``drive_slew_direction`` the operator's int8
direction per channel, stored as int32.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain

STAGE = 'ctrl'
READS = ()
CONSTANTS = ('rise', 'fall', 'lower', 'upper')


def state(constants):
    return (('applied', ('nu',), 'real'), ('direction', ('nu',), 'int'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared: finite nonnegative ``rise`` and
    ``fall``, finite ``lower <= upper``; each scalar or per actuator, with at most one leading environment axis
    of ``nenv`` rows."""
    from neuron_sim.errors import OptionsError

    shape = (model.nu,)
    for key in ('rise', 'fall'):
        chain.constant('drive_slew', key, constants[key], shape, nonnegative=True, env=nenv)
    lower, upper = (chain.constant('drive_slew', key, constants[key], shape, env=nenv) for key in ('lower', 'upper'))
    if np.any(lower > upper):
        raise OptionsError(f'actuation Options.inserts: drive_slew constants lower must not exceed upper, got '
                           f'lower={constants["lower"]!r}, upper={constants["upper"]!r}')


def apply(m, d, ctrl, force, state, *, rise, fall, lower, upper, device='reference'):
    result = ops.run('drive_slew', state['applied'], ctrl, np.asarray(m.opt.timestep, dtype=ctrl.dtype),
                     rise, fall, lower, upper, device=device)
    return {'ctrl': result.ctrl}, {'applied': result.history, 'direction': result.direction.astype(np.int32)}
