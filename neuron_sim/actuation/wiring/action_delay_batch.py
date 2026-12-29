"""Drive law ``action_delay_batch``: per-environment command delay ring with calibration, then actuation.

Every step writes the working control into a ring of constant ``capacity`` frames and reads the frame
``delay`` steps back (constant, integer, scalar or per environment, below ``capacity``). Optional
``gain`` and ``bias`` (scalar, per actuator or per environment and actuator; default 1 and 0) calibrate it,
then it is clipped to the control range (the model's where limited, else the widest finite range) and
optional ``disabled`` actuators get zero; an environment with a bad value gets zero for all. The standard
``actuation`` operator then runs on that control. State ``queue``, ``cursor`` (next write) and ``bad``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.core.actuation.static import BINDING as ACTUATION
from neuron_sim.actuation.wiring import chain

STAGE = 'law'
READS = ()
WRITES = ACTUATION.writes
CONSTANTS = ('capacity', 'delay')
OPTIONAL = ('gain', 'bias', 'disabled')


def state(constants):
    capacity = int(constants['capacity'])
    return (('queue', (capacity, 'nu'), 'real'), ('cursor', (1,), 'int'), ('bad', (1,), 'bool'))


def check(model, constants):
    from neuron_sim.errors import OptionsError

    capacity = np.asarray(constants['capacity'])
    if capacity.ndim or capacity.dtype.kind not in 'iu' or capacity < 1:
        raise OptionsError('actuation Options.drive: action_delay_batch needs capacity, a positive integer')
    chain.standard_actuators(model, 'action_delay_batch')


def transmit(m, d, force, *, device='reference', **constants):
    """The standard transmission of a force the drive chain replaced (the law calls ``actuation``)."""
    return chain.actuation_transmit(m, d, force, device=device)


def apply(m, d, ctrl, force, state, *, capacity, delay, gain=1, bias=0, disabled=None, device='reference'):
    dtype = ctrl.dtype
    nenv = ctrl.shape[0]
    effective, queue, cursor, bad = ops.run(
        'action_delay_batch', ctrl, state['queue'], state['cursor'][:, 0],
        np.array(np.broadcast_to(np.asarray(delay), (nenv,))),
        np.array(np.broadcast_to(np.asarray(gain, dtype=dtype), ctrl.shape)),
        np.array(np.broadcast_to(np.asarray(bias, dtype=dtype), ctrl.shape)),
        chain.bounds(m.actuator_ctrllimited, m.actuator_ctrlrange, dtype), disabled=disabled, device=device)
    result = chain.actuation_segment(m, d.replace(ctrl=effective), device=device)
    return ({key: getattr(result, key) for key in ACTUATION.writes},
            {'queue': queue, 'cursor': cursor, 'bad': bad})
