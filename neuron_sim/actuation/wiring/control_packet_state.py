"""Ctrl-stage member ``control_packet_state``: control packets with drops, staleness and timeout.

The working control is the candidate packet of this step. Inputs per environment (``Solver.write``):
``control_packet_state_seq`` (its sequence number), ``control_packet_state_arrival`` (its arrival time)
and ``control_packet_state_dropped``. The reception time is the simulation time. Accepted packets update
the held control; with no packet yet, or a packet older than constant ``timeout``, constant ``safe_ctrl``
(per actuator) applies. State ``last_ctrl``, ``received`` (last accepted sequence number plus one; zero:
none yet), ``last_arrival``, ``age``, ``accepted`` and ``timed_out``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain

STAGE = 'ctrl'
READS = ('time',)
CONSTANTS = ('timeout', 'safe_ctrl')
INPUTS = ('seq', 'arrival', 'dropped')


def state(constants):
    return (('seq', (1,), 'int'), ('arrival', (1,), 'real'), ('dropped', (1,), 'bool'),
            ('last_ctrl', ('nu',), 'real'), ('received', (1,), 'int'), ('last_arrival', (1,), 'real'),
            ('age', (1,), 'real'), ('accepted', (1,), 'bool'), ('timed_out', (1,), 'bool'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant: ``timeout``
    finite and nonnegative, a scalar or one value per environment (``nenv``); ``safe_ctrl`` finite, scalar, per
    actuator or per environment."""
    name = 'control_packet_state'
    shape = np.shape(constants['timeout'])
    if shape not in ((),) and not (len(shape) == 1 and nenv in (None, shape[0])):
        chain.refuse(name, f'constant timeout must be a scalar or one value per environment '
                           f'({"nenv" if nenv is None else nenv},), got shape {shape}')
    chain.constant(name, 'timeout', constants['timeout'], shape, nonnegative=True, env=False)
    chain.constant(name, 'safe_ctrl', constants['safe_ctrl'], (model.nu,), env=nenv)


def apply(m, d, ctrl, force, state, *, timeout, safe_ctrl, device='reference'):
    dtype = ctrl.dtype
    result = ops.run(
        'control_packet_state', ctrl, state['seq'][:, 0], state['arrival'][:, 0], state['dropped'][:, 0],
        d.time.astype(dtype, copy=False), timeout,
        np.array(np.broadcast_to(np.asarray(safe_ctrl, dtype=dtype), ctrl.shape)), state['last_ctrl'],
        state['received'][:, 0] - 1, state['last_arrival'][:, 0], device=device)
    return {'ctrl': result.ctrl}, {'last_ctrl': result.last_ctrl, 'received': result.last_seq + 1,
                                   'last_arrival': result.last_arrival, 'age': result.age,
                                   'accepted': result.accepted, 'timed_out': result.timed_out}
