"""Drive law ``drive_irregular_clock``: zero-order hold of commands posted at irregular times.

Each actuator owns one activation slot. The commands come from an event schedule, not from ``ctrl``:
inputs (``Solver.write``) ``drive_irregular_clock_event_time`` (absolute times, ``capacity`` of them),
``drive_irregular_clock_event_ctrl`` (a full command per event) and ``drive_irregular_clock_event_count``
(the valid prefix). Each step covers [time, time + timestep]: events in it switch the held command at
their time, events before it are passed, later ones wait; the schedule stays as written. Between events
the activation follows the first-order (``tau``) or second-order (``omega`` and ``damping``) response
exactly. Constant ``capacity``; exactly one of the responses. The force is the model's force law of the
new activation (the ``actuation`` operator on it). State ``command`` (held), ``act_dot`` (zero for first
order) and ``pending`` (events still ahead).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.drives.drive_irregular_clock.reference import IrregularClockState
from neuron_sim.actuation.wiring import chain

STAGE = 'law'
READS = ('time',)
WRITES = ('act', 'actuator_force', 'qfrc_actuator')
CONSTANTS = ('capacity',)
OPTIONAL = ('tau', 'omega', 'damping')
# The optional constants a printed call names after CONSTANTS, so that the call attaches: check needs tau, or
# omega and damping.
EXAMPLE = ('tau',)
INPUTS = ('event_time', 'event_ctrl', 'event_count')


def state(constants):
    capacity = int(constants['capacity'])
    return (('event_time', (capacity,), 'real'), ('event_ctrl', (capacity, 'nu'), 'real'),
            ('event_count', (1,), 'int'), ('command', ('nu',), 'real'), ('act_dot', ('nu',), 'real'),
            ('pending', (1,), 'int'))


def check(model, constants):
    from neuron_sim.errors import OptionsError

    chain.activation_slots(model, 'drive_irregular_clock')
    given = {name for name in OPTIONAL if name in constants}
    if given not in ({'tau'}, {'omega', 'damping'}):
        raise OptionsError('actuation Options.drive: drive_irregular_clock needs tau, or omega and damping')
    capacity = np.asarray(constants['capacity'])
    if capacity.ndim or capacity.dtype.kind not in 'iu' or capacity < 1:
        raise OptionsError('actuation Options.drive: drive_irregular_clock needs capacity, a positive integer')
    chain.standard_actuators(model, 'drive_irregular_clock')
    # what the reference refuses at the step, refused here for every device (the kernel's bind too, with another
    # message): each response constant scalar or per actuator (no environment axis) and finite, tau and omega
    # positive, damping nonnegative
    for key in sorted(given):
        chain.constant('drive_irregular_clock', key, constants[key], (model.nu,), positive=key != 'damping',
                       nonnegative=key == 'damping', env=False)


def transmit(m, d, force, *, device='reference', **constants):
    """The standard transmission of a force the drive chain replaced (the law calls ``actuation``)."""
    return chain.actuation_transmit(m, d, force, device=device)


def apply(m, d, ctrl, force, state, *, capacity, device='reference', **response):
    dtype, nu = d.act.dtype, m.nu
    address = np.asarray(m.actuator_actadr, dtype=np.intp)
    result = ops.run(
        'drive_irregular_clock',
        IrregularClockState(d.time.astype(dtype, copy=False), state['command'],
                            np.ascontiguousarray(d.act[:, address]), state['act_dot'], state['event_time'],
                            state['event_ctrl'], state['event_count'][:, 0]),
        np.asarray(m.opt.timestep, dtype=dtype), device=device,
        **{name: chain.per_actuator(value, nu, dtype) for name, value in response.items()})
    act = d.act.copy()
    act[:, address] = result.act
    loads = chain.actuation_segment(m, d.replace(act=act, ctrl=result.ctrl), device=device)
    return ({'act': act, 'actuator_force': loads.actuator_force, 'qfrc_actuator': loads.qfrc_actuator},
            {'command': result.ctrl, 'act_dot': result.act_dot, 'pending': result.count})
