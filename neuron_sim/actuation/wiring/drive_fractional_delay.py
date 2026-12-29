"""Drive law ``drive_fractional_delay``: timestamped control ring with a fractional delay, then activation.

Each actuator owns one activation slot. Every step records the working control at the simulation time
in a ring of constant ``capacity`` samples, reads it ``delay`` seconds back (constant, scalar, per
actuator or per environment and actuator; linear between samples, or the left sample where optional
``linear`` is false) and holds that target for the step. Drives where constant ``second_order`` is true
follow ``omega`` and ``damping``, the others ``tau_rise`` and ``tau_release`` within the control range (a
pair no drive uses may be left out; the operator then gets ones, which it only checks for shape); both
project to the activation range (the model's where limited, else the widest finite range). Constants
``gain``, ``bias``; optional ``enabled``. Time going backwards (after a reset) starts a new ring and
activation, as the operator defines. State: the ring (``time``, ``ctrl``, ``cursor``, ``length``),
``act_dot`` and ``delayed`` (the target of the last step). The law writes ``act``. The operator's joint
load is the moment-weighted sum of its force over the enabled drives (summed per drive kind), so the law
keeps no extra joint load: its force goes through the standard transmission with the moment rows of
disabled drives at zero, as the operator masks them. The actuators' ``forcerange``, the tendon and joint
``actfrcrange`` and gravity compensation apply, as for ordinary actuation. Disabled drives keep force
zero. The ring, ``act`` and ``act_dot`` keep the law's own dynamics. ``transmit`` sends a force an insert
returns through the same transmission, without ``forcerange``.
"""

import numpy as np

from neuron_sim.actuation.drives.drive_fractional_delay.reference import History
from neuron_sim.actuation.wiring import chain

STAGE = 'law'
READS = ('time',)
WRITES = ('act', 'actuator_force', 'qfrc_actuator')
CONSTANTS = ('capacity', 'delay', 'second_order', 'gain', 'bias')
OPTIONAL = ('tau_rise', 'tau_release', 'omega', 'damping', 'linear', 'enabled')
# The optional constants a printed call names after CONSTANTS, so that the call attaches with second_order false;
# drives where second_order is true need omega and damping too.
EXAMPLE = ('tau_rise', 'tau_release')


def state(constants):
    capacity = int(constants['capacity'])
    return (('time', (capacity,), 'real'), ('ctrl', (capacity, 'nu'), 'real'), ('cursor', (1,), 'int'),
            ('length', (1,), 'int'), ('act_dot', ('nu',), 'real'), ('delayed', ('nu',), 'real'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    chain.activation_slots(model, 'drive_fractional_delay')
    chain.standard_actuators(model, 'drive_fractional_delay')
    capacity = np.asarray(constants['capacity'])
    if capacity.ndim or capacity.dtype.kind not in 'iu' or capacity < 1:
        raise OptionsError('actuation Options.drive: drive_fractional_delay needs capacity, a positive integer')
    # what the reference refuses at the step (reference.py:108), refused here for every device: one mode per drive
    chain.constant('drive_fractional_delay', 'second_order', np.asarray(constants['second_order'], dtype=bool),
                   (model.nu,), env=False)
    second = np.broadcast_to(np.asarray(constants['second_order'], dtype=bool), (model.nu,))
    needed = (('tau_rise', 'tau_release') if not second.all() else ()) + (('omega', 'damping') if second.any() else ())
    missing = [name for name in needed if name not in constants]
    if missing:
        raise OptionsError(f'actuation Options.drive: drive_fractional_delay needs {", ".join(missing)} for its drives')
    # what the reference refuses at the step, refused here for every device (the kernel does not check them)
    name, nu = 'drive_fractional_delay', model.nu
    chain.values(name, 'delay', constants['delay'], nonnegative=True)
    # what the reference refuses at the step, refused here for every device (the kernel's bind too, with another
    # message): delay, linear and enabled broadcast to the (nenv, nu) control; apply casts the masks to boolean
    chain.constant(name, 'delay', constants['delay'], (nu,), nonnegative=True, env=nenv)
    for key in ('linear', 'enabled'):
        chain.constant(name, key, np.asarray(constants.get(key, True), dtype=bool), (nu,), env=nenv)
    drives = {False: ('tau_rise', 'tau_release'), True: ('omega', 'damping')}
    for order, used in ((False, ~second), (True, second)):
        if not used.any():
            continue
        # only the drives of that order read these constants, so only their entries are checked
        for key in ('gain', 'bias', *drives[order]):
            value = np.broadcast_to(chain.constant(name, key, constants.get(key, 1), (nu,), env=False), (nu,))
            chain.values(name, key, value[used], positive=key == 'omega',
                         nonnegative=key in ('tau_rise', 'tau_release', 'damping'))


def apply(m, d, ctrl, force, state, *, capacity, delay, second_order, gain, bias, linear=True, enabled=True,
          device='reference', **response):
    dtype, nu = d.act.dtype, m.nu
    address = np.asarray(m.actuator_actadr, dtype=np.intp)
    tau_rise, tau_release, omega, damping = (chain.per_actuator(response.get(name, 1), nu, dtype)
                                             for name in ('tau_rise', 'tau_release', 'omega', 'damping'))
    result = chain.run(
        'drive_fractional_delay', History(state['time'], state['ctrl'], state['cursor'][:, 0], state['length'][:, 0]),
        d.time.astype(dtype, copy=False), ctrl, np.asarray(delay, dtype=dtype), np.asarray(m.opt.timestep, dtype=dtype),
        np.ascontiguousarray(d.act[:, address]), state['act_dot'],
        chain.bounds(m.actuator_actlimited, m.actuator_actrange, dtype),
        chain.per_actuator(gain, nu, dtype), chain.per_actuator(bias, nu, dtype), d.actuator_moment,
        linear=np.asarray(linear, dtype=bool), second_order=np.asarray(second_order, dtype=bool),
        tau_rise=tau_rise, tau_release=tau_release,
        ctrlrange=chain.bounds(m.actuator_ctrllimited, m.actuator_ctrlrange, dtype), omega=omega, damping=damping,
        enabled=np.asarray(enabled, dtype=bool), device=device)
    act = d.act.copy()
    act[:, address] = result.act
    # the reference returns the ring as a History; the kernel writes its fields flat
    ring = result.history if device == 'reference' else History(
        result.history_time, result.history_ctrl, result.cursor, result.length)
    committed, load = chain.actuation_transmit(m, d, result.actuator_force, chain.masked_moment(d, enabled),
                                           forcerange=True, device=device)
    committed = np.where(chain.channel_mask(d, enabled), committed, 0)
    return ({'act': act, 'actuator_force': committed, 'qfrc_actuator': load},
            {'time': ring.time, 'ctrl': ring.ctrl, 'cursor': ring.cursor, 'length': ring.length,
             'act_dot': result.act_dot, 'delayed': result.delayed_ctrl})


def transmit(m, d, force, *, enabled=True, device='reference', **constants):
    """The standard transmission of a force an insert returns; disabled drives add no joint load."""
    return chain.actuation_transmit(m, d, force, chain.masked_moment(d, enabled), device=device)
