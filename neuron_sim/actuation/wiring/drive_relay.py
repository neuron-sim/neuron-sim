"""Drive law ``drive_relay``: three-position relay with hysteresis, minimum dwell and first-order activation.

Each actuator owns one activation slot. The relay error is the control minus the actuator length (the
control is the length set point). Constants ``engage``, ``release``, ``min_dwell``, ``tau``, ``gain``
(scalar or per actuator); optional ``enabled``. State ``mode`` (-1, 0, 1; off at start) and ``elapsed``
(seconds in that mode). The law writes ``act``. The operator's force then goes through the standard
transmission with the moment rows of disabled relays at zero, as the operator masks them: the
actuators' ``forcerange``, the tendon and joint ``actfrcrange`` and gravity compensation apply, as for
ordinary actuation. Disabled relays keep force zero. ``act``, ``mode`` and ``elapsed`` keep the law's
own dynamics. ``transmit`` sends a force an insert returns through the same transmission, without
``forcerange``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain

STAGE = 'law'
READS = ()
WRITES = ('act', 'actuator_force', 'qfrc_actuator')
CONSTANTS = ('engage', 'release', 'min_dwell', 'tau', 'gain')
OPTIONAL = ('enabled',)


def state(constants):
    return (('mode', ('nu',), 'int'), ('elapsed', ('nu',), 'real'))


def check(model, constants):
    chain.activation_slots(model, 'drive_relay')
    chain.standard_actuators(model, 'drive_relay')


def apply(m, d, ctrl, force, state, *, engage, release, min_dwell, tau, gain, enabled=True, device='reference'):
    dtype, nu = d.act.dtype, m.nu
    address = np.asarray(m.actuator_actadr, dtype=np.intp)
    result = ops.run(
        'drive_relay', state['mode'].astype(np.int8), state['elapsed'], np.ascontiguousarray(d.act[:, address]), ctrl,
        d.actuator_length, d.actuator_moment, np.asarray(m.opt.timestep, dtype=dtype),
        *(chain.per_actuator(value, nu, dtype) for value in (engage, release, min_dwell, tau, gain)),
        enabled=np.asarray(enabled, dtype=bool), device=device)
    act = d.act.copy()
    act[:, address] = result.act
    committed, load = chain.actuation_transmit(m, d, result.actuator_force, chain.masked_moment(d, enabled),
                                           forcerange=True, device=device)
    committed = np.where(chain.channel_mask(d, enabled), committed, 0)
    return ({'act': act, 'actuator_force': committed, 'qfrc_actuator': load},
            {'mode': result.mode, 'elapsed': result.elapsed})


def transmit(m, d, force, *, enabled=True, device='reference', **constants):
    """The standard transmission of a force an insert returns; disabled relays add no joint load."""
    return chain.actuation_transmit(m, d, force, chain.masked_moment(d, enabled), device=device)
