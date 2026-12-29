"""Drive law ``actuator_multirate_activation``: integer-clock sample-and-hold with exact activation.

Each actuator owns one activation slot. One step lasts constant ``step_ticks`` ticks (a positive
integer; a tick is the timestep over ``step_ticks``). Actuator i samples the working control at ticks
``phase + k * period`` (constants, scalar or per actuator, ``phase < period``) and holds it; between
samples its activation follows the first-order (``tau_rise`` and ``tau_release``) or second-order
(``omega`` and ``damping``) response exactly. Constants ``gain``, ``bias`` give the force. The first step
after the start (state ``started`` false, as ``Solver.reset`` leaves it) starts the environment as the
operator does: clock zero, activation at clipped zero and at rest. State ``time`` (ticks), ``next_sample``,
``cursor`` (samples taken), ``held``, ``act_dot`` (zero for first order), ``samples`` (taken in the last
step). ``time``, ``next_sample`` and ``cursor`` are ``uint64``, so the clock does not wrap in a long run. The law writes ``act``. The operator's force then goes through the standard transmission, as
ordinary actuation's does: the actuators' ``forcerange``, the tendon and joint ``actfrcrange`` and
gravity compensation apply. The state keeps the law's own dynamics. ``transmit`` sends a force an
insert returns through the same transmission, without ``forcerange``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.core.actuator_multirate_activation.reference import State
from neuron_sim.actuation.wiring import chain

STAGE = 'law'
READS = ()
WRITES = ('act', 'actuator_force', 'qfrc_actuator')
CONSTANTS = ('period', 'phase', 'step_ticks', 'gain', 'bias')
OPTIONAL = ('tau_rise', 'tau_release', 'omega', 'damping')
# The optional constants a printed call names after CONSTANTS, so that the call attaches: check needs
# tau_rise and tau_release, or omega and damping.
EXAMPLE = ('tau_rise', 'tau_release')


def state(constants):
    # the tick clock and the sample count grow without bound, so they are stored as uint64 (the operator
    # counts in int64); int32 storage would wrap after 2**31 ticks
    return (('time', (1,), 'uint64'), ('next_sample', ('nu',), 'uint64'), ('cursor', ('nu',), 'uint64'),
            ('held', ('nu',), 'real'), ('act_dot', ('nu',), 'real'), ('samples', ('nu',), 'int'),
            ('started', (1,), 'bool'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    chain.activation_slots(model, 'actuator_multirate_activation')
    chain.standard_actuators(model, 'actuator_multirate_activation')
    given = {name for name in OPTIONAL if name in constants}
    if given not in ({'tau_rise', 'tau_release'}, {'omega', 'damping'}):
        raise OptionsError('actuation Options.drive: actuator_multirate_activation needs tau_rise and tau_release, '
                           'or omega and damping')
    ticks = np.asarray(constants['step_ticks'])
    if ticks.ndim or ticks.dtype.kind not in 'iu' or ticks < 1:
        raise OptionsError('actuation Options.drive: actuator_multirate_activation needs step_ticks, a positive '
                           'integer')
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses them too,
    # with another message): period and phase nonnegative integer ticks broadcasting to (nenv, nu) with phase below
    # period; gain, bias and the response pair finite and scalar or per actuator, tau_rise, tau_release and damping
    # nonnegative, omega positive
    name, nu = 'actuator_multirate_activation', model.nu
    period, phase = (chain.integer(name, key, constants[key], (nu,), minimum=0, maximum=np.iinfo(np.int64).max,
                                   env=nenv).astype(np.int64) for key in ('period', 'phase'))
    try:
        phase, period = np.broadcast_arrays(phase, period)
    except ValueError:
        chain.refuse(name, 'constants period and phase do not broadcast together (environment axes of different '
                           'lengths)')
    late = phase >= period
    if late.any():
        chain.refuse(name, f'constant phase must be below period, got phase={phase[late][0]}, '
                           f'period={period[late][0]}')
    for key in ('gain', 'bias'):
        chain.constant(name, key, constants[key], (nu,), env=False)
    for key in sorted(given):
        chain.constant(name, key, constants[key], (nu,), env=False, positive=key == 'omega',
                       nonnegative=key != 'omega')


def apply(m, d, ctrl, force, state, *, period, phase, step_ticks, gain, bias, device='reference', **response):
    dtype, nu = d.act.dtype, m.nu
    nenv = ctrl.shape[0]
    address = np.asarray(m.actuator_actadr, dtype=np.intp)
    ticks = int(step_ticks)
    fresh = ~state['started'][:, 0]
    taken = np.where(fresh[:, None], 0, state['cursor']).astype(np.int64)
    previous = State(
        state['time'][:, 0].astype(np.int64), state['next_sample'].astype(np.int64), np.zeros((nenv, nu), np.int64),
        state['held'], np.ascontiguousarray(d.act[:, address]), state['act_dot'])
    result = ops.run(
        'actuator_multirate_activation', np.broadcast_to(ctrl[:, None, :], (nenv, ticks, nu)), period, phase, ticks,
        np.asarray(m.opt.timestep, dtype=dtype) / dtype.type(ticks),
        chain.bounds(m.actuator_ctrllimited, m.actuator_ctrlrange, dtype),
        chain.bounds(m.actuator_actlimited, m.actuator_actrange, dtype), chain.per_actuator(gain, nu, dtype),
        chain.per_actuator(bias, nu, dtype),
        **{name: chain.per_actuator(value, nu, dtype) for name, value in response.items()}, state=previous,
        reset_ids=np.flatnonzero(fresh), device=device)
    kept = result.state
    act = d.act.copy()
    act[:, address] = kept.act
    committed, load = chain.actuation_transmit(m, d, result.actuator_force, d.actuator_moment, forcerange=True, device=device)
    return ({'act': act, 'actuator_force': committed, 'qfrc_actuator': load},
            {'time': kept.time, 'next_sample': kept.next_sample, 'cursor': taken + kept.cursor, 'held': kept.held_ctrl,
             'act_dot': kept.act_dot, 'samples': result.sample_count, 'started': np.ones(nenv, bool)})


def transmit(m, d, force, *, device='reference', **constants):
    """The standard transmission of a force an insert returns: ``(actuator_force, qfrc_actuator)``."""
    return chain.actuation_transmit(m, d, force, d.actuator_moment, device=device)
