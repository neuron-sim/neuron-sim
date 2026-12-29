"""Drive law ``actuator_second_order``: exact zero-order-hold second-order activation.

Each actuator owns one activation slot. Within a step the control is held and the activation follows
a'' = omega^2 (ctrl - a) - 2 damping omega a' exactly, projected to the activation range (the model's
where the actuator is limited, else the widest finite range of the working precision). The control is
passed as the step holds it; the operator takes no control range. Constants ``omega``, ``damping``,
``gain``, ``bias`` (scalar or per actuator); optional ``enabled``. State ``act_dot`` is the activation
rate (zero at start, or ``Options(initial=...)``). The law writes ``act``. The operator's force then
goes through the standard transmission with the moment rows of disabled drives at zero, as the operator
masks them: the actuators' ``forcerange``, the tendon and joint ``actfrcrange`` and gravity
compensation apply, as for ordinary actuation. Disabled drives keep force zero. ``act`` and ``act_dot``
keep the law's own dynamics. ``transmit`` sends a force an insert returns through the same
transmission, without ``forcerange``.
"""

import numpy as np

from neuron_sim.actuation.wiring import chain

STAGE = 'law'
READS = ()
WRITES = ('act', 'actuator_force', 'qfrc_actuator')
CONSTANTS = ('omega', 'damping', 'gain', 'bias')
OPTIONAL = ('enabled',)


def state(constants):
    return (('act_dot', ('nu',), 'real'),)


def check(model, constants, nenv=None):
    chain.activation_slots(model, 'actuator_second_order')
    chain.standard_actuators(model, 'actuator_second_order')
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses it too):
    # omega, damping, gain, bias finite, scalar or per actuator; omega positive, damping nonnegative; enabled
    # (made boolean by apply) broadcasting to (nenv, nu)
    name, shape = 'actuator_second_order', (model.nu,)
    chain.constant(name, 'omega', constants['omega'], shape, positive=True, env=False)
    chain.constant(name, 'damping', constants['damping'], shape, nonnegative=True, env=False)
    for key in ('gain', 'bias'):
        chain.constant(name, key, constants[key], shape, env=False)
    chain.constant(name, 'enabled', np.asarray(constants.get('enabled', True), dtype=bool), shape, env=nenv)


def apply(m, d, ctrl, force, state, *, omega, damping, gain, bias, enabled=True, device='reference'):
    dtype, nu = d.act.dtype, m.nu
    address = np.asarray(m.actuator_actadr, dtype=np.intp)
    result = chain.run(
        'actuator_second_order', np.ascontiguousarray(d.act[:, address]), state['act_dot'], ctrl,
        np.asarray(m.opt.timestep, dtype=dtype), chain.per_actuator(omega, nu, dtype),
        chain.per_actuator(damping, nu, dtype), chain.bounds(m.actuator_actlimited, m.actuator_actrange, dtype),
        chain.per_actuator(gain, nu, dtype), chain.per_actuator(bias, nu, dtype), d.actuator_moment,
        enabled=np.asarray(enabled, dtype=bool), device=device)
    act = d.act.copy()
    act[:, address] = result.act
    committed, load = chain.actuation_transmit(m, d, result.actuator_force, chain.masked_moment(d, enabled),
                                           forcerange=True, device=device)
    committed = np.where(chain.channel_mask(d, enabled), committed, 0)
    return {'act': act, 'actuator_force': committed, 'qfrc_actuator': load}, {'act_dot': result.act_dot}


def transmit(m, d, force, *, enabled=True, device='reference', **constants):
    """The standard transmission of a force an insert returns; disabled drives add no joint load."""
    return chain.actuation_transmit(m, d, force, chain.masked_moment(d, enabled), device=device)
