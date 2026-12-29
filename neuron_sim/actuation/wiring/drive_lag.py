"""Drive law ``drive_lag``: exact first-order activation with rise and release time constants.

Each actuator owns one activation slot. Its range in the operator is the model's control and
activation range where the actuator is limited, else the widest finite range of the working precision.
The law writes ``act`` itself. Its affine force then goes through the standard transmission, as
ordinary actuation's does: the actuators' ``forcerange``, the tendon and joint ``actfrcrange`` and
gravity compensation apply. ``act`` keeps the law's own dynamics. ``transmit`` sends a force an insert
returns through the same transmission, without ``forcerange``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain

STAGE = 'law'
READS = ()
WRITES = ('act', 'actuator_force', 'qfrc_actuator')
CONSTANTS = ('tau_rise', 'tau_release', 'gain', 'bias')


def state(constants):
    return ()


def check(model, constants):
    chain.activation_slots(model, 'drive_lag')
    chain.standard_actuators(model, 'drive_lag')
    # what the reference refuses at the step, refused here for every device (the kernel's bind too, with another
    # message): each constant scalar or per actuator (no environment axis) and finite, the time constants nonnegative
    for key in ('tau_rise', 'tau_release', 'gain', 'bias'):
        chain.constant('drive_lag', key, constants[key], (model.nu,), nonnegative=key.startswith('tau'), env=False)


def apply(m, d, ctrl, force, state, *, tau_rise, tau_release, gain, bias, device='reference'):
    dtype, nu = d.act.dtype, m.nu
    address = np.asarray(m.actuator_actadr, dtype=np.intp)
    result = ops.run(
        'drive_lag', np.ascontiguousarray(d.act[:, address]), ctrl, np.asarray(m.opt.timestep, dtype=dtype),
        chain.per_actuator(tau_rise, nu, dtype), chain.per_actuator(tau_release, nu, dtype),
        chain.bounds(m.actuator_ctrllimited, m.actuator_ctrlrange, dtype),
        chain.bounds(m.actuator_actlimited, m.actuator_actrange, dtype), chain.per_actuator(gain, nu, dtype),
        chain.per_actuator(bias, nu, dtype), device=device)
    act = d.act.copy()
    act[:, address] = result.act
    committed, load = chain.actuation_transmit(m, d, result.actuator_force, d.actuator_moment, forcerange=True, device=device)
    return {'act': act, 'actuator_force': committed, 'qfrc_actuator': load}, {}


def transmit(m, d, force, *, device='reference', **constants):
    """The standard transmission of a force an insert returns: ``(actuator_force, qfrc_actuator)``."""
    return chain.actuation_transmit(m, d, force, d.actuator_moment, device=device)
