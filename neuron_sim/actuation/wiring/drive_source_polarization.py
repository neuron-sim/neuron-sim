"""Force-stage member ``drive_source_polarization``: shared battery-like sources with RC polarization.

Constant ``group_slots`` (groups, slots) lists the drives of each source (-1 pads); actuators it does not
list keep their force. The requested power of a drive is its law force times its actuator velocity in the
step (positive: draw). Each source (``open_voltage``, series ``resistance``, a polarization branch
``polarization_resistance`` with ``time_constant``) delivers what it can within ``voltage_min`` /
``voltage_max`` and ``discharge_limit`` / ``charge_limit`` (A); only the excess direction is curtailed,
proportionally. A curtailed drive's force becomes its delivered power over its actuator velocity. State
``drive_source_polarization_polarization`` (RC volts per source; zero: relaxed) is fed back on the next
step; ``_bus_power``, ``_bus_voltage``, ``_current`` and ``_unmet_power`` report the step. On the simulator the
step runs the operator's kernel (built per actuator count and group layout).
"""

import functools
import types

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.drive_dc_bus import listed
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ()
CONSTANTS = ('group_slots', 'open_voltage', 'resistance', 'polarization_resistance', 'time_constant',
             'voltage_min', 'voltage_max', 'discharge_limit', 'charge_limit')


def state(constants):
    groups = len(np.asarray(constants['group_slots']))
    return (('polarization', (groups,), 'real'), ('bus_power', (groups,), 'real'),
            ('bus_voltage', (groups,), 'real'), ('current', (groups,), 'real'), ('unmet_power', (groups,), 'real'))


POSITIVE = ('open_voltage', 'polarization_resistance', 'time_constant', 'voltage_max')


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, before its state is sized:
    ``group_slots`` as ``chain.group_slots``; every other constant finite and nonnegative, scalar, per group or
    per environment; ``open_voltage``, ``polarization_resistance``, ``time_constant`` and ``voltage_max``
    positive; ``voltage_min <= voltage_max``."""
    name = 'drive_source_polarization'
    groups = (len(chain.group_slots(name, constants['group_slots'], model.nu)),)
    values = {key: chain.constant(name, key, constants[key], groups, nonnegative=True, positive=key in POSITIVE,
                                  env=nenv) for key in CONSTANTS[1:]}
    chain.ordered(name, 'voltage_min', values['voltage_min'], 'voltage_max', values['voltage_max'])


@functools.cache
def _kernel(nu, slots):
    from neuron_sim.actuation.drives.drive_source_polarization import kernel

    return kernel.build(nu=nu, group_slots=np.array(slots))


def _launch(device, requested, slots, previous, dt, **constants):
    """The operator's kernel on ``device``: ``{output: array}``, (nenv, nu) or (nenv, groups), in the request's
    dtype; every parameter per environment and group."""
    nenv, nu = requested.shape
    groups = previous.shape
    ports = {name: np.broadcast_to(np.asarray(value, np.float32), groups)
             for name, value in dict(constants, timestep=dt).items()}
    result = ops.launch(_kernel(nu, tuple(map(tuple, slots.tolist()))), device=device, requested_power=requested,
                        previous=previous, **ports)
    return {name: value.reshape(nenv, -1).astype(requested.dtype) for name, value in result.items()}


def apply(m, d, ctrl, force, state, *, group_slots, device='reference', **constants):
    candidate = force['actuator_force']
    slots = np.asarray(group_slots)
    velocity = d.actuator_velocity
    requested = candidate * velocity
    arguments = (requested, slots, state['polarization'], timestep(m, candidate.dtype))
    if device != 'reference':
        result = types.SimpleNamespace(**_launch(device, *arguments, **constants))
    else:
        result = ops.reference('drive_source_polarization')(*arguments, **constants)
    delivered = result.electrical_power
    curtailed = listed(slots, candidate.shape[1]) & (delivered != requested)
    after = np.where(curtailed, np.divide(delivered, velocity, out=np.zeros_like(delivered), where=velocity != 0),
                     candidate)
    return ({'actuator_force': after},
            {'polarization': result.history, 'bus_power': result.bus_power, 'bus_voltage': result.bus_voltage,
             'current': result.current, 'unmet_power': result.unmet_power})
