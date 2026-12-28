"""Force-stage member ``drive_clutch_sync``: a finite-rate friction clutch between a flywheel rotor and its load.

Every actuator is a clutch between a rotor of its own and the load, the actuator coordinate. The law's
actuator force is the clutch command: the pressure slews toward it, clipped to [0, 1], at ``rise`` and
``fall`` per second, and scales ``torque_limit``. The load is the actuator velocity at entry with the
inertia ``1 / (J M^-1 J^T)`` the actuator sees (load side as in ``drive_notch_response``; every actuator
must move a load with inertia). The mean clutch torque on the load replaces the actuator force. Constants
``rotor_inertia``, ``torque_limit``, ``rise``, ``fall`` (per actuator). State ``rotor_velocity`` and
``pressure`` (fed back on the next step; the rotor speed starts from ``Options(initial=...)``), ``work``
(kinetic energy lost to friction this step), ``locked`` and ``load_velocity`` (the operator's own load
prediction; the step integrates the load itself).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.drive_notch_response import load
from neuron_sim.actuation.wiring.motor_current import parameters, timestep

STAGE = 'force'
READS = ('M', 'qfrc_applied')
CONSTANTS = ('rotor_inertia', 'torque_limit', 'rise', 'fall')


def state(constants):
    return (('rotor_velocity', ('nu',), 'real'), ('pressure', ('nu',), 'real'), ('work', ('nu',), 'real'),
            ('locked', ('nu',), 'bool'), ('load_velocity', ('nu',), 'real'))


def check(model, constants):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant; each finite
    and scalar or per actuator, with no environment axis: ``rotor_inertia`` positive, ``torque_limit``,
    ``rise`` and ``fall`` nonnegative."""
    name = 'drive_clutch_sync'
    for key in CONSTANTS:
        chain.constant(name, key, constants[key], (model.nu,), nonnegative=True, positive=key == 'rotor_inertia',
                       env=False)


def apply(m, d, ctrl, force, state, *, rotor_inertia, torque_limit, rise, fall, device='reference'):
    from neuron_sim.errors import OptionsError

    command = force['actuator_force']
    dtype, nu = command.dtype, command.shape[1]
    velocity, invweight, _ = load(m, d, dtype)
    if np.any(invweight <= 0):
        raise OptionsError('actuation Options.inserts: drive_clutch_sync needs every actuator to move a load with '
                           'inertia')
    load_inertia = (1 / invweight).astype(dtype)
    rotor_inertia, torque_limit, rise, fall = parameters(dtype, (nu,), rotor_inertia, torque_limit, rise, fall)
    result = ops.run('drive_clutch_sync', state['rotor_velocity'], velocity, state['pressure'], command,
                     timestep(m, dtype), rotor_inertia, load_inertia, torque_limit, rise, fall, device=device)
    return ({'actuator_force': result.actuator_force},
            {'rotor_velocity': result.rotor_velocity, 'pressure': result.history, 'work': result.dissipated_work,
             'locked': result.locked, 'load_velocity': result.qvel})
