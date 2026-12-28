"""Force-stage member ``drive_common_shaft``: geared rotors on shared shafts, advanced with implicit drag.

Constant ``shaft_id`` (nu,) connects each actuator's rotor to a shaft (-1: not connected); the shafts are
``0 .. max(shaft_id)``. The law actuator force is the torque on each rotor (``gear`` = rotor speed /
shaft speed, ``rotor_inertia``, optional ``rotor_damping``); each shaft carries ``load_inertia``, optional
``load_damping`` and input ``drive_common_shaft_load_torque`` (N m per shaft; ``Options(initial=...)`` and
``Solver.write``; zero: unloaded). The actuator force itself is not changed: the shafts are a drivetrain
of their own, advanced over the timestep. State ``drive_common_shaft_shaft_velocity`` is fed back on the
next step; ``_shaft_acceleration``, ``_support_torque`` (per shaft), ``_rotor_velocity``,
``_reaction_torque`` (on each rotor), ``_drive_power`` and ``_transmitted_power`` (per actuator) report the
step. Optional ``enabled`` (scalar or one flag per actuator) disconnects rotors; optional ``fixed`` (scalar
or one flag per shaft) holds shafts at rest.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ()
CONSTANTS = ('shaft_id', 'gear', 'rotor_inertia', 'load_inertia')
OPTIONAL = ('rotor_damping', 'load_damping', 'enabled', 'fixed')
INPUTS = ('load_torque',)


def _shafts(constants):
    return int(np.max(constants['shaft_id'])) + 1


def state(constants):
    shafts = _shafts(constants)
    return (('load_torque', (shafts,), 'real'), ('shaft_velocity', (shafts,), 'real'),
            ('shaft_acceleration', (shafts,), 'real'), ('support_torque', (shafts,), 'real'),
            ('rotor_velocity', ('nu',), 'real'), ('reaction_torque', ('nu',), 'real'),
            ('drive_power', ('nu',), 'real'), ('transmitted_power', ('nu',), 'real'))


def check(model, constants):
    from neuron_sim.errors import OptionsError

    shaft = np.asarray(constants['shaft_id'])
    if shaft.shape != (model.nu,) or shaft.dtype.kind not in 'iu' or np.any(shaft < -1) or np.all(shaft < 0):
        raise OptionsError('actuation Options.inserts: drive_common_shaft needs shaft_id as nu shaft indices or -1, '
                           'at least one shaft')


def apply(m, d, ctrl, force, state, *, shaft_id, gear, rotor_inertia, load_inertia, enabled=True, fixed=False,
          device='reference', **damping):
    torque = force['actuator_force']
    result = ops.run(
        'drive_common_shaft', state['shaft_velocity'], load_inertia, state['load_torque'], np.asarray(shaft_id), gear,
        rotor_inertia, torque, timestep(m, torque.dtype), enabled=np.asarray(enabled, dtype=bool),
        fixed=np.asarray(fixed, dtype=bool), **damping, device=device)
    return ({'actuator_force': torque},
            {'shaft_velocity': result.shaft_velocity, 'shaft_acceleration': result.shaft_acceleration,
             'support_torque': result.support_torque, 'rotor_velocity': result.rotor_velocity,
             'reaction_torque': result.reaction_torque, 'drive_power': result.drive_power,
             'transmitted_power': result.transmitted_power})
