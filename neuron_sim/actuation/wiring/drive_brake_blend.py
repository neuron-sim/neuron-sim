"""Force-stage member ``drive_brake_blend``: regenerative and friction braking on shared shafts, one store.

Constant ``shaft_id`` (nu,) puts each actuator on a shaft (-1: not on a shaft; such actuators keep their
force); its slots are the actuators with ``shaft_id >= 0`` in index order. The shafts are
``0 .. max(shaft_id)``, each with at least one slot; a shaft's speed is the actuator velocity of its first
slot in the step. A law force that opposes its shaft's speed is a brake request of that magnitude; any
other law force is drive torque, overridden on a shaft that is braking. Brake requests are shared between
regeneration (the backdrive curve ``speed``/``brake``, (slots, knots), above optional ``cutoff``) and
friction (``friction_limit``), stopping no faster than ``inertia`` (per shaft) allows within the timestep;
recovered energy (optional ``efficiency``) charges one store per environment (``capacity`` in joules,
``charge_limit`` in watts). The blended torques replace the law forces of the slots; the step itself
integrates the joint velocities with them. State ``drive_brake_blend_energy`` (per environment; zero:
empty) is fed back on the next step; ``_shaft_velocity`` (the shafts' speed at the end of the step),
``_regen_force``, ``_friction_force``, ``_recovered_energy``, ``_heat`` (per slot) and ``_unmet_force``
(per shaft) report the step. Optional ``enabled`` is a scalar or one flag per slot.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ()
CONSTANTS = ('shaft_id', 'inertia', 'speed', 'brake', 'friction_limit', 'capacity', 'charge_limit')
OPTIONAL = ('cutoff', 'efficiency', 'enabled')


def _slots(shaft_id):
    return np.flatnonzero(np.asarray(shaft_id) >= 0)


def state(constants):
    slots = len(_slots(constants['shaft_id']))
    shafts = int(np.max(constants['shaft_id'])) + 1
    return (('energy', (1,), 'real'), ('shaft_velocity', (shafts,), 'real'), ('regen_force', (slots,), 'real'),
            ('friction_force', (slots,), 'real'), ('recovered_energy', (slots,), 'real'),
            ('heat', (slots,), 'real'), ('unmet_force', (shafts,), 'real'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    shaft = np.asarray(constants['shaft_id'])
    used = shaft[shaft >= 0]
    if (shaft.shape != (model.nu,) or shaft.dtype.kind not in 'iu' or np.any(shaft < -1) or not used.size
            or not np.array_equal(np.unique(used), np.arange(used.max() + 1))):
        raise OptionsError('actuation Options.inserts: drive_brake_blend needs shaft_id as nu shaft indices or -1, '
                           'every shaft 0 .. max with a slot')
    # what the reference refuses at the step, refused here for every device (the kernel does not check them);
    # the shapes: inertia broadcasts to (nenv, shafts), capacity, charge_limit and efficiency to (nenv,),
    # friction_limit, cutoff and enabled (made boolean by apply) to (nenv, slots)
    name, shafts, slots = 'drive_brake_blend', (int(used.max()) + 1,), used.shape
    chain.constant(name, 'inertia', constants['inertia'], shafts, positive=True, env=nenv)
    for key in ('capacity', 'charge_limit'):
        chain.constant(name, key, constants[key], (), nonnegative=True, env=nenv)
    chain.constant(name, 'friction_limit', constants['friction_limit'], slots, nonnegative=True, env=nenv)
    chain.constant(name, 'cutoff', constants.get('cutoff', 0), slots, nonnegative=True, env=nenv)
    chain.constant(name, 'enabled', np.asarray(constants.get('enabled', True), dtype=bool), slots, env=nenv)
    efficiency = chain.constant(name, 'efficiency', constants.get('efficiency', 1), (), positive=True, env=nenv)
    if np.any(efficiency > 1):
        chain.refuse(name, f'constant efficiency must lie in (0, 1], got {efficiency[efficiency > 1].flat[0]!r}')
    speed, brake = (np.asarray(constants[key], dtype=np.float64) for key in ('speed', 'brake'))
    if speed.ndim != 2 or speed.shape[0] != used.size or speed.shape[1] < 2 or brake.shape != speed.shape:
        chain.refuse(name, f'needs speed and brake as ({used.size}, knots) tables with at least two knots, one row '
                           'per shaft slot')
    chain.values(name, 'brake', brake, nonnegative=True)
    chain.increasing(name, 'speed', chain.values(name, 'speed', speed))
    if np.any(speed[:, 0] != 0):
        chain.refuse(name, 'constant speed must start at zero speed in every row')


def apply(m, d, ctrl, force, state, *, shaft_id, inertia, speed, brake, friction_limit, capacity, charge_limit,
          enabled=True, device='reference', **optional):
    candidate = force['actuator_force']
    slots = _slots(shaft_id)
    shaft = np.asarray(shaft_id)[slots]
    first = np.unique(shaft, return_index=True)[1]
    velocity = d.actuator_velocity[:, slots][:, first]
    law = candidate[:, slots]
    opposing = law * velocity[:, shaft] < 0
    result = ops.run(
        'drive_brake_blend', velocity, inertia, shaft, np.where(opposing, np.abs(law), 0), speed, brake, friction_limit,
        state['energy'][:, 0], capacity, charge_limit, timestep(m, candidate.dtype),
        drive_force=np.where(opposing, 0, law), enabled=np.asarray(enabled, dtype=bool), **optional, device=device)
    after = candidate.copy()
    after[:, slots] = result.actuator_force
    return ({'actuator_force': after},
            {'energy': result.energy, 'shaft_velocity': result.shaft_velocity, 'regen_force': result.regen_force,
             'friction_force': result.friction_force, 'recovered_energy': result.recovered_energy,
             'heat': result.heat, 'unmet_force': result.unmet_force})
