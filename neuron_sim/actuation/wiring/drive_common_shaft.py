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
from neuron_sim.actuation.wiring import chain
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


def _rows(name, items, width):
    """Each array of ``items`` (``{key: (width,) or (envs, width)}``) as (envs, width), one ``envs`` for all."""
    lengths = {len(value) for value in items.values() if np.ndim(value) == 2} - {1}
    if len(lengths) > 1:
        chain.refuse(name, f'constants {", ".join(items)} have environment axes of different lengths')
    envs = lengths.pop() if lengths else 1
    return {key: np.broadcast_to(value, (envs, width[key])) for key, value in items.items()}


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    shaft = np.asarray(constants['shaft_id'])
    if shaft.shape != (model.nu,) or shaft.dtype.kind not in 'iu' or np.any(shaft < -1) or np.all(shaft < 0):
        raise OptionsError('actuation Options.inserts: drive_common_shaft needs shaft_id as nu shaft indices or -1, '
                           'at least one shaft')
    # what the reference refuses at the step, refused here for every device (the kernel's prepare and run refuse
    # them too): load_inertia and load_damping finite and nonnegative on every shaft; gear finite, rotor_inertia and
    # rotor_damping finite and nonnegative on every connected rotor (enabled, shaft_id not -1); every shaft that is
    # not fixed with positive effective inertia (load_inertia plus gear**2 * rotor_inertia of its rotors)
    name, nu, shafts = 'drive_common_shaft', model.nu, int(shaft.max()) + 1
    items, width = {}, {}
    for key, default in (('load_inertia', None), ('load_damping', 0)):
        value = constants[key] if default is None else constants.get(key, default)
        items[key], width[key] = chain.constant(name, key, value, (shafts,), nonnegative=True, env=nenv), shafts
    for key, default in (('enabled', True), ('fixed', False)):
        items[key] = np.asarray(constants.get(key, default), dtype=bool)
        width[key] = nu if key == 'enabled' else shafts
        chain.constant(name, key, items[key], (width[key],), env=nenv)
    for key, default in (('gear', None), ('rotor_inertia', None), ('rotor_damping', 0)):
        value = constants[key] if default is None else constants.get(key, default)
        try:
            items[key], width[key] = np.asarray(value, dtype=np.float64), nu
        except (TypeError, ValueError):
            chain.refuse(name, f'constant {key} must be a float or float array, got {value!r}')
        chain.constant(name, key, np.zeros(items[key].shape), (nu,), env=nenv)  # its shape; values checked below
    with np.errstate(over='ignore', invalid='ignore'):
        rows = {key: value.astype(np.float32) if value.dtype != np.bool_ else value
                for key, value in _rows(name, items, width).items()}
        active = rows['enabled'] & (shaft != -1)
        for key in ('gear', 'rotor_inertia', 'rotor_damping'):
            bad = active & ~np.isfinite(rows[key])
            if key != 'gear':
                bad |= active & (rows[key] < 0)
            if np.any(bad):
                rule = 'finite' if key == 'gear' else 'finite and nonnegative'
                chain.refuse(name, f'constant {key} must be {rule} in float32 on every connected rotor, got '
                                   f'{rows[key][bad].flat[0]!r}')
        mass = np.array(rows['load_inertia'])
        index = np.nonzero(active)
        np.add.at(mass, (index[0], shaft[index[1]]), (rows['gear']**2 * rows['rotor_inertia'])[index])
    if np.any(~rows['fixed'] & (mass <= 0)):
        chain.refuse(name, 'needs every shaft that is not fixed to have positive inertia (load_inertia plus gear**2 '
                           'rotor_inertia of its connected rotors)')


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
