"""Force-stage member ``actuator_parallel_elastic``: force-limited drives in parallel with unilateral springs.

The force request of each drive is the actuator force of the law. Spring tensions are solved implicitly
with the joint inertia ``M`` and ``qfrc_applied``; the actuator force becomes drive plus spring force.
State ``actuator_parallel_elastic_spring_force``, ``_elastic_energy`` and, per environment, ``_drive_work``,
``_regen_work`` and ``_load_work`` of the last step.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.primitives.support import reference as _support

STAGE = 'force'
READS = ('M', 'qvel', 'qfrc_applied')
CONSTANTS = ('stiffness',)
OPTIONAL = ('rest_length', 'preload', 'force_min', 'force_max', 'enabled')


def state(constants):
    return (('spring_force', ('nu',), 'real'), ('elastic_energy', ('nu',), 'real'),
            ('drive_work', (1,), 'real'), ('regen_work', (1,), 'real'), ('load_work', (1,), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant; each scalar,
    per actuator or per environment: ``stiffness`` finite and nonnegative; ``rest_length`` and ``preload``
    finite; ``force_min`` below +inf, ``force_max`` above -inf and ``force_min <= force_max``; ``enabled`` a
    boolean mask."""
    name, shape = 'actuator_parallel_elastic', (model.nu,)
    chain.constant(name, 'stiffness', constants['stiffness'], shape, nonnegative=True, env=nenv)
    for key in ('rest_length', 'preload'):
        chain.constant(name, key, constants.get(key, 0.), shape, env=nenv)
    low = chain.constant(name, 'force_min', constants.get('force_min', -np.inf), shape, infinite='-', env=nenv)
    high = chain.constant(name, 'force_max', constants.get('force_max', np.inf), shape, infinite='+', env=nenv)
    chain.ordered(name, 'force_min', low, 'force_max', high)
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses it too)
    enabled = chain.boolean(name, 'enabled', constants.get('enabled', True))
    chain.constant(name, 'enabled', enabled, shape, env=nenv)


def apply(m, d, ctrl, force, state, *, stiffness, device='reference', **optional):
    candidate = force['actuator_force']
    result = ops.run('actuator_parallel_elastic', _support.full_m(m, d), d.actuator_moment, d.qvel, d.actuator_length,
                     candidate, stiffness, np.asarray(m.opt.timestep, dtype=candidate.dtype),
                     qfrc_applied=d.qfrc_applied, **optional, device=device)
    return ({'actuator_force': result.actuator_force},
            {'spring_force': result.spring_force, 'elastic_energy': result.elastic_energy,
             'drive_work': result.drive_work, 'regen_work': result.regen_work, 'load_work': result.load_work})
