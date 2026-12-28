"""Force-stage member ``drive_end_cushion``: unilateral end cushions in actuator length space.

State ``drive_end_cushion_stored_energy`` and ``drive_end_cushion_dissipated_power`` per actuator.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('onset', 'stiffness', 'cubic', 'compression', 'rebound')


def state(constants):
    return (('stored_energy', ('nu',), 'real'), ('dissipated_power', ('nu',), 'real'))


def check(model, constants):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant: each of
    shape (nu, 2) exactly (lower end, upper end) and finite; ``onset`` ordered, the others nonnegative."""
    name, shape = 'drive_end_cushion', (model.nu, 2)
    onset = chain.table(name, 'onset', constants['onset'], shape)
    chain.ordered(name, 'onset[:, 0]', onset[:, 0], 'onset[:, 1]', onset[:, 1])
    for key in CONSTANTS[1:]:
        chain.table(name, key, constants[key], shape, nonnegative=True)


def apply(m, d, ctrl, force, state, *, onset, stiffness, cubic, compression, rebound, device='reference'):
    dtype = d.qvel.dtype
    tables = (np.asarray(value, dtype=dtype) for value in (onset, stiffness, cubic, compression, rebound))
    result = ops.run('drive_end_cushion', d.actuator_moment, d.qvel, d.actuator_length, force['actuator_force'],
                     *tables, device=device)
    return ({'actuator_force': result.actuator_force},
            {'stored_energy': result.stored_energy, 'dissipated_power': result.dissipated_power})
