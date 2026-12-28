"""Two-material MPM transfer with local inelastic Coulomb contact."""

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.primitives.vector_math.reference import norm


def mpm_multimaterial(mass, velocity, material, node_index, weight, normal, friction, particle_valid, neighbor_valid):
    """Return grid mass, incoming momentum, impulse, corrected grid velocity and PIC velocity.

    Mass, integer material (0 or 1) and particle_valid are (env, particle).
    Velocity adds xyz; node_index, weight and neighbor_valid add a slot axis.
    Only positive mass and positive weights in enabled slots participate.
    Weights are used as given in both transfers. Unsupported particles return zero.

    Normal (node, 3) or (env, node, 3) points from 0 to 1; zero disables
    contact. Nonnegative friction broadcasts to (env, node). Grid mass has
    shape (env, node, 2); grid vectors append xyz. All reals share precision.
    Corrected momentum is incoming momentum plus impulse. A phase whose node
    mass is at or below the smallest normal number of the dtype is absent
    (``mpm_grid_update.static.held``: its reciprocal is inf on the device):
    velocity 0, no contact.
    """
    shape = (len(mass), normal.shape[-2])
    normal = np.broadcast_to(normal, (*shape, 3))
    friction = np.broadcast_to(np.asarray(friction, dtype=mass.dtype), shape)
    active = (particle_valid & (mass > 0))[..., None] & neighbor_valid & (weight > 0)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    phase = material[env, particle]
    if np.any(node < 0) or np.any(node >= shape[1]):
        raise IndexError('active node index outside grid')
    if np.any(phase < 0) or np.any(phase > 1):
        raise IndexError('active material must be 0 or 1')

    grid_mass = np.zeros((*shape, 2), dtype=mass.dtype)
    momentum = np.zeros((*shape, 2, 3), dtype=mass.dtype)
    index = (env, node, phase)
    weights = weight[env, particle, slot]
    contribution = weights * mass[env, particle]
    np.add.at(grid_mass, index, contribution)
    np.add.at(momentum, index, contribution[:, None] * velocity[env, particle])

    occupied = held(grid_mass)
    grid_velocity = np.zeros_like(momentum)
    grid_velocity[occupied] = momentum[occupied] / grid_mass[occupied, None]
    impulse = np.zeros_like(momentum)
    rows, nodes = np.nonzero(occupied.all(axis=-1))
    axis = normal[rows, nodes]
    length = norm(axis)
    axis = axis / np.where(length > 0, length, 1)[:, None]
    relative = grid_velocity[rows, nodes, 0] - grid_velocity[rows, nodes, 1]
    closing = np.sum(relative * axis, axis=-1)
    hit = closing > 0
    rows, nodes = rows[hit], nodes[hit]
    approach = closing[hit, None] * axis[hit]
    tangent = relative[hit] - approach
    speed = norm(tangent)
    limit = friction[rows, nodes] * closing[hit]
    fraction = np.divide(np.minimum(speed, limit), speed, out=np.zeros_like(speed), where=speed > 0)
    masses = grid_mass[rows, nodes]
    lighter = masses.min(axis=-1)
    reduced = lighter / (1 + lighter / masses.max(axis=-1))
    transfer = reduced[:, None] * (approach + fraction[:, None] * tangent)
    impulse[rows, nodes, 0] = -transfer
    impulse[rows, nodes, 1] = transfer
    grid_velocity[rows, nodes] = (momentum[rows, nodes] + impulse[rows, nodes]) / masses[..., None]

    particle_velocity = np.zeros_like(velocity)
    np.add.at(particle_velocity, (env, particle), weights[:, None] * grid_velocity[index])
    return grid_mass, momentum, impulse, grid_velocity, particle_velocity
