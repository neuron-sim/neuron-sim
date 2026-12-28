"""Sequential inelastic momentum exchange on a multi-material MPM grid."""

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.primitives.vector_math.reference import norm, normalize_with_norm


def mpm_phase_exchange(
    mass, momentum, mass_gradient, friction, material, node_index, weight, particle_valid, neighbor_valid
):
    """Return corrected momentum, net impulse, grid velocity and PIC velocity.

    Mass is (env, node, phase); momentum and spatial mass gradient append xyz.
    For i < j the normal from i to j follows grad(log mass_j) - grad(log mass_i)
    at the grid point (not derivatives with respect to particle coordinates).
    Sweep pairs once in lexicographic order, skipping absent phases and
    directions shorter than 1e-15. Nonnegative friction broadcasts to (env, node). Empty phases
    retain their momentum but have zero velocity; a phase mass at or below the smallest normal
    number of the dtype is empty (``mpm_grid_update.static.held``). Real arrays share precision.

    Material and particle_valid are (env, particle); node_index, weight and
    neighbor_valid append a slot axis. Sum valid positive weights as supplied.
    """
    occupied = held(mass)
    friction = np.broadcast_to(np.asarray(friction, dtype=mass.dtype), mass.shape[:2])
    velocity = np.zeros_like(momentum)
    gradient = np.zeros_like(momentum)
    velocity[occupied] = momentum[occupied] / mass[occupied, None]
    gradient[occupied] = mass_gradient[occupied] / mass[occupied, None]
    impulse = np.zeros_like(momentum)
    for first in range(mass.shape[2]):
        for second in range(first + 1, mass.shape[2]):
            env, node = np.nonzero(occupied[..., first] & occupied[..., second])
            left, right = (env, node, first), (env, node, second)
            axis = gradient[right] - gradient[left]
            normal, length = normalize_with_norm(axis)
            relative = velocity[left] - velocity[right]
            closing = np.sum(relative * normal, axis=-1)
            hit = (length >= 1e-15) & (closing > 0)
            if not hit.any():
                continue

            env, node = env[hit], node[hit]
            left, right = (env, node, first), (env, node, second)
            approach = closing[hit, None] * normal[hit]
            tangent = relative[hit] - approach
            speed = norm(tangent)
            limit = friction[env, node] * closing[hit]
            fraction = np.minimum(speed, limit) / np.where(speed > 0, speed, 1)
            small = np.minimum(mass[left], mass[right])
            large = np.maximum(mass[left], mass[right])
            reduced = small / (1 + small / large)
            transfer = reduced[:, None] * (approach + fraction[:, None] * tangent)
            impulse[left] -= transfer
            impulse[right] += transfer
            for index in (left, right):
                velocity[index] = (momentum[index] + impulse[index]) / mass[index][:, None]

    active = particle_valid[..., None] & neighbor_valid & (weight > 0)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    phase = material[env, particle]
    if np.any(node < 0) or np.any(node >= mass.shape[1]):
        raise IndexError('active node index outside grid')
    if np.any(phase < 0) or np.any(phase >= mass.shape[2]):
        raise IndexError('active material outside grid')
    pic = np.zeros((*material.shape, 3), dtype=mass.dtype)
    np.add.at(pic, (env, particle), weight[env, particle, slot, None] * velocity[env, node, phase])
    return momentum + impulse, impulse, velocity, pic
