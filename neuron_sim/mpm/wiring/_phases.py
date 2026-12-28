"""Per-phase grid fields shared by the two-field grid solves.

:func:`deposit` transfers the particles of each material phase to the grid separately with
``mpm_particle_grid`` (positions, masses and velocities at the start of the step, the active
particles of the step). :func:`solve` gives each phase its free velocity with ``mpm_grid_update``:
the node's force of the step (stress, force terms and ``external_force``) is shared between the
phases in proportion to their mass at the node, and every phase gets gravity, so the phases at a
node receive the same acceleration and their mass-weighted mean is the single-field free velocity. A node whose
total mass is at most the model's node mass floor (``mpm_grid_update.static.mass_floor``) takes no force in any
phase, as in the single-field update (each phase keeps its momentum and gravity); a light phase at a heavier node
keeps its share, since that share keeps its acceleration that of the node.
:func:`mass_gradient` transfers each phase's particle mass with this step's ``weight_gradient``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.core.mpm_grid_update.static import mass_floor
from neuron_sim.mpm.wiring import _ports, _thermal

__all__ = ['deposit', 'mass_gradient', 'solve']


def deposit(step, material, nphase):
    """Grid mass (nenv, nnode, phase) and momentum (nenv, nnode, phase, 3) of each phase."""
    frame = step.frame
    run = ops.reference('mpm_particle_grid')
    nenv, shape = len(frame.particle_mass), np.asarray(step.layout.grid_shape)
    mass = np.zeros((nenv, step.nnode, nphase), frame.particle_mass.dtype)
    momentum = np.zeros((*mass.shape, 3), mass.dtype)
    for row in range(nenv):
        rows = slice(row, row + 1)
        origin, spacing = _thermal.geometry(frame.grid_position, shape, row)
        for phase in range(nphase):
            valid = step.active[rows] & (material[rows] == phase)
            grid_mass, grid_momentum = run(frame.particle_position[rows], frame.particle_mass[rows],
                                           frame.particle_velocity[rows], valid, origin, spacing, shape)
            mass[row, :, phase] = grid_mass.reshape(step.nnode)
            momentum[row, :, phase] = grid_momentum.reshape(step.nnode, 3)
    return mass, momentum


def solve(step, mass, momentum):
    """Free velocity (nenv, nnode, phase, 3) of each phase from its mass and momentum."""
    total = step.force + step.frame.external_force
    whole = mass.sum(axis=-1)
    light = (whole > 0) & (whole <= np.asarray(mass_floor(step.model), dtype=whole.dtype))
    if light.any():
        total = np.where(light[..., None], total.dtype.type(0), total)
    share = np.zeros_like(mass)
    np.divide(mass, whole[..., None], out=share, where=whole[..., None] > 0)
    velocity = np.zeros_like(momentum)
    for phase in range(mass.shape[-1]):
        velocity[..., phase, :] = _ports.grid_update(step, np.ascontiguousarray(mass[..., phase]),
                                                     np.ascontiguousarray(momentum[..., phase, :]),
                                                     share[..., phase, None] * total, step.gravity)
    return velocity


def mass_gradient(step, material, nphase):
    """Spatial gradient of each phase's grid mass at the nodes, (nenv, nnode, phase, 3).

    ``weight_gradient`` is the derivative of a node's weight with respect to the particle position,
    so the gradient with respect to the node position is its negative.
    """
    frame = step.frame
    gradient = np.zeros((len(frame.particle_mass), step.nnode, nphase, 3), frame.particle_mass.dtype)
    env, particle, slot = np.nonzero(step.active[..., None] & frame.neighbor_valid)
    phase = material[env, particle]
    keep = (phase >= 0) & (phase < nphase)
    env, particle, slot, phase = env[keep], particle[keep], slot[keep], phase[keep]
    node = frame.node_index[env, particle, slot]
    contribution = frame.particle_mass[env, particle, None] * frame.weight_gradient[env, particle, slot]
    np.add.at(gradient, (env, node, phase), -contribution)
    return gradient
