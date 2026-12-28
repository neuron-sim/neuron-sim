"""Conservative SPH–MPM drag on a supplied particle-to-grid stencil."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held


class Drag(NamedTuple):
    interface_velocity: np.ndarray
    relative_velocity: np.ndarray
    particle_impulse: np.ndarray
    grid_impulse: np.ndarray
    particle_momentum: np.ndarray
    grid_momentum: np.ndarray


def sph_mpm_drag(particle_mass, particle_momentum, grid_mass, grid_momentum, node_index, weight,
                 particle_valid, neighbor_valid, region, phase_mask, drag, dt) -> Drag:
    """Exchange momentum simultaneously, using only incoming velocities.

    Particle mass, validity and coupling region are (E,P); grid mass and
    phase_mask are (E,N,F). Momenta append xyz. Local node_index, weight
    and neighbor_valid are (E,P,S). Only enabled positive finite weights
    and masses with finite momentum contribute; a node-phase or a particle of mass
    at or below the smallest normal number of the dtype is empty
    (``mpm_grid_update.static.held``: its reciprocal is inf on the device), and a
    particle whose total sum_k(w_ik M_k) is at or below it has no support.
    Repeated slots add.

    For node-phase j, normalize a_ij = w_ij M_j / sum_k(w_ik M_k).
    Relative velocity r_i = sum_j a_ij (u_j - v_i). With L_j = sum_i a_ij,
    J_i = min(drag*dt, 1/(1/m_i + sum_j a_ij L_j/M_j)) r_i.
    The cap uses the row sum of the inverse mass response, including
    other particles on shared nodes. Grid impulse is -sum_i a_ij J_i.
    drag (kg/s) and dt (s) are nonnegative scalars or per environment.
    Unsupported particles have zero diagnostics and keep their momentum.
    """
    dtype = particle_mass.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (particle_momentum, grid_mass, grid_momentum, weight)
    ):
        raise TypeError('mass, momentum and weight must share float32 or float64 precision')
    if particle_mass.ndim != 2 or grid_mass.ndim != 3 or len(grid_mass) != len(particle_mass):
        raise ValueError('expected particle (E,P) and grid (E,N,F) masses')
    if particle_momentum.shape != (*particle_mass.shape, 3) or grid_momentum.shape != (*grid_mass.shape, 3):
        raise ValueError('momentum must append xyz to mass')
    if weight.ndim != 3 or weight.shape[:2] != particle_mass.shape or node_index.shape != weight.shape:
        raise ValueError('expected stencil (E,P,S)')
    if node_index.dtype.kind not in 'iu':
        raise TypeError('node indices must be integers')
    for mask, field in ((particle_valid, particle_mass), (region, particle_mass),
                        (phase_mask, grid_mass), (neighbor_valid, weight)):
        if mask.dtype != np.bool_ or mask.shape != field.shape:
            raise ValueError('expected matching boolean mask')
    drag, dt = (np.broadcast_to(np.asarray(value, dtype=dtype), (len(particle_mass),)) for value in (drag, dt))
    if not all(np.isfinite(value).all() and (value >= 0).all() for value in (drag, dt)):
        raise ValueError('drag and dt must be finite and nonnegative')

    active = particle_valid & region & np.isfinite(particle_mass) & held(particle_mass)
    active &= np.isfinite(particle_momentum).all(axis=-1)
    slots = np.nonzero(active[..., None] & neighbor_valid & np.isfinite(weight) & (weight > 0))
    nodes = node_index[slots]
    if np.any(nodes < 0) or np.any(nodes >= grid_mass.shape[1]):
        raise IndexError('active node outside grid')
    occupied = phase_mask & np.isfinite(grid_mass) & held(grid_mass)
    occupied &= np.isfinite(grid_momentum).all(axis=-1)
    link, phase = np.nonzero(occupied[slots[0], nodes])
    env = slots[0][link]
    particle = env, slots[1][link]
    grid = env, nodes[link], phase
    amount = weight[slots][link] * grid_mass[grid]
    total = np.zeros_like(particle_mass)
    np.add.at(total, particle, amount)
    supported = held(total)
    share = np.divide(amount, total[particle], out=np.zeros_like(amount), where=supported[particle])
    load = np.zeros_like(grid_mass)
    np.add.at(load, grid, share)
    response = np.zeros_like(particle_mass)
    np.add.at(response, particle, share * load[grid] / grid_mass[grid])

    velocity = np.zeros_like(particle_momentum)
    velocity[supported] = particle_momentum[supported] / particle_mass[supported, None]
    node_velocity = grid_momentum[grid] / grid_mass[grid][:, None]
    difference = node_velocity - velocity[particle]
    relative = np.zeros_like(velocity)
    np.add.at(relative, particle, share[:, None] * difference)
    cap = 1 / (1 / particle_mass[supported] + response[supported])
    scale = np.minimum((drag * dt)[np.nonzero(supported)[0]], cap)
    impulse = np.zeros_like(velocity)
    impulse[supported] = scale[:, None] * relative[supported]
    reaction = np.zeros_like(grid_momentum)
    np.add.at(reaction, grid, -share[:, None] * impulse[particle])
    updated_particle = particle_momentum.copy()
    updated_grid = grid_momentum.copy()
    np.add(particle_momentum, impulse, out=updated_particle, where=impulse != 0)
    np.add(grid_momentum, reaction, out=updated_grid, where=reaction != 0)
    return Drag(velocity + relative, relative, impulse, reaction, updated_particle, updated_grid)
