"""Drag between material phases, released as heat, as a grid term.

``Options(force_terms=(ops.Use('mpm_interface_dissipation', nphase=..., specific_heat=..., impulse_limit=...),))``

It runs after the stress stage, before the grid solve, on this step's particle-to-grid transfer. The
particles of each phase (added field ``material_id``, 0 to ``nphase - 1``) are transferred to the grid
separately with ``mpm_particle_grid`` (positions, masses and velocities at the start of the step, the
same trilinear weights as the step's stencil): per-phase mass, momentum and heat capacity (mass times
``specific_heat``). The operator drags the phases at each node toward one velocity and turns the lost
kinetic energy into heat, which raises the added field ``temperature`` (K) of the particles through the
step's stencil (``node_index``, ``weight``, ``neighbor_valid``). The drag conserves the momentum of each
node, so the single velocity field of the advance and ``grid_force`` are unchanged; the particle velocity
increments it returns are superseded by the gather of this step and are not kept, nor are the per-phase
grid fields and pair heats. Constants: ``nphase`` (int), ``specific_heat`` (J/(kg K), scalar or
(nenv, nparticle)) and ``impulse_limit`` (largest drag impulse per node pair, scalar or (nenv, nnode)).
A particle with a material outside [0, nphase) on the grid is refused by the operator (IndexError).
Only with the PIC transfer: ``ns.mpm.Options`` refuses another ``transfer``, whose stencil the
trilinear phase deposit would not match.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _ports, _thermal

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('nphase', 'specific_heat', 'impulse_limit')
OPTIONAL = {}
READS = ()


def _phases(step, nphase, capacity):
    """Per-phase grid mass, momentum and heat capacity: (nenv, nnode, phase) and (nenv, nnode, phase, 3)."""
    frame = step.frame
    deposit = ops.reference('mpm_particle_grid')
    nenv, nnode, shape = len(frame.particle_mass), step.nnode, np.asarray(step.layout.grid_shape)
    mass = np.zeros((nenv, nnode, nphase), frame.particle_mass.dtype)
    momentum = np.zeros((*mass.shape, 3), mass.dtype)
    heat = np.zeros_like(mass)
    for row in range(nenv):
        rows = slice(row, row + 1)
        origin, spacing = _thermal.geometry(frame.grid_position, shape, row)
        for phase in range(nphase):
            valid = step.active[rows] & (frame.material_id[rows] == phase)
            grid_mass, grid_momentum = deposit(
                frame.particle_position[rows], frame.particle_mass[rows], frame.particle_velocity[rows], valid,
                origin, spacing, shape)
            mass[row, :, phase] = grid_mass.reshape(nnode)
            momentum[row, :, phase] = grid_momentum.reshape(nnode, 3)
            heat[row, :, phase] = deposit(
                frame.particle_position[rows], capacity[rows], frame.particle_velocity[rows], valid, origin,
                spacing, shape)[0].reshape(nnode)
    return mass, momentum, heat


def run(step, nphase, specific_heat, impulse_limit):
    frame = step.frame
    capacity = frame.particle_mass * _thermal.per_particle(specific_heat, frame.particle_mass)
    mass, momentum, heat = _phases(step, int(nphase), capacity)
    sizes = dict(nnode=step.nnode, nphase=int(nphase), nparticle=frame.node_index.shape[1],
                 nneighbor=frame.node_index.shape[2])
    result = _ports.stage(
        step, 'mpm_interface_dissipation', (
            mass, momentum, heat, impulse_limit, frame.particle_velocity, frame.temperature, frame.material_id,
            frame.node_index, frame.weight, step.active, frame.neighbor_valid), sizes=sizes,
        temperature=frame.temperature)
    step.set(temperature=result.temperature)
