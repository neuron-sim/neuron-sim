"""Heat exchange between SPH particles and the MPM grid after each step of the joined mpm-sph link.

The temperatures are the SPH ``temperature`` and the MPM added field ``temperature``, both taken from the state
after the step and both written back. The grid nodes are those of the MPM grid: their heat capacity and
temperature are the capacity-weighted particle temperature on the trilinear stencils of the MPM particles at the
positions after the step (``grid_capacity`` and ``grid_temperature`` of ``mpm_heat_transfer`` with no conductance),
and the nodes without capacity do not exchange. Each SPH particle links to the nodes of its trilinear stencil on
the same grid; its ``conductance`` (W/K) is split over them by the stencil weights. The heat each node gains is
gathered to the MPM particles by ``mpm_heat_transfer`` on the same stencils, as the boundary heat of the nodes.
Environments whose grids share an origin and a spacing go to the operator together. Both ``mpm_heat_transfer``
calls and the exchange run on the Sim's device (on the simulator, their kernels).

A valid MPM particle whose position, temperature or mass is not finite, and a valid SPH particle whose position
or temperature is not finite (a particle the SPH step froze), take no part and keep their temperatures: no node
takes their capacity or heat, so one such particle neither stops the batch nor spreads a NaN to its neighbours.
The other particles of its environment exchange as usual.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined
from neuron_sim.coupling.wiring.mpm_sph_heat import clean, live


def entry(sim, device, *, specific_heat, heat_capacity, conductance):
    frame = _joined.mpm_frame(sim, 'sph_mpm_heat_exchange', 'particle_position', 'particle_mass', 'particle_valid',
                              'grid_position', 'temperature')
    fluid = sim.solver('sph').read('pos', 'temperature', 'valid')
    mass = frame['particle_mass']
    dtype = mass.dtype
    shape = fluid['temperature'].shape
    heat = _joined.real(specific_heat, mass.shape, dtype)
    capacity = _joined.real(heat_capacity, shape, dtype)
    rate = _joined.real(conductance, shape, dtype)
    dt = dtype.type(sim._model.opt.timestep)
    mpm_live = live(frame['particle_valid'], frame['particle_position'], frame['temperature'], mass)
    mpm_out = frame['particle_valid'] & ~mpm_live
    sph_live = live(fluid['valid'], fluid['pos'], fluid['temperature'])
    sph_out = fluid['valid'] & ~sph_live
    position, temperature = clean(frame['particle_position'], mpm_out), clean(frame['temperature'], mpm_out)
    mass = clean(mass, mpm_out)
    pos = clean(fluid['pos'], sph_out).astype(dtype)
    grid, groups = _joined.mpm_grids(sim, frame['grid_position'])
    particle = frame['temperature'].copy()
    fluid_temperature = clean(fluid['temperature'], sph_out).astype(dtype)
    for rows, origin, spacing in groups:
        node, weight, mask = _joined.mpm_stencil(position[rows], mpm_live[rows], origin, spacing, grid)
        nodes = ops.run('mpm_heat_transfer', mass[rows], heat[rows], temperature[rows], mpm_live[rows], node,
                        weight.astype(dtype), mask, np.asarray(grid), 0, dtype.type(0), device=device)
        sph_node, sph_weight, sph_mask = _joined.mpm_stencil(pos[rows], sph_live[rows], origin, spacing, grid)
        result = ops.run('sph_mpm_heat_exchange', fluid_temperature[rows], nodes.grid_temperature, capacity[rows],
                         nodes.grid_capacity, sph_node, rate[rows][..., None] * sph_weight.astype(dtype), dt,
                         sph_live[rows], nodes.grid_capacity > 0, sph_mask, device=device)
        fluid_temperature[rows] = _joined.output(result, 'particle_temperature')
        gained = ops.run('mpm_heat_transfer', mass[rows], heat[rows], temperature[rows], mpm_live[rows], node,
                         weight.astype(dtype), mask, np.asarray(grid), 0, dtype.type(1),
                         boundary_power=np.asarray(_joined.output(result, 'grid_heat'), dtype), device=device)
        particle[rows] = gained.particle_temperature
    particle = np.where(mpm_out, frame['temperature'], particle)
    fluid_temperature = np.where(sph_out, fluid['temperature'].astype(dtype), fluid_temperature)
    sim.solver('mpm').write(temperature=particle)
    sim.solver('sph').write(temperature=np.where(sph_out, fluid['temperature'],
                                                 fluid_temperature.astype(fluid['temperature'].dtype)))
    return {'particle_temperature': fluid_temperature, 'temperature': particle}
