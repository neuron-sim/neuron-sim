"""Solid-volume conserving porosity and implicit two-phase MPM drag."""

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held


def mpm_porosity_evolution(
    mass, velocity, material, node_index, weight, node_count, reference_volume, volume_ratio,
    reference_porosity, reference_permeability, porosity_min, porosity_max, viscosity, dt,
    particle_valid, neighbor_valid,
):
    """Return porosity, clipped, permeability, grid porosity, grid permeability,
    grid mass, incoming momentum, impulse, grid velocity, dissipation and PIC velocity.

    Particle fields are (env, particle), velocities append xyz and stencils
    append slot. Material 0 carries porous bulk volume V0*J; material 1 is
    fluid. Only enabled positive masses and valid positive weights transfer,
    without renormalization. Pore fields are zero outside the solid support.
    Solid parameters and bounds broadcast to mass; viscosity broadcasts to
    (env, node), dt is scalar or (env,). All computations use mass precision.

    Grid pore fields are current bulk volume averages. The nodal Darcy force
    on solid is viscosity * volume * porosity**2 / permeability times the
    new fluid-minus-solid velocity. Dissipation is nodal kinetic energy loss
    before PIC. Grid mass is (env, node, 2); phase vectors append xyz. A
    phase mass or bulk volume at or below the smallest normal number of the
    dtype counts as none (``mpm_grid_update.static.held``: its reciprocal is
    inf on the device): velocity 0, no exchange, pore averages 0.
    """
    dtype = mass.dtype
    grid = (len(mass), node_count)
    if dtype not in (np.float32, np.float64) or material.dtype.kind not in 'iu' or node_index.dtype.kind not in 'iu':
        raise ValueError('expected floating mass and integer material and node indices')
    viscosity = np.broadcast_to(np.asarray(viscosity, dtype=dtype), grid)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(mass),))
    if not np.all(np.isfinite(viscosity) & (viscosity >= 0)) or not np.all(np.isfinite(dt) & (dt >= 0)):
        raise ValueError('viscosity and dt must be finite and nonnegative')

    live = particle_valid & (mass > 0)
    if np.any((material[live] < 0) | (material[live] > 1)):
        raise IndexError('material must be solid (0) or fluid (1)')
    solid = live & (material == 0)
    initial_volume, ratio, initial, base, lower, upper = (
        np.broadcast_to(np.asarray(field, dtype=dtype), mass.shape)[solid]
        for field in (reference_volume, volume_ratio, reference_porosity, reference_permeability,
                      porosity_min, porosity_max)
    )
    if not (all(np.all(np.isfinite(field)) for field in (initial_volume, ratio, initial, base, lower, upper))
            and np.all((initial_volume > 0) & (ratio > 0) & (base > 0) & (initial > 0) & (initial < 1))
            and np.all((lower > 0) & (lower <= upper) & (upper < 1))):
        raise ValueError('invalid solid volume, porosity, permeability or bounds')

    volume = np.zeros_like(mass)
    porosity = np.zeros_like(mass)
    clipped = np.zeros_like(solid)
    permeability = np.zeros_like(mass)
    volume[solid] = initial_volume * ratio
    raw = (ratio - 1 + initial) / ratio
    limited = np.clip(raw, lower, upper)
    porosity[solid] = limited
    clipped[solid] = (raw < lower) | (raw > upper)
    permeability[solid] = base * (limited / initial) ** 3 * ((1 - initial) / (1 - limited)) ** 2

    env, particle, slot = np.nonzero(live[..., None] & neighbor_valid & (weight > 0))
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= node_count):
        raise IndexError('active node outside grid')
    phase = material[env, particle]
    index = (env, node, phase)
    weights = weight[env, particle, slot].astype(dtype, copy=False)
    contribution = weights * mass[env, particle]
    grid_mass = np.zeros((*grid, 2), dtype=dtype)
    momentum = np.zeros((*grid, 2, 3), dtype=dtype)
    np.add.at(grid_mass, index, contribution)
    np.add.at(momentum, index, contribution[:, None] * velocity[env, particle])
    bulk = np.zeros(grid, dtype=dtype)
    share = weights * volume[env, particle]
    np.add.at(bulk, (env, node), share)

    def average(field):
        total = np.zeros_like(bulk)
        np.add.at(total, (env, node), share * field[env, particle])
        return np.divide(total, bulk, out=np.zeros_like(bulk), where=held(bulk))

    grid_porosity = average(porosity)
    grid_permeability = average(permeability)
    occupied = held(grid_mass)
    speed = np.zeros_like(momentum)
    speed[occupied] = momentum[occupied] / grid_mass[occupied, None]
    impulse = np.zeros_like(momentum)
    dissipation = np.zeros_like(bulk)
    pair = occupied.all(axis=-1) & (viscosity > 0) & (dt[:, None] > 0)
    masses = grid_mass[pair]
    lighter = masses.min(axis=1)
    reduced = lighter / (1 + lighter / masses.max(axis=1))
    relative = speed[pair, 1] - speed[pair, 0]
    strength = dt[np.nonzero(pair)[0]] * viscosity[pair] * bulk[pair] * grid_porosity[pair] ** 2
    fraction = strength / (strength + reduced * grid_permeability[pair])
    transfer = (reduced * fraction)[:, None] * relative
    impulse[pair, 0] = transfer
    impulse[pair, 1] = -transfer
    speed[pair] += impulse[pair] / masses[..., None]
    dissipation[pair] = (1 - fraction / 2) * np.sum(transfer * relative, axis=-1)
    pic = np.zeros_like(velocity, dtype=dtype)
    np.add.at(pic, (env, particle), weights[:, None] * speed[index])
    return (porosity, clipped, permeability, grid_porosity, grid_permeability, grid_mass,
            momentum, impulse, speed, dissipation, pic)
