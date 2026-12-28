"""Conservative distributed mass exchange on fixed SPH particle slots."""

import numpy as np


def sph_volume_sources(pos, vel, mass, temperature, heat_capacity, valid, source_pos, mass_rate,
                       source_vel, source_temperature, source_specific_heat, source_valid,
                       smoothing_length, dt, min_mass=0., *, box=None):
    """Apply one step at the supplied centers; refresh source_pos each step for motion.

    Particle fields (E,N), source fields (E,S), xyz vectors with a trailing 3.
    heat_capacity is total J/K, source_specific_heat is J/(kg K). Positive
    mass_rate (kg/s) injects material; sinks take the particle's old state.
    Each Poly6 row is normalized over active particles within its radius.
    All sinks share the old mass above min_mass proportionally, without
    redistribution or borrowing from concurrent injections. Empty slots after
    draining retain velocity and temperature but are inactive next step.

    weight and transfer (kg) are (E,S,N). requested_mass, applied_mass,
    unmet_mass, momentum and heat are signed per-source step totals, positive
    into the fluid. Invalid particles and disabled sources do not participate.

    With box = (box_size, periodic), xyz lengths and flags, source-particle
    offsets take minimum images on the periodic axes (keep the radius below
    half the box there).
    """
    return _volume_sources(pos, vel, mass, temperature, heat_capacity, valid, source_pos, mass_rate, source_vel,
                           source_temperature, source_specific_heat, source_valid, smoothing_length, dt, min_mass,
                           box=box)


def _volume_sources(pos, vel, mass, temperature, heat_capacity, valid, source_pos, mass_rate, source_vel,
                    source_temperature, source_specific_heat, source_valid, smoothing_length, dt, min_mass=0.,
                    box=None):
    """``sph_volume_sources``; with ``box = (box_size, periodic)`` source offsets take minimum images.

    Positions need not be wrapped into the box. A source reaches the nearest image of each particle,
    so with a radius below half the box on every periodic axis it spreads over both sides of a face.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    dtype = pos.dtype
    valid = np.asarray(valid, bool)
    vel, mass, temperature, heat_capacity = [np.asarray(field, dtype) for field in
                                            (vel, mass, temperature, heat_capacity)]
    if vel.shape != pos.shape or any(field.shape != pos.shape[:2] for field in
                                    (mass, temperature, heat_capacity, valid)):
        raise ValueError('particle fields must match pos')
    source_valid = np.asarray(source_valid, bool)
    source_pos, mass_rate, source_vel, source_temperature, source_specific_heat = [
        np.asarray(field, dtype) for field in
        (source_pos, mass_rate, source_vel, source_temperature, source_specific_heat)]
    if (mass_rate.ndim != 2 or len(mass_rate) != len(pos) or source_pos.shape != (*mass_rate.shape, 3)
            or source_vel.shape != source_pos.shape or any(field.shape != mass_rate.shape for field in
                                                          (source_valid, source_temperature, source_specific_heat))):
        raise ValueError('source fields must match mass_rate (env, source)')
    injecting = source_valid & (mass_rate > 0)
    if (not np.isfinite(mass_rate[source_valid]).all() or not np.isfinite(source_pos[source_valid]).all()
            or not np.isfinite(source_vel[injecting]).all() or not np.isfinite(source_temperature[injecting]).all()
            or not np.isfinite(source_specific_heat[injecting]).all() or np.any(source_specific_heat[injecting] <= 0)):
        raise ValueError('expected finite source data and positive injection specific heat')
    radius = np.broadcast_to(np.asarray(smoothing_length, dtype), mass_rate.shape)
    floor = np.broadcast_to(np.asarray(min_mass, dtype), mass.shape)
    step = np.broadcast_to(np.asarray(dt, dtype), (len(pos),))[:, None]
    if not np.all(np.isfinite(radius[source_valid]) & (radius[source_valid] > 0)):
        raise ValueError('expected positive finite smoothing_length')
    if not np.all(np.isfinite(step) & (step >= 0)) or not np.all(np.isfinite(floor) & (floor >= 0)):
        raise ValueError('expected nonnegative finite dt and min_mass')

    active = valid & np.isfinite(pos).all(-1) & np.isfinite(vel).all(-1) & np.isfinite(temperature)
    active &= np.isfinite(mass) & (mass > 0) & np.isfinite(heat_capacity) & (heat_capacity > 0)
    env, src, particle = np.nonzero(source_valid[:, :, None] & active[:, None, :])
    delta = pos[env, particle] - source_pos[env, src]
    if box is not None:
        length = np.asarray(box[0], dtype)
        periodic = np.asarray(box[1], bool)
        if not length.shape == periodic.shape == (3,) or not np.all(np.isfinite(length) & (length > 0)):
            raise ValueError('expected positive finite xyz box_size and xyz periodic flags')
        delta = delta - np.where(periodic, length * np.round(delta / length), 0).astype(dtype)
    distance_sq = np.sum(delta * delta, axis=-1)
    weight = np.zeros((*mass_rate.shape, mass.shape[1]), dtype)
    weight[env, src, particle] = np.maximum(1 - distance_sq / radius[env, src]**2, 0)**3
    total = weight.sum(axis=2, keepdims=True)
    np.divide(weight, total, out=weight, where=total > 0)

    requested = np.where(source_valid, mass_rate, 0) * step
    demand = weight * np.maximum(-requested, 0)[:, :, None]
    wanted = demand.sum(axis=1)
    available = np.maximum(np.where(active, mass, 0) - floor, 0)
    scale = np.divide(available, wanted, out=np.ones_like(mass), where=wanted > available)
    incoming = weight * np.maximum(requested, 0)[:, :, None]
    transfer = incoming - demand * scale[:, None, :]
    applied = transfer.sum(axis=2)

    env, src, particle = np.nonzero(transfer)
    amount = transfer[env, src, particle]
    inject = amount > 0
    velocity = np.where(inject[:, None], source_vel[env, src], vel[env, particle])
    thermal = np.where(inject, source_temperature[env, src], temperature[env, particle])
    specific = np.where(inject, source_specific_heat[env, src], heat_capacity[env, particle] / mass[env, particle])
    impulse = amount[:, None] * velocity
    capacity = amount * specific
    energy = capacity * thermal
    momentum = np.zeros_like(source_vel)
    heat = np.zeros_like(mass_rate)
    np.add.at(momentum, (env, src), impulse)
    np.add.at(heat, (env, src), energy)

    remaining = mass.copy()
    draining = wanted > 0
    remaining[draining] = np.maximum(mass[draining] - wanted[draining], np.minimum(floor, mass)[draining])
    new_mass = remaining.copy()
    new_capacity = heat_capacity.copy()
    new_capacity[draining] *= remaining[draining] / mass[draining]
    new_vel = vel.copy()
    new_temp = temperature.copy()
    mixed = incoming.sum(axis=1) > 0
    new_vel[mixed] *= remaining[mixed, None]
    new_temp[mixed] *= new_capacity[mixed]
    recipients = env[inject], particle[inject]
    np.add.at(new_mass, recipients, amount[inject])
    np.add.at(new_capacity, recipients, capacity[inject])
    np.add.at(new_vel, recipients, impulse[inject])
    np.add.at(new_temp, recipients, energy[inject])
    new_vel[mixed] /= new_mass[mixed, None]
    new_temp[mixed] /= new_capacity[mixed]
    return dict(weight=weight, transfer=transfer, requested_mass=requested, applied_mass=applied,
                unmet_mass=requested - applied, momentum=momentum, heat=heat, mass=new_mass,
                heat_capacity=new_capacity, vel=new_vel, temperature=new_temp)
