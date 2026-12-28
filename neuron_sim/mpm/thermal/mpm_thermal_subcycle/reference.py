"""Fixed thermal substeps over a frozen mechanical MPM stencil."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.mpm.thermal.mpm_heat_transfer.reference import _conduct
from neuron_sim.mpm.thermal.mpm_phase_enthalpy.reference import _phase
from neuron_sim.mpm.thermal.mpm_thermal_boundary.reference import _faces


class ThermalSteps(NamedTuple):
    frame_heat: np.ndarray
    power_heat: np.ndarray
    grid_temperature: np.ndarray
    conduction_heat: np.ndarray
    flux_heat: np.ndarray
    convection_heat: np.ndarray
    fixed_heat: np.ndarray
    boundary_heat: np.ndarray
    particle_enthalpy: np.ndarray
    particle_temperature: np.ndarray
    liquid_fraction: np.ndarray


class ThermalSubcycle(NamedTuple):
    steps: ThermalSteps
    frame_heat: np.ndarray
    power_heat: np.ndarray
    boundary_heat: np.ndarray
    enthalpy_change: np.ndarray
    particle_enthalpy: np.ndarray
    particle_temperature: np.ndarray
    liquid_fraction: np.ndarray
    history: np.ndarray


def _target_enthalpy(target, state, capacity, lower, upper, latent):
    width = upper - lower
    liquid = (target > lower).astype(state.dtype)
    np.divide(target - lower, width, out=liquid, where=width > 0)
    desired = capacity * target + latent * np.clip(liquid, 0, 1)
    plateau = (width == 0) & (target == lower)
    minimum = capacity * lower
    return np.where(plateau, np.clip(state, minimum, minimum + latent), desired)


def run(mass, specific_heat, solidus, liquidus, latent_heat, enthalpy, valid, node_index,
        weight, neighbor_valid, grid_shape, conductance, substep_dt, *, frame_heat=0, power=0,
        enabled=True, area=1, flux=0, convection=0, ambient=0, fixed=False, fixed_temperature=None,
        history=None) -> ThermalSubcycle:
    """Advance one frame without mutating inputs. Times are (round,) or (env, round).

    Particle sources broadcast to (env, particle): distribute frame_heat (J) by
    duration and integrate power (W) before each scatter, even without support.
    Face inputs follow mpm_thermal_boundary. Fixed slots exchange the enthalpy
    needed to reach the target, retaining phase fraction on an isothermal plateau.
    Other slots share net heat by sensible capacity. Grid temperatures are those
    used for conduction. Steps insert the round axis after env; heat totals and
    enthalpy_change are per env. Carry particle_enthalpy and optional cumulative
    particle heat history (J) to the next frame, not the consumed sources.
    A supported particle whose enthalpy is not finite takes no part: it keeps
    its enthalpy and history, takes no source or boundary heat, and reports NaN
    temperature and liquid fraction at the end of the frame. A node capacity at or
    below the smallest normal number of the dtype is empty
    (``mpm_grid_update.static.held``: its reciprocal is inf on the device): it is
    not occupied and returns no heat; the phase follows mpm_phase_enthalpy.
    """
    dtype = mass.dtype
    fields = (specific_heat, solidus, liquidus, latent_heat, enthalpy)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in (*fields, weight)):
        raise TypeError('expected common float32 or float64 precision')
    if mass.ndim != 2 or any(field.shape != mass.shape for field in (*fields, valid)):
        raise ValueError('expected (env, particle) fields')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not weight.shape == node_index.shape == neighbor_valid.shape):
        raise ValueError('expected matching particle slots')
    if valid.dtype != np.bool_ or neighbor_valid.dtype != np.bool_ or node_index.dtype.kind not in 'iu':
        raise TypeError('expected boolean masks and integer indices')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative grid sizes')
    shape = tuple(map(int, shape))
    conductance = np.broadcast_to(np.asarray(conductance, dtype), (3,))
    times = np.asarray(substep_dt, dtype)
    if times.ndim not in (1, 2) or not times.shape[-1]:
        raise ValueError('expected a nonempty substep schedule')
    times = np.broadcast_to(times, (len(mass), times.shape[-1]))
    duration = times.sum(axis=1, keepdims=True)
    if (np.any(times < 0) or np.any(duration <= 0) or not np.isfinite(duration).all()
            or np.any(conductance < 0) or not np.isfinite(conductance).all()):
        raise ValueError('expected nonnegative durations and conductance, positive finite frame time')
    if history is None:
        history = np.zeros_like(mass)
    if history.shape != mass.shape or history.dtype != dtype:
        raise ValueError('expected matching particle history')

    supported = valid & (mass > 0) & (specific_heat > 0)
    active = supported & np.isfinite(enthalpy)

    def field(value):
        data = np.where(active, np.broadcast_to(np.asarray(value, dtype), mass.shape), 0)
        if not np.isfinite(data).all():
            raise ValueError('nonfinite active particle data')
        return data

    active_mass = field(mass)
    capacity = active_mass * field(specific_heat)
    lower, upper, latent = field(solidus), field(liquidus), field(latent_heat)
    if np.any(lower > upper) or np.any(latent < 0):
        raise ValueError('invalid phase interval or latent heat')
    latent = active_mass * latent
    initial, energy, rate = field(enthalpy), field(frame_heat), field(power)
    state = initial.copy()
    surviving = np.where(active[..., None] & neighbor_valid & (weight > 0), weight, 0)
    slots = np.nonzero(surviving)
    particles = slots[:2]
    nodes = (slots[0], node_index[slots])
    if np.any(nodes[1] < 0) or np.any(nodes[1] >= prod(shape)):
        raise IndexError('active slot outside grid')
    norm = surviving.sum(axis=-1)
    if not np.isfinite(norm).all():
        raise ValueError('nonfinite slot weight sum')
    share = surviving[slots] / norm[particles]
    amount = share * capacity[particles]
    grid_capacity = np.zeros((len(mass), prod(shape)), dtype)
    np.add.at(grid_capacity, nodes, amount)
    # a node capacity at or below the smallest normal number is empty (held): it returns no heat
    occupied = held(grid_capacity)
    ratio = np.divide(amount, grid_capacity[nodes], out=np.zeros_like(amount), where=occupied[nodes])
    records = []
    for interval in times.T:
        dt = interval[:, None]
        portion = energy * (dt / duration)
        supplied = rate * dt
        injection = portion + supplied
        np.add(state, injection, out=state, where=injection != 0)
        temperature, _ = _phase(state, capacity, lower, upper, latent)
        grid = np.zeros_like(grid_capacity)
        np.add.at(grid, nodes, amount * temperature[particles])
        np.divide(grid, grid_capacity, out=grid, where=occupied)
        pinned, source, imposed, convected = _faces(
            shape, occupied, grid, dt, enabled, area, flux, convection, ambient, fixed, fixed_temperature)
        internal = _conduct(source, occupied, shape, conductance, dt)
        exchange = imposed + convected
        received = ratio * (internal + exchange)[nodes]
        clamp = pinned[nodes]
        if clamp.any():
            selected = tuple(index[clamp] for index in particles)
            target = source[nodes][clamp]
            desired = _target_enthalpy(target, state[selected], capacity[selected], lower[selected],
                                       upper[selected], latent[selected])
            received[clamp] = share[clamp] * (desired - state[selected])
            required = np.zeros_like(grid)
            np.add.at(required, (nodes[0][clamp], nodes[1][clamp]), received[clamp])
            exchange[pinned] = (required - internal)[pinned]
        reaction = np.where(pinned, exchange - imposed - convected, 0)
        delta = np.zeros_like(state)
        np.add.at(delta, particles, received)
        np.add(state, delta, out=state, where=delta != 0)
        temperature, fraction = _phase(state, capacity, lower, upper, latent)
        records.append(ThermalSteps(portion, supplied, source, internal, imposed, convected, reaction, exchange,
                                    np.where(active, state, enthalpy), temperature, fraction))

    left_out = supported & ~active
    if left_out.any():
        temperature, fraction = temperature.copy(), fraction.copy()
        temperature[left_out] = fraction[left_out] = np.nan
    steps = ThermalSteps(*(np.stack(values, axis=1) for values in zip(*records, strict=True)))
    change = state - initial
    committed = history.copy()
    np.add(history, change, out=committed, where=change != 0)
    totals = (values.sum(axis=(1, 2)) for values in (steps.frame_heat, steps.power_heat, steps.boundary_heat))
    return ThermalSubcycle(steps, *totals, change.sum(axis=1), records[-1].particle_enthalpy,
                           temperature, fraction, committed)
