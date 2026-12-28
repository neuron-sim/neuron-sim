"""Particle surface convection against a prescribed nodal flow field."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.mpm.thermal.mpm_phase_enthalpy.reference import _phase


class ConvectiveHeat(NamedTuple):
    sampled_temperature: np.ndarray
    sampled_convection: np.ndarray
    convection_heat: np.ndarray
    grid_capacity: np.ndarray
    grid_enthalpy: np.ndarray
    boundary_heat: np.ndarray
    external_heat: np.ndarray
    grid_enthalpy_new: np.ndarray
    slot_heat: np.ndarray
    particle_heat: np.ndarray
    particle_enthalpy: np.ndarray
    particle_temperature: np.ndarray
    liquid_fraction: np.ndarray


def run(mass, specific_heat, enthalpy, valid, node_index, weight, neighbor_valid, grid_shape, dt,
        *, area, ambient, convection, solidus=0, liquidus=0, latent_heat=0) -> ConvectiveHeat:
    """Advance total H=m(cT+Lf) by convection only. Feed particle_enthalpy into the next step.

    Area is effective exposed area per (env, particle); dt is scalar or per env.
    Ambient temperature and h broadcast to (env, node), z fastest. Positive valid
    slots are normalized per particle for both interpolation and scatter. Only
    exposed, supported particles sample the field; other samples are zero.

    Freeze the sampled bath and sensible capacity C=mc for one exponential
    relaxation step. convection_heat is the source before mixing, positive inward.
    All supported particles, even insulated ones, share the resulting nodal heat
    by slot capacity. Only this returned increment changes H. Phase recovery
    follows mpm_phase_enthalpy; latent heat is per mass. A supported particle
    whose enthalpy is not finite takes no part: it keeps its enthalpy, samples,
    scatters and receives nothing, and reports NaN T and f. A particle or node heat
    capacity at or below the smallest normal number of the dtype is none
    (``mpm_grid_update.static.held``: its reciprocal is inf on the device): such a
    particle relaxes at rate 0, such a node returns no heat.
    """
    dtype = mass.dtype
    if dtype not in (np.float32, np.float64) or any(
            field.dtype != dtype for field in (specific_heat, enthalpy, weight)):
        raise TypeError('expected common float32 or float64 precision')
    if mass.ndim != 2 or not mass.shape == specific_heat.shape == enthalpy.shape == valid.shape:
        raise ValueError('expected matching (env, particle) arrays')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not node_index.shape == weight.shape == neighbor_valid.shape):
        raise ValueError('expected matching (env, particle, slot) arrays')
    if node_index.dtype.kind not in 'iu' or valid.dtype != np.bool_ or neighbor_valid.dtype != np.bool_:
        raise TypeError('expected integer indices and boolean masks')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative node counts')
    grid = (len(mass), prod(map(int, shape)))
    dt = np.broadcast_to(np.asarray(dt, dtype), (len(mass),))[:, None]
    if not np.isfinite(dt).all() or np.any(dt < 0):
        raise ValueError('expected finite nonnegative dt')

    supported = valid & (mass > 0) & (specific_heat > 0)
    active = supported & np.isfinite(enthalpy)

    def field(value):
        result = np.where(active, np.broadcast_to(np.asarray(value, dtype), mass.shape), 0)
        if not np.isfinite(result).all():
            raise ValueError('nonfinite active particle field')
        return result

    area, solidus, liquidus, latent_heat = map(field, (area, solidus, liquidus, latent_heat))
    if np.any(area < 0) or np.any(latent_heat < 0) or np.any(solidus > liquidus):
        raise ValueError('expected nonnegative area and latent heat and ordered phase interval')
    active_mass = field(mass)
    capacity = active_mass * field(specific_heat)
    material = (capacity, solidus, liquidus, active_mass * latent_heat)
    initial, _ = _phase(field(enthalpy), *material)

    surviving = np.where(active[..., None] & neighbor_valid & (weight > 0), weight, 0)
    slots = np.nonzero(surviving)
    env, particle, _ = slots
    index = node_index[slots]
    if np.any(index < 0) or np.any(index >= grid[1]):
        raise IndexError('active slot outside grid')
    total = surviving.sum(axis=-1)
    if not np.isfinite(total).all():
        raise ValueError('nonfinite weight sum')
    share = surviving[slots] / total[env, particle]
    exposed = area[env, particle] > 0
    sources = (env[exposed], index[exposed])
    targets = (env[exposed], particle[exposed])

    def sample(value, nonnegative=False):
        values = np.broadcast_to(np.asarray(value, dtype), grid)[sources]
        if not np.isfinite(values).all() or (nonnegative and np.any(values < 0)):
            raise ValueError('expected finite flow field and nonnegative convection')
        result = np.zeros_like(mass)
        np.add.at(result, targets, share[exposed] * values)
        return result

    bath = sample(ambient)
    coefficient = sample(convection, nonnegative=True)
    rate = np.divide(dt * area * coefficient, capacity, out=np.zeros_like(mass), where=held(capacity))
    supplied = capacity * (bath - initial) * (-np.expm1(-rate))

    nodes = (env, index)
    amount = share * capacity[env, particle]
    grid_capacity = np.zeros(grid, dtype)
    energy = np.zeros_like(grid_capacity)
    boundary = np.zeros_like(grid_capacity)
    np.add.at(grid_capacity, nodes, amount)
    np.add.at(energy, nodes, share * enthalpy[env, particle])
    np.add.at(boundary, nodes, share * supplied[env, particle])
    slot_heat = np.zeros_like(weight)
    # a node capacity at or below the smallest normal number is empty (held): it returns no heat to its particles
    occupied = held(grid_capacity[nodes])
    slot_heat[slots] = np.divide(amount, grid_capacity[nodes], out=np.zeros_like(amount), where=occupied) * boundary[nodes]
    received = slot_heat.sum(axis=-1)
    updated = enthalpy.copy()
    np.add(updated, received, out=updated, where=received != 0)
    final, fraction = _phase(np.where(active, updated, 0), *material)
    left_out = supported & ~active
    final[left_out] = fraction[left_out] = np.nan
    return ConvectiveHeat(bath, coefficient, supplied, grid_capacity, energy, boundary, boundary.sum(axis=1),
                          energy + boundary, slot_heat, received, updated, final, fraction)
