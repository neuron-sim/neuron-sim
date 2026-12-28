"""Enthalpy-driven solid and liquid Cauchy stresses on one spatial grid."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held
from neuron_sim.mpm.thermal.mpm_phase_enthalpy.reference import _phase
from neuron_sim.mpm.thermal.mpm_thermoelastic.reference import _det


class PhaseStress(NamedTuple):
    particle_temperature: np.ndarray
    liquid_fraction: np.ndarray
    reference_gradient: np.ndarray
    has_reference: np.ndarray
    volume: np.ndarray
    deviatoric_stress: np.ndarray
    pressure: np.ndarray
    stress: np.ndarray
    slot_force: np.ndarray
    grid_force: np.ndarray
    valid: np.ndarray


def run(mass, specific_heat, solidus, liquidus, latent_heat, enthalpy, deformation_gradient,
        velocity_gradient, reference_gradient, has_reference, reference_volume, solid_bulk,
        shear_modulus, liquid_bulk, viscosity, node_index, weight_gradient, particle_valid,
        neighbor_valid, nnode) -> PhaseStress:
    """Consume post-transfer total H and current F, L, without advancing them.

    Recover T and liquid fraction f first. While any solid survives, keep its first
    solidification F_ref (start with I and has_reference=True for a prestrained solid).
    At f=1 erase F_ref; on first cooling below 1 set F_ref=F before evaluating stress.
    Feed both returned history fields to the next call. No heat is generated here.

    For A = F inv(F_ref), the solid contributes G dev(A A.T)/det(A), K_s(1-det(A));
    the liquid contributes eta dev(L+L.T), K_l(1-det(F)). Mix each pair by (1-f, f),
    then scatter -V0 det(F) (dev - p I) grad_x N. Positive pressure is compressive.

    Particle axes are (env, particle); scalar materials broadcast over them. Tensors
    append (3,3), node IDs and masks append a slot axis, spatial gradients append xyz
    after slots. Grid forces are (env, nnode, 3). F sets real precision. Invalid
    particles preserve history and emit zeros; missing neighbors only suppress force.
    A heat capacity m c at or below the smallest normal number of the dtype makes the
    particle invalid, as a capacity of 0 (``mpm_grid_update.static.held``: its
    reciprocal is inf on the device); the phase span follows mpm_phase_enthalpy.
    """
    dtype = deformation_gradient.dtype
    identity = np.eye(3, dtype=dtype)

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), particle_valid.shape)

    mass, heat, lower, upper, latent, energy = map(field, (mass, specific_heat, solidus, liquidus,
                                                           latent_heat, enthalpy))
    initial, solid, shear, liquid, dynamic = map(field, (reference_volume, solid_bulk, shear_modulus,
                                                        liquid_bulk, viscosity))
    old = np.asarray(reference_gradient, dtype=dtype)
    flow = np.asarray(velocity_gradient, dtype=dtype)
    valid = particle_valid.copy()
    for value in (mass, heat, lower, upper, latent, energy, initial, solid, shear, liquid, dynamic):
        valid &= np.isfinite(value)
    with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
        ratio = _det(deformation_gradient)
        volume = initial * ratio
        capacity = mass * heat
        fusion = mass * latent
        valid &= ((mass > 0) & (heat > 0) & (lower <= upper) & (latent >= 0)
                  & np.isfinite(capacity) & held(capacity) & np.isfinite(fusion)
                  & (solid >= 0) & (shear >= 0) & (liquid >= 0) & (dynamic >= 0)
                  & (ratio > 0) & (volume > 0) & np.isfinite(volume))
        temperature = np.zeros_like(mass)
        fraction = np.zeros_like(mass)
        temperature[valid], fraction[valid] = _phase(energy[valid], capacity[valid], lower[valid],
                                                     upper[valid], fusion[valid])
        retained = valid & (fraction < 1) & has_reference
        determinant = _det(old)
        valid &= ~retained | (np.isfinite(determinant) & (determinant > 0))
        retained &= valid
        elastic = np.broadcast_to(identity, deformation_gradient.shape).copy()
        first, second, third = np.moveaxis(old[retained], -2, 0)
        adjugate = np.stack((np.cross(second, third), np.cross(third, first), np.cross(first, second)), axis=-1)
        elastic[retained] = (deformation_gradient[retained] @ adjugate) / determinant[retained, None, None]
        stretch = _det(elastic)
        flow = np.where((fraction > 0)[..., None, None], flow, 0)
        distortion = elastic @ elastic.swapaxes(-1, -2) - identity
        mixed = (((1 - fraction) * shear / stretch)[..., None, None] * distortion
                 + (fraction * dynamic)[..., None, None] * (flow + flow.swapaxes(-1, -2)))
        deviator = mixed - (mixed.trace(axis1=-2, axis2=-1) / 3)[..., None, None] * identity
        pressure = (1 - fraction) * solid * (1 - stretch) + fraction * liquid * (1 - ratio)
        stress = deviator - pressure[..., None, None] * identity
        valid &= (np.isfinite(temperature) & (stretch > 0) & np.isfinite(stress).all(axis=(-2, -1)))

    history = old.copy()
    frozen = valid & (fraction < 1) & ~has_reference
    history[frozen] = deformation_gradient[frozen]
    history[valid & (fraction == 1)] = 0
    present = np.where(valid, fraction < 1, has_reference)
    for output in (temperature, fraction, volume, deviator, pressure, stress):
        output[~valid] = 0

    active = valid[..., None] & neighbor_valid & np.any(weight_gradient != 0, axis=-1)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= nnode):
        raise IndexError('active node index outside grid')
    direction = np.asarray(weight_gradient[active], dtype=dtype)
    slots = np.zeros(weight_gradient.shape, dtype=dtype)
    slots[active] = -volume[env, particle, None] * (stress[env, particle] @ direction[..., None])[..., 0]
    grid = np.zeros((len(valid), nnode, 3), dtype=dtype)
    np.add.at(grid, (env, node), slots[active])
    return PhaseStress(temperature, fraction, history, present, volume, deviator, pressure, stress, slots, grid, valid)
