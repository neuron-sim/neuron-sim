"""Explicit anisotropic MPM conduction on a supplied nodal temperature field."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held


class DirectionalHeat(NamedTuple):
    current_axes: np.ndarray
    conductivity_tensor: np.ndarray
    temperature_gradient: np.ndarray
    heat_flux: np.ndarray
    grid_capacity: np.ndarray
    slot_conduction: np.ndarray
    conduction_heat: np.ndarray
    boundary_heat: np.ndarray
    grid_temperature_new: np.ndarray
    slot_heat: np.ndarray
    particle_heat: np.ndarray
    particle_temperature: np.ndarray


def _material(deformation, axes, conductivity, active):
    dtype = deformation.dtype
    reference = np.broadcast_to(np.asarray(axes, dtype=dtype), deformation.shape)[active]
    principal = np.broadcast_to(np.asarray(conductivity, dtype=dtype), (*active.shape, 3))[active]
    if not np.all(np.isfinite(principal) & (principal >= 0)):
        raise ValueError('expected finite nonnegative principal conductivities')
    metric = reference @ reference.swapaxes(-1, -2)
    if not np.all(np.abs(metric - np.eye(3, dtype=dtype)) <= 16 * np.finfo(dtype).eps):
        raise ValueError('expected orthonormal reference axes')
    left, _, right = np.linalg.svd(deformation[active])
    current = np.zeros_like(deformation)
    current[active] = reference @ (left @ right).swapaxes(-1, -2)
    tensor = np.zeros_like(deformation)
    tensor[active] = current[active].swapaxes(-1, -2) @ (principal[..., None] * current[active])
    return current, tensor


def run(grid_temperature, mass, specific_heat, temperature, valid, node_index, weight,
        weight_gradient, neighbor_valid, deformation_gradient, reference_volume,
        reference_axes, conductivity, dt, *, fixed=None, fixed_temperature=None) -> DirectionalHeat:
    """Advance particle temperatures by increments, not by remapping their histories.

    Grid arrays are (env, node), particle fields (env, particle), slots append
    a neighbor dimension, spatial gradients append xyz. F and reference axes
    append (3, 3); axis rows rotate with the polar rotation of F. Reference
    volume, axes and principal conductivities (..., 3) broadcast over particles.
    Positive surviving weights and their gradients use partition normalization.
    Slot conduction is dt V0 det(F) grad(N) dot flux, positive into the node.
    Fixed occupied nodes use their prescribed (default: input) temperature
    throughout. Boundary heat includes any initial reset and thermostat work.
    A node whose capacity is at or below the smallest normal number of the dtype
    is empty (``mpm_grid_update.static.held``: its reciprocal is inf on the
    device): it keeps its temperature and returns no heat to its particles, and
    it is left out of the conduction stencil, whose weights and gradients are
    renormalised over the slots of occupied nodes (the slot conduction of a
    particle then still sums to zero, so conduction conserves energy). A
    particle whose weight total (of all its slots, or of those conduction
    slots) is at or below that number has no support (of either kind).
    The caller supplies a stable scalar or per-environment explicit step.
    A particle whose temperature, mass or specific heat is not finite takes no
    part, as in mpm_heat_transfer: it adds no capacity or conduction, gets no
    increment and keeps its own temperature.
    """
    dtype = mass.dtype
    fields = (grid_temperature, specific_heat, temperature, weight, weight_gradient, deformation_gradient)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise TypeError('expected common float32 or float64 precision')
    if mass.ndim != 2 or not mass.shape == specific_heat.shape == temperature.shape == valid.shape:
        raise ValueError('expected particle fields on (env, particle)')
    if grid_temperature.ndim != 2 or len(grid_temperature) != len(mass):
        raise ValueError('expected grid temperature on (env, node)')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape or weight_gradient.shape != (*weight.shape, 3)
            or not weight.shape == node_index.shape == neighbor_valid.shape
            or deformation_gradient.shape != (*mass.shape, 3, 3)):
        raise ValueError('incompatible slots, spatial gradients or deformation')
    if node_index.dtype.kind not in 'iu' or valid.dtype != bool or neighbor_valid.dtype != bool:
        raise TypeError('expected integer indices and boolean masks')
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(mass),))
    if not np.all(np.isfinite(step) & (step >= 0)):
        raise ValueError('expected finite nonnegative dt')
    active = (valid & (mass > 0) & (specific_heat > 0) & np.isfinite(deformation_gradient).all(axis=(-2, -1))
              & np.isfinite(temperature) & np.isfinite(mass) & np.isfinite(specific_heat))
    ratio = np.zeros_like(mass)
    ratio[active] = np.linalg.det(deformation_gradient[active])
    active &= (ratio > 0) & np.isfinite(ratio)
    volume = np.broadcast_to(np.asarray(reference_volume, dtype=dtype), mass.shape)
    if not np.all(np.isfinite(volume[active]) & (volume[active] > 0)):
        raise ValueError('expected finite positive reference volume')
    axes, tensor = _material(deformation_gradient, reference_axes, conductivity, active)

    support = active[..., None] & neighbor_valid & (weight > 0)
    support &= held(np.where(support, weight, 0).sum(axis=-1))[..., None]
    env, particle, _ = np.nonzero(support)
    node = node_index[support]
    if np.any(node < 0) or np.any(node >= grid_temperature.shape[1]):
        raise IndexError('active slot outside grid')
    total = np.where(support, weight, 0).sum(axis=-1)[env, particle]
    fraction = weight[support] / total
    share = fraction * (mass[env, particle] * specific_heat[env, particle])
    capacity = np.zeros_like(grid_temperature)
    np.add.at(capacity, (env, node), share)
    if fixed is None:
        if fixed_temperature is not None:
            raise ValueError('prescribed temperature requires a fixed mask')
        fixed = np.zeros_like(capacity, dtype=bool)
    if fixed.shape != capacity.shape or fixed.dtype != bool:
        raise ValueError('expected boolean fixed mask on (env, node)')
    occupied = held(capacity)
    fixed = fixed & occupied
    target = grid_temperature if fixed_temperature is None else np.asarray(fixed_temperature, dtype=dtype)
    source = np.where(fixed, target, grid_temperature)

    # the conduction stencil: the slots of occupied nodes, renormalised
    conduct = np.zeros_like(support)
    conduct[support] = occupied[env, node]
    conduct &= held(np.where(conduct, weight, 0).sum(axis=-1))[..., None]
    joined = conduct[support]
    near = np.where(conduct, weight, 0).sum(axis=-1)[env, particle]
    near_fraction = np.divide(weight[support], near, out=np.zeros_like(near), where=joined)
    grad_sum = np.where(conduct[..., None], weight_gradient, 0).sum(axis=-2)
    gradient = np.zeros_like(weight_gradient[support])
    gradient[joined] = ((weight_gradient[support] - near_fraction[:, None] * grad_sum[env, particle])[joined]
                        / near[joined, None])

    grad_temp = np.zeros((*mass.shape, 3), dtype=dtype)
    baseline = np.zeros_like(mass)
    ce, cp, cn = env[joined], particle[joined], node[joined]
    first = np.ones(ce.shape, dtype=bool)
    first[1:] = (ce[1:] != ce[:-1]) | (cp[1:] != cp[:-1])
    baseline[ce[first], cp[first]] = source[ce[first], cn[first]]
    difference = source[ce, cn] - baseline[ce, cp]
    np.add.at(grad_temp, (ce, cp), difference[:, None] * gradient[joined])
    flux = -(tensor @ grad_temp[..., None])[..., 0]
    scale = step[env] * volume[env, particle] * ratio[env, particle]
    local = np.zeros_like(weight)
    local[support] = scale * (gradient * flux[env, particle]).sum(axis=-1)
    internal = np.zeros_like(capacity)
    np.add.at(internal, (env, node), local[support])
    change = internal.copy()
    change[fixed] = capacity[fixed] * (source[fixed] - grid_temperature[fixed])
    updated = source.copy()
    moving = occupied & ~fixed & (change != 0)
    updated[moving] += change[moving] / capacity[moving]
    slot_heat = np.zeros_like(weight)
    portion = np.divide(share, capacity[env, node], out=np.zeros_like(share), where=occupied[env, node])
    slot_heat[support] = portion * change[env, node]
    particle_heat = slot_heat.sum(axis=-1)
    new_temperature = temperature.copy()
    moving = particle_heat != 0
    new_temperature[moving] += particle_heat[moving] / (mass[moving] * specific_heat[moving])
    return DirectionalHeat(axes, tensor, grad_temp, flux, capacity, local, internal, change - internal,
                           updated, slot_heat, particle_heat, new_temperature)
