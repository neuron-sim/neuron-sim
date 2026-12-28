"""Trilinear affine MPM transfer using flat exchange arrays.

Position and velocity are (env, particle, 3), mass and valid (env, particle).
Grid nodes are C-ordered (x * ny + y) * nz + z. All fields except boolean
valid share float32 or float64. Origin and scalar or per-axis spacing are
shared. Invalid particles and points outside the closed grid are inactive.
"""

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held


def _stencil(position, valid, origin, spacing, grid_shape):
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or valid.dtype != np.bool_:
        raise TypeError('expected float32 or float64 positions and boolean validity')
    if valid.ndim != 2 or position.shape != (*valid.shape, 3):
        raise ValueError('inconsistent particle shapes')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 2):
        raise ValueError('expected at least two nodes per axis')
    origin = np.asarray(origin, dtype=dtype)
    spacing = np.asarray(spacing, dtype=dtype)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('expected a finite origin vector')
    if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('expected positive finite spacing')

    last = shape.astype(np.intp) - 1
    upper = origin + last.astype(dtype) * spacing
    active = valid & ((position >= origin) & (position <= upper)).all(axis=-1)
    point = np.where(active[..., None], position, origin)
    coord = np.where(point == upper, last.astype(dtype), (point - origin) / spacing)
    base = np.minimum(np.floor(coord).astype(np.intp), last - 1)
    fraction = np.minimum(coord - base.astype(dtype), 1)[..., None, :]
    corners = np.indices((2, 2, 2)).reshape(3, 8).T
    node = np.ravel_multi_index(np.moveaxis(base[..., None, :] + corners, -1, 0), shape)
    weight = np.where(corners, fraction, 1 - fraction).prod(axis=-1)
    offset = corners.astype(dtype) - fraction
    return node, weight * active[..., None], offset, spacing


def particle_to_grid(position, mass, velocity, affine, valid, origin, spacing, grid_shape):
    """Accumulate positive masses and momenta into fresh (env, node[, 3]) arrays.

    affine[..., i, j] = d velocity_i / d x_j (1/s). A node receives
    w*m*(velocity + affine @ (x_node - position)), with distances in metres.
    """
    node, weight, offset, scale = _stencil(position, valid, origin, spacing, grid_shape)
    if mass.shape != valid.shape or velocity.shape != position.shape or affine.shape != (*position.shape, 3):
        raise ValueError('inconsistent particle fields')
    if any(field.dtype != position.dtype for field in (mass, velocity, affine)):
        raise TypeError('particle precision mismatch')
    grid_mass = np.zeros((len(position), np.prod(grid_shape)), dtype=position.dtype)
    momentum = np.zeros((*grid_mass.shape, 3), dtype=position.dtype)
    env, particle, slot = np.nonzero((weight > 0) & (mass[..., None] > 0))
    index = env, node[env, particle, slot]
    contribution = mass[env, particle] * weight[env, particle, slot]
    delta = offset[env, particle, slot] * scale
    local = velocity[env, particle] + np.einsum('nij,nj->ni', affine[env, particle], delta)
    np.add.at(grid_mass, index, contribution)
    np.add.at(momentum, index, contribution[:, None] * local)
    return grid_mass, momentum


def grid_to_particle(position, grid_mass, grid_velocity, valid, origin, spacing, grid_shape):
    """Fit translation and affine (env, particle, 3, 3) to positive-mass nodes.

    A node of mass at or below the smallest normal number of the dtype is
    empty (``mpm_grid_update.static.held``) and takes no part in the fit.

    Center the trilinear weighted least-squares fit on the surviving nodes,
    then evaluate at the particle. On full support this is APIC interpolation.
    The pseudoinverse chooses minimum-norm slopes in cell coordinates (zero
    in unobserved directions), then converts columns to physical derivatives.
    One node gives translation only; no support gives two zero outputs.
    """
    node, weight, offset, scale = _stencil(position, valid, origin, spacing, grid_shape)
    if grid_mass.shape != (len(position), np.prod(grid_shape)) or grid_velocity.shape != (*grid_mass.shape, 3):
        raise ValueError('inconsistent grid fields')
    if grid_mass.dtype != position.dtype or grid_velocity.dtype != position.dtype:
        raise TypeError('grid precision mismatch')
    env = np.arange(len(position))[:, None, None]
    weight *= held(grid_mass[env, node])
    total = weight.sum(axis=-1, keepdims=True)
    np.divide(weight, total, out=weight, where=total > 0)
    samples = np.where(weight[..., None] > 0, grid_velocity[env, node], 0)
    center = weight[..., None, :] @ offset
    mean = weight[..., None, :] @ samples
    centered = offset - center
    weighted = weight[..., None] * centered
    moment = centered.swapaxes(-1, -2) @ weighted
    cross = (samples - mean).swapaxes(-1, -2) @ weighted
    slope = cross @ np.linalg.pinv(moment, rtol=None)
    velocity = mean - center @ slope.swapaxes(-1, -2)
    return velocity[..., 0, :], slope / scale
