"""Sequential moving-plane contact on an MPM grid."""

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held


def mpm_grid_boundary(position, mass, momentum, point, normal, wall_velocity, distance, friction, enabled):
    """Return momentum, velocity, node impulse and summed reaction per plane.

    Mass is (env, node); position, momentum and the first three outputs are
    (env, node, 3). Empty nodes retain momentum but have zero velocity and
    impulse: no mass, or a mass at or below the smallest normal number of the
    dtype (``mpm_grid_update.static.held``). Reaction is (env, plane, 3), in the same impulse units as momentum.

    Point, nonzero outward normal and wall_velocity are (plane, 3); contact
    distance, Coulomb friction (both nonnegative) and boolean enabled are
    (plane,). Each may also have a leading environment axis. All reals use
    the grid precision. In plane order, block incoming relative motion at
    signed distance <= distance, including nodes behind the plane.
    """
    shape = (mass.shape[0], normal.shape[-2])
    point, normal, wall_velocity = (np.broadcast_to(field, (*shape, 3)) for field in (point, normal, wall_velocity))
    distance, friction, enabled = (np.broadcast_to(field, shape) for field in (distance, friction, enabled))
    occupied = held(mass)
    updated = momentum.copy()
    velocity = np.zeros_like(momentum)
    velocity[occupied] = momentum[occupied] / mass[occupied, None]
    reaction = np.zeros((*shape, 3), dtype=momentum.dtype)

    for plane in range(shape[1]):
        rows = np.flatnonzero(enabled[:, plane])
        axis = normal[rows, plane]
        length = np.linalg.norm(axis, axis=-1, keepdims=True)
        if np.any(length == 0):
            raise ValueError('enabled plane needs a nonzero normal')
        local, node = np.nonzero(occupied[rows])
        env = rows[local]
        axis = (axis / length)[local]
        wall = wall_velocity[env, plane]
        gap = np.sum((position[env, node] - point[env, plane]) * axis, axis=-1)
        relative = velocity[env, node] - wall
        inward = -np.sum(relative * axis, axis=-1)
        hit = (gap <= distance[env, plane]) & (inward > 0)
        env, node = env[hit], node[hit]
        tangent = relative[hit] + inward[hit, None] * axis[hit]
        speed = np.linalg.norm(tangent, axis=-1)
        remaining = np.maximum(speed - friction[env, plane] * inward[hit], 0)
        scale = np.divide(remaining, speed, out=np.zeros_like(speed), where=speed > 0)
        velocity[env, node] = wall[hit] + scale[:, None] * tangent
        new = mass[env, node, None] * velocity[env, node]
        np.add.at(reaction[:, plane], env, updated[env, node] - new)
        updated[env, node] = new

    return updated, velocity, updated - momentum, reaction
