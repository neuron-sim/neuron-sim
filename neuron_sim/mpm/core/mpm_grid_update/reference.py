"""NumPy reference for the grid update alone, between particle transfers."""

import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import held


def mpm_grid_update(mass, momentum, force, gravity, dt, mass_floor=0.0):
    """Return node velocities (m/s) for independent environments.

    Mass (kg) has shape (nenv, nnode). Momentum (kg m/s) and net nodal
    force (N, excluding gravity) have shape (nenv, nnode, 3). The shared
    gravity vector (3,) is an acceleration (m/s²), applied once to velocity
    over the scalar step dt (s). Empty nodes ignore both momentum and force,
    velocity 0: no mass, or a mass at or below the smallest normal number of
    the dtype (``static.held``; a subnormal mass's reciprocal overflows on the
    device). A node whose mass is at most ``mass_floor`` (kg, at least 0;
    ``static.floor`` gives the floor of a step, ``static.mass_floor`` a model's)
    ignores the force: its velocity is ``momentum / mass + dt * gravity``.
    """
    active = held(mass)
    light = active & (mass <= np.asarray(mass_floor, dtype=mass.dtype))
    if light.any():
        force = np.where(light[..., None], force.dtype.type(0), force)
    velocity = np.zeros_like(momentum)
    velocity[active] = (momentum[active] + dt * force[active]) / mass[active, None] + dt * gravity
    return velocity
