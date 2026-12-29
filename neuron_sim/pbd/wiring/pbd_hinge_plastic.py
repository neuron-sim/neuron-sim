"""Plastic hinge bending, projected as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, active, angle,
          plastic_rest_angle, device, *, hinges, hinge_id, **constants):
    """Run pbd_hinge_plastic from the carried hinge history; returns position, velocity and the new history.

    ``active``, ``angle`` and ``plastic_rest_angle`` are the history fields of the previous call; the
    constant ``rest_angle`` is the rest angle a hinge starts from when it has no history.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity, 'active': active, 'angle': angle,
                'plastic_rest_angle': plastic_rest_angle}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    history = ops.locate('pbd_hinge_plastic', 'static').HingeHistory(
        np.broadcast_to(hinge_id, active.shape).copy(), hinges, active, angle, plastic_rest_angle)
    result = ops.run('pbd_hinge_plastic', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=inv_mass, valid=valid, hinges=hinges, hinge_id=hinge_id, history=history,
                     device=device, **constants)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity),
            'active': merge(enabled, active, result.history.active),
            'angle': merge(enabled, angle, result.history.angle),
            'plastic_rest_angle': merge(enabled, plastic_rest_angle, result.history.rest_angle)}
