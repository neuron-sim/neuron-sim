"""Stress-driven creep of edge rest lengths, projected as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, rest_length,
          accumulated_creep, stress, device, *, material_id, endpoints, original_length, **constants):
    """Run pbd_axial_creep from the carried creep history; returns position, velocity and the new history."""
    if not enabled.any():
        return {'position': position, 'velocity': velocity, 'rest_length': rest_length,
                'accumulated_creep': accumulated_creep}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    history = ops.locate('pbd_axial_creep', 'static').AxialCreepHistory(
        material_id, np.sort(endpoints, axis=1), original_length, rest_length, accumulated_creep)
    result = ops.run('pbd_axial_creep', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=inv_mass, valid=valid, material_id=material_id, endpoints=endpoints,
                     original_length=original_length, stress=stress, history=history, device=device, **constants)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity),
            'rest_length': merge(enabled, rest_length, result.history.rest_length),
            'accumulated_creep': merge(enabled, accumulated_creep, result.history.accumulated_creep)}
