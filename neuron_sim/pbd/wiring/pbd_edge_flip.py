"""Oriented edge flips of a runtime triangle table, as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge, on_device


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, triangles, requests,
          history_id, history_endpoints, history_multiplier, device, *, material, compliance, face_valid):
    """Run pbd_edge_flip on the PBD nodes; returns position, velocity, triangles and the surface edge history.

    ``triangles`` (nenv, F, 3) index the PBD nodes and change with each accepted flip; ``requests``
    (nenv, R, 2) are the node pairs to flip, cleared by the step. The edge history (nenv, 3F) starts
    with ids -1. An environment without an accepted flip keeps the step it took; its history is
    the operator's.
    """
    current = {'position': position, 'velocity': velocity, 'triangles': triangles, 'requests': requests,
               'history_id': history_id, 'history_endpoints': history_endpoints,
               'history_multiplier': history_multiplier}
    if not enabled.any():
        return current
    step, start, carry, acceleration = continued(timestep, position, original_position)

    def dev(value):
        value = np.asarray(value)
        return on_device(device, value.astype(start.dtype) if value.dtype.kind == 'f' else value)

    previous = ops.locate('pbd_dynamic_topology', 'static').EdgeHistory(history_id, history_endpoints,
                                                                    dev(history_multiplier))
    result = ops.run('pbd_edge_flip', timestep=dev(step)[()], position=dev(start), velocity=dev(carry),
                     acceleration=dev(acceleration), inv_mass=dev(inv_mass), material=dev(material),
                     compliance=dev(compliance)[()], triangles=triangles, requests=requests, valid=valid,
                     face_valid=face_valid, previous=previous, device=device)
    flipped = enabled & np.asarray(result.accepted, bool).any(axis=1)
    history = result.step.history
    return {'position': merge(flipped, position, result.step.position),
            'velocity': merge(flipped, velocity, result.step.velocity),
            'triangles': merge(enabled, triangles, result.triangles),
            'requests': merge(enabled, requests, np.full_like(requests, -1)),
            'history_id': merge(enabled, history_id, history.edge_id),
            'history_endpoints': merge(enabled, history_endpoints, history.endpoints),
            'history_multiplier': merge(enabled, history_multiplier, history.multiplier)}
