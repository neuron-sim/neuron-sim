"""A zipper front closing stitches between two curves, as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, front, history_endpoints,
          history_weights, history_closure, history_multiplier, device, *, reverse, **constants):
    """Run pbd_zip_front from the carried stitch history; returns position, velocity and the new history.

    The carried arrays are the operator's ``ZipHistory`` fields; zeros mean no history.
    """
    carried = {'history_endpoints': history_endpoints, 'history_weights': history_weights,
               'history_closure': history_closure, 'history_multiplier': history_multiplier}
    if not enabled.any():
        return {'position': position, 'velocity': velocity, **carried}
    reverse = bool(reverse)
    step, start, carry, acceleration = continued(timestep, position, original_position)
    previous = ops.locate('pbd_zip_front', 'static').ZipHistory(
        reverse, history_endpoints.astype(np.int64), history_weights, history_closure, history_multiplier)
    result = ops.run('pbd_zip_front', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=inv_mass, valid=valid, front=front, reverse=reverse, previous=previous, device=device,
                     **constants)
    history = result.history
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity),
            'history_endpoints': merge(enabled, history_endpoints, history.endpoints),
            'history_weights': merge(enabled, history_weights, history.weights),
            'history_closure': merge(enabled, history_closure, history.closure),
            'history_multiplier': merge(enabled, history_multiplier, history.multiplier)}
