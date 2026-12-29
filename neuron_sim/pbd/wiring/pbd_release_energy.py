"""Released distance links settle their stored tensile energy into velocities before the frame step.

The frame history the operator reads is the step state's: the plan's distance endpoints, the
distance IDs, the current rest lengths and compliances (the operator uses the current frame's
parameters for every link), the history mask and multipliers. Its outputs are written back as
the velocity, the distance mask and the history mask and multipliers the frame step then uses.
"""

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import merge


def entry(sim, position, velocity, inv_mass, valid, enabled, constraint_valid, constraint_id, rest_length, compliance,
          history_valid, multiplier, history_timestep, released, release, device, **constants):
    """Run pbd_release_energy on the requested links; returns velocity, masks, multipliers and released."""
    if not enabled.any():
        return {'velocity': velocity, 'constraint_valid': constraint_valid, 'history_valid': history_valid,
                'multiplier': multiplier, 'released': released}
    endpoints = sim.solver('pbd').options.plan.endpoints('distance')
    history = ops.locate('pbd_frame_history', 'static').FrameHistory(
        history_timestep.reshape(-1)[0], constraint_id, endpoints, rest_length, compliance, history_valid, multiplier)
    result = ops.run('pbd_release_energy', position=position, velocity=velocity, inv_mass=inv_mass, valid=valid,
                     constraint_valid=constraint_valid, history=history, release=release, released=released,
                     device=device, **constants)
    return {'velocity': merge(enabled, velocity, result.velocity),
            'constraint_valid': merge(enabled, constraint_valid, result.constraint_valid),
            'history_valid': merge(enabled, history_valid, result.history.valid),
            'multiplier': merge(enabled, multiplier, result.history.multiplier),
            'released': merge(enabled, released, result.released)}
