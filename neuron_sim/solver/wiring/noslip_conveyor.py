"""noslip_conveyor after the NoSlip pass: conveyor surfaces drive the contacts' tangential speed.

Each geom has a surface velocity in its own frame, the extra state ``noslip_conveyor_velocity``
(ngeom, 3), initial value ``Options(conveyor=...)``, writable through ``sim.solver("solver").write``.
After the NoSlip pass, every contact with tangent rows is driven toward the difference of its two
surfaces' velocities (``geom_xmat`` maps them to world), from zero correction within the friction
disk of its normal impulse (first sliding coefficient). Velocities, inverse masses and frames come
from ``IterativeStepState.rigid``; the impulses go back through the bodies' COM Jacobians.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.solver.wiring import _noslip

READS = (*_noslip.READS, 'geom_xmat')
STATE = (FieldSpec('noslip_conveyor_velocity', ('ngeom', 3), 'real', 'solve', 'noslip_conveyor_velocity'),)


def step(model, data, *, device):
    """Insert hook of the NoSlip schedule: the fields it changes after the NoSlip pass; the scan runs on
    ``device`` (the Sim's: its NumPy reference on ``"cpu"``, its kernel on ``"simulator"``)."""
    state, args, linear, angular, load, valid = _noslip.solved(model, data)
    env = np.arange(data.nenv)[:, None, None]
    geom = np.where(valid[..., None], data.contact_geom, 0)
    result = ops.run(
        'noslip_conveyor', args['cvel'], args['inv_mass'], args['inv_inertia'], args['body_id'], args['arm'], args['frame'],
        data.geom_xmat[env, geom], data.noslip_conveyor_velocity[env, geom], np.where(valid, load[..., 0], 0),
        np.where(valid, data.contact_friction[..., 0], 0), valid, int(model.opt.noslip_iterations), device=device)
    force = _noslip.world(args['frame'], result.impulse)
    return _noslip.commit(state, data, _noslip.generalized(args, linear, angular, force), result.impulse)
