"""tgs_dynamic_islands in place of the joint and contact sweeps of the TGS solve: normal rows swept by island.

Every substep groups the valid contacts by the dynamic bodies they connect (fixed bodies never join
two islands) and sweeps the rows island by island, slot order within an island; there is no friction
and no restitution. The contact set is the same in every substep.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _tgs


def check(model):
    """Refuse models with slide-limit rows."""
    _tgs.contact_only(model, "tgs_contact='dynamic_islands'")


def step(state, args, seed, *, device):
    """Contact hook of the TGS solve: the operator's trace, nothing to keep; it runs on ``device``."""
    valid = args['valid']
    trace = ops.run(
        'tgs_dynamic_islands', args['xpos'], args['xquat'], args['linear'], args['angular'], args['inv_mass'], args['inv_inertia'],
        args['body'], args['anchor'], args['frame'][..., 0, :], args['gap0'],
        np.broadcast_to(valid[..., None], (*valid.shape, args['substeps'])).copy(), args['timestep'],
        args['iterations'], device=device)
    return trace, {}
