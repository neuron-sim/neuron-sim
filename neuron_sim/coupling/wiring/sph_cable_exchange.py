"""Drag between SPH particles and cable segments before each step of the joined sph-cable link.

``edges`` (edge, 2) are flat cable node slots (cable * capacity + node) of the committed snapshot; each edge is
sampled once, at ``fraction``. The particles are the SPH state, with the density of their last SPH step (a row with
no SPH step since it was attached or reset takes the fluid-only density at the current positions,
``_joined.fluid_density``; a particle without a positive density takes no drag). The operator's particle velocities
over the model timestep replace the SPH ``vel``; its cable node forces join the nodal loads of the cable's bound
frame for the coming step (the operator's own cable velocity is not used). The cable inverse masses are those of the
bound frame; fixed nodes and empty slots take no load.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def entry(sim, device, *, edges, smoothing_length, axial_drag, transverse_drag, fraction=0.5, edge_valid=True):
    snapshot = _joined.committed(sim)
    edges = np.asarray(edges)
    _joined.check_slots('sph_cable_exchange', snapshot, edges, edge_valid)
    bad = _joined.diverged(sim)
    if bad.all():
        return None
    fed = _joined.stand_in(snapshot, bad)
    fluid = sim.solver('sph').read('pos', 'vel', 'mass', 'density', 'valid')
    dtype = fluid['pos'].dtype
    inverse = _joined.flat(_joined.inverse_mass(sim, fed)).astype(dtype)
    live = _joined.live(fed)
    held = _joined.flat(fed['fixed']) | ~live | (inverse <= 0) | bad[:, None]
    result = ops.run('sph_cable_exchange', fluid['pos'], fluid['vel'], fluid['mass'],
                     _joined.fluid_density(fluid, smoothing_length, device),
                     fluid['valid'], _joined.flat(fed['position']).astype(dtype),
                     _joined.flat(fed['velocity']).astype(dtype), np.where(held, 0, inverse).astype(dtype), edges,
                     smoothing_length, axial_drag, transverse_drag, dtype.type(sim._model.opt.timestep),
                     fraction=fraction, edge_valid=edge_valid, node_valid=live, fixed=held, device=device)
    sim.solver('sph').write(vel=_joined.keep(np.asarray(result.vel, dtype), fluid['vel'], bad))
    force = np.where(held[..., None], 0, result.node_force)
    _joined.load(sim, snapshot, force.reshape(snapshot['position'].shape))
    return result
