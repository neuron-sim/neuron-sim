"""SPH boundary loads on cable centerlines before each step of the joined sph-cable link.

``edges`` (edge, 2) are flat cable node slots (cable * capacity + node) of the committed snapshot; ``cuts`` and
``radius`` give each edge's material quadrature (the operator's ``Samples``). The particles are the SPH state, with
the density of their last SPH step as the fluid density (a row with no SPH step since it was attached or reset takes
the fluid-only density at the current positions, ``_joined.fluid_density``). The loads become loads of the coming
step: the particle forces change the SPH ``vel`` by force over mass times the model timestep (valid particles with a
positive mass), and the cable node forces join the nodal loads of the cable's bound frame. The cable inverse masses
are those of the bound frame; fixed nodes and empty slots take no load.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def entry(sim, device, *, edges, cuts, radius, smoothing_length, reference_density, pressure_coefficient,
          viscosity, edge_valid=True, sample_valid=True):
    from neuron_sim.coupling.deformable.sph_cable_load.static import Samples

    samples = Samples(edges, cuts, radius)
    snapshot = _joined.committed(sim)
    _joined.check_slots('sph_cable_load', snapshot, samples.edges, edge_valid)
    bad = _joined.diverged(sim)
    if bad.all():
        return None
    fed = _joined.stand_in(snapshot, bad)
    fluid = sim.solver('sph').read('pos', 'vel', 'mass', 'density', 'valid')
    dtype = fluid['pos'].dtype
    inverse = _joined.flat(_joined.inverse_mass(sim, fed)).astype(dtype)
    live = _joined.live(fed)
    held = _joined.flat(fed['fixed']) | ~live | (inverse <= 0) | bad[:, None]
    result = ops.run('sph_cable_load', samples, fluid['pos'], fluid['vel'], fluid['mass'],
                     _joined.fluid_density(fluid, smoothing_length, device),
                     fluid['valid'], _joined.flat(fed['position']).astype(dtype),
                     _joined.flat(fed['velocity']).astype(dtype), np.where(held, 0, inverse).astype(dtype), live,
                     edge_valid, sample_valid, held, smoothing_length=smoothing_length,
                     reference_density=reference_density, pressure_coefficient=pressure_coefficient,
                     viscosity=viscosity, device=device)
    mass = fluid['mass']
    moving = fluid['valid'] & (mass > 0)
    scale = np.divide(dtype.type(sim._model.opt.timestep), mass, out=np.zeros_like(mass), where=moving)
    velocity = fluid['vel'] + scale[..., None] * np.asarray(result.particle_force, dtype)
    sim.solver('sph').write(vel=_joined.keep(velocity.astype(dtype), fluid['vel'], bad))
    force = np.where(held[..., None], 0, result.node_force)
    _joined.load(sim, snapshot, force.reshape(snapshot['position'].shape))
    return result
