"""SPH surface loads on the cloth and cloth-cable links before each step of the joined sph-cloth and cloth-cable
links.

``triangles`` (F, 3) name cloth node slots (as the cloth state lays them out), ``sample_face`` the triangle of each
material sample and ``barycentric`` its point; a row of ``bindings`` (link, 5) names three cloth node slots and two
flat cable node slots (cable * capacity + node) of the committed snapshot that bound one cable segment. The
particles are the SPH state with the density of their last SPH step as the fluid density (a row with no SPH step
since it was attached or reset takes the fluid-only density at the current positions, ``_joined.fluid_density``),
the cloth its current state. The operator's particle velocities over the model timestep replace the SPH ``vel``; its
cloth node forces (surface and links) join the cloth's ``cloth_applied_force`` and its cable node forces the nodal
loads of the cable's bound frame for the coming step (the operator's own cloth and cable motion is not used). Node
masses come from the topics: the cloth ``mass`` and the inverse mass of the cable's bound frame; fixed nodes, empty
or absent slots and massless nodes take no load.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def entry(sim, device, *, triangles, sample_face, barycentric, surface_density, smoothing_length, reference_density,
          pressure_coefficient, viscosity, bindings, weights, coordinate, stiffness, damping, active=True):
    snapshot = _joined.committed(sim)
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 5:
        raise ValueError('sph_cloth_cable_step: expected (link, 5) bindings')
    _joined.check_slots('sph_cloth_cable_step', snapshot, bindings[:, 3:], active)
    bad = _joined.diverged(sim)
    if bad.all():
        return None
    fed = _joined.stand_in(snapshot, bad)
    fluid = sim.solver('sph').read('pos', 'vel', 'mass', 'density', 'valid')
    cloth = sim.solver('cloth').read('position', 'velocity', 'mass', 'fixed', 'count')
    applied = _joined.cloth_force(sim, 'sph_cloth_cable_step')
    dtype = fluid['pos'].dtype
    inverse = _joined.flat(_joined.inverse_mass(sim, fed)).astype(dtype)
    cable_fixed = _joined.flat(fed['fixed']) | ~_joined.live(fed) | (inverse <= 0) | bad[:, None]
    cable_mass = np.where(cable_fixed, 0, 1 / np.where(cable_fixed, 1, inverse)).astype(dtype)
    cloth_fixed = cloth['fixed'] | ~_joined.cloth_present(cloth) | (cloth['mass'] <= 0)
    result = ops.run('sph_cloth_cable_step', fluid['pos'], fluid['vel'], fluid['mass'],
                     _joined.fluid_density(fluid, smoothing_length, device),
                     fluid['valid'], cloth['position'].astype(dtype), cloth['velocity'].astype(dtype),
                     np.where(cloth_fixed, 0, cloth['mass']).astype(dtype), cloth_fixed, np.asarray(triangles),
                     np.asarray(sample_face), np.asarray(barycentric, dtype), surface_density, smoothing_length,
                     reference_density, pressure_coefficient, viscosity, dtype.type(sim._model.opt.timestep),
                     cable_pos=_joined.flat(fed['position']).astype(dtype),
                     cable_vel=_joined.flat(fed['velocity']).astype(dtype), cable_mass=cable_mass,
                     bindings=bindings, weights=weights, coordinate=coordinate, stiffness=stiffness, damping=damping,
                     cable_fixed=cable_fixed, active=active, device=device)
    sim.solver('sph').write(vel=_joined.keep(np.asarray(_joined.output(result, 'vel'), dtype), fluid['vel'], bad))
    force = np.where(cloth_fixed[..., None], 0, _joined.output(result, 'node_force'))
    sim.solver('cloth').write(cloth_applied_force=applied + _joined.keep(force, 0, bad).astype(applied.dtype))
    load = np.where(cable_fixed[..., None], 0, _joined.output(result, 'cable_force'))
    _joined.load(sim, snapshot, load.reshape(snapshot['position'].shape))
    return result
