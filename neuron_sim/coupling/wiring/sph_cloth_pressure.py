"""Two-sided SPH boundary loads on the cloth before each step of the joined sph-cloth link.

``triangles`` (F, 3) name cloth node slots (as the cloth state lays them out), ``sample_face`` the triangle of each
material sample and ``barycentric`` its point. The particles are the SPH state with the density of their last SPH
step as the fluid density (a row with no SPH step since it was attached or reset takes the fluid-only density at the
current positions, ``_joined.fluid_density``); the cloth is its current state. The operator's particle velocities
over the model timestep replace the SPH ``vel``; its cloth node forces join the cloth's ``cloth_applied_force`` for
the coming step (the operator's own cloth velocity is not used). Fixed cloth nodes, slots past the live count and
massless nodes take no load.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def entry(sim, device, *, triangles, sample_face, barycentric, surface_density, smoothing_length, reference_density,
          pressure_coefficient, viscosity):
    fluid = sim.solver('sph').read('pos', 'vel', 'mass', 'density', 'valid')
    cloth = sim.solver('cloth').read('position', 'velocity', 'mass', 'fixed', 'count')
    applied = _joined.cloth_force(sim, 'sph_cloth_pressure')
    dtype = fluid['pos'].dtype
    fixed = cloth['fixed'] | ~_joined.cloth_present(cloth) | (cloth['mass'] <= 0)
    result = ops.run('sph_cloth_pressure', pos=fluid['pos'], vel=fluid['vel'], mass=fluid['mass'],
                     fluid_density=_joined.fluid_density(fluid, smoothing_length, device), valid=fluid['valid'],
                     node_pos=cloth['position'].astype(dtype),
                     node_vel=cloth['velocity'].astype(dtype),
                     node_mass=np.where(fixed, 0, cloth['mass']).astype(dtype), fixed=fixed,
                     triangles=np.asarray(triangles), sample_face=np.asarray(sample_face), barycentric=np.asarray(barycentric, dtype), surface_density=surface_density,
                     smoothing_length=smoothing_length, reference_density=reference_density,
                     pressure_coefficient=pressure_coefficient, viscosity=viscosity,
                     dt=dtype.type(sim._model.opt.timestep), device=device)
    sim.solver('sph').write(vel=np.asarray(_joined.output(result, 'vel'), dtype))
    force = np.where(fixed[..., None], 0, _joined.output(result, 'node_force'))
    sim.solver('cloth').write(cloth_applied_force=applied + force.astype(applied.dtype))
    return result
