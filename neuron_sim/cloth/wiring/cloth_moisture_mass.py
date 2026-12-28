"""Water exchange between neighbouring faces and the weight of wet cloth: a cloth term that runs before
each step.

Constants ``adjacency`` ((P, 2) pairs of material faces that exchange water), ``reference_area``,
``dry_mass`` and ``capacity`` (per face: one value or one per material face), ``flux`` (external water
flux per area and time, same forms), ``conductance`` (one value) and ``gravity`` ((3,)). Uses the
advance's timestep; needs the field ``cloth_face_water`` (water mass per face slot, zero by default).
Writes the new face water, replaces the node ``mass`` of the cloth state by the lumped wet face mass
(dry plus water) and adds its weight to ``cloth_applied_force``.

The face ids in ``adjacency`` must be integers in [0, nface). Every free live node must get a positive mass:
``dry_mass`` and ``reference_area`` must be positive on the faces around it (a face with nonpositive area
carries no mass). A row where a free node would get a zero or non-finite mass is refused with ValueError
naming the environment, before the cloth step would refuse the whole batch.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, count, face_id, faces, mass, fixed, water, total, adjacency, reference_area, dry_mass, capacity, flux,
        conductance, gravity):
    from neuron_sim.errors import OptionsError

    model, _ = _glue.cloth(sim)
    dt = _glue.timestep(sim)
    water, mass = np.array(water), np.array(mass)
    adjacency = _glue.material_faces(model, adjacency, 'adjacency', 'terms')
    if adjacency.ndim != 2 or adjacency.shape[1] != 2:
        raise OptionsError('cloth Options.terms: adjacency: expected (P, 2) pairs of material face ids')
    for row in range(len(count)):
        live, order = count[row], face_id[row]
        face = {key: _glue.by_face(value, order, model.nface) for key, value in dict(
            reference_area=reference_area, dry_mass=dry_mass, capacity=capacity, flux=flux).items()}
        result = ops.run(
            'cloth_moisture_mass', faces[row], _glue.face_slots(order, adjacency), face['reference_area'],
            face['dry_mass'], water[row:row + 1], face['capacity'], face['flux'], conductance, dt,
            fixed[row:row + 1, :live], gravity, device=sim._device)
        free = ~np.asarray(fixed[row, :live], bool)
        wet = result.mass[0]
        if not np.all(np.isfinite(wet[free]) & (wet[free] > 0)):
            raise ValueError(f'cloth_moisture_mass: environment {row}: free nodes would get a zero or non-finite '
                             'mass; dry_mass and reference_area must be positive on every face around a free node')
        water[row] = result.water[0]
        mass[row, :live] = wet
        total = _glue.add_force(total, row, live, result.body_force)
    return {'water': water, 'mass': mass, 'total': total}
