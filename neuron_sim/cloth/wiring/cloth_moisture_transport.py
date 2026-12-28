"""Water flow across the cloth edges followed by the swelling loads: a cloth term that runs before each
step.

Constants ``capacity`` and ``dry_mass`` (water capacity and dry mass per face: one value or one per
material face), ``conductance`` (one value or one per interior material edge, in the material hinge
order) and the swelling membrane ``alpha_warp``, ``alpha_weft``, ``warp``, ``weft``,
``shear`` (one value or one per material face; zeros give the water flow alone). Uses the advance's
timestep, the row's faces, face ids and ``boundary`` flags (boundary and split edges are sealed); needs
``Options(uv=...)`` and the field ``cloth_face_water`` (water mass per face slot, zero by default).
Writes the new face water and adds the swelling node force to ``cloth_applied_force``. That force comes
on top of the step's membrane force; it does not replace it.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, count, face_id, faces, position, fixed, boundary, water, total, capacity, dry_mass, conductance,
        alpha_warp, alpha_weft, warp, weft, shear):
    model, _ = _glue.cloth(sim)
    dt = _glue.timestep(sim)
    water = np.array(water)
    uv = _glue.material_uv(model, _glue.uv(sim))
    for row in range(len(count)):
        live, order = count[row], face_id[row]
        material = np.empty_like(water[row:row + 1])
        material[0, order] = water[row]
        result = ops.run(
            'cloth_moisture_transport', uv, position[row:row + 1, :live], model.binding.initial.faces, material,
            capacity, dry_mass, conductance, dt, alpha_warp=alpha_warp, alpha_weft=alpha_weft, warp=warp, weft=weft,
            shear=shear, fixed=fixed[row:row + 1, :live], current_faces=faces[row], face_id=order[None],
            boundary=boundary[row:row + 1], device=sim._device)
        water[row] = result.water[0, order]
        total = _glue.add_force(total, row, live, result.node_force)
    return {'water': water, 'total': total}
