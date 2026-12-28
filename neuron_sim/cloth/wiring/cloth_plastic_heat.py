"""Plastic stretching that heats the cloth: a cloth term that updates ``cloth_plastic_strain`` and
``cloth_temperature`` after each step.

Constants ``stiffness`` and ``yield_strain`` (warp, weft, engineering shear: one value, (3,), or (F, 3) in
material face order) and ``heat_fraction`` (scalar or (F,)). Runs on the advanced positions; needs
``Options(uv=...)`` and the fields ``cloth_temperature``, ``cloth_heat_capacity`` and ``cloth_plastic_strain``
(face slots, 3 components, zero by default). A row whose positions, temperatures or plastic strains are not
finite (a diverged environment) keeps its temperatures and plastic strains; the other rows are updated as usual.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, count, face_id, faces, position, temperature, heat_capacity, plastic_strain, stiffness, yield_strain,
        heat_fraction):
    model, _ = _glue.cloth(sim)
    updated, history = np.array(temperature), np.array(plastic_strain)
    for row in range(len(count)):
        live, order = count[row], face_id[row]
        if not _glue.finite(position[row, :live], updated[row, :live], history[row]):
            continue
        result = ops.run(
            'cloth_plastic_heat', _glue.face_uv(model, _glue.uv(sim), order), position[row:row + 1, :live], faces[row],
            updated[row:row + 1, :live], heat_capacity[row:row + 1, :live],
            _glue.by_face(stiffness, order, model.nface, rank=1),
            _glue.by_face(yield_strain, order, model.nface, rank=1), _glue.by_face(heat_fraction, order, model.nface),
            plastic_strain=history[row:row + 1], device=sim._device)
        updated[row, :live] = result.temperature[0]
        history[row] = result.plastic_strain[0]
    return {'temperature': updated, 'plastic_strain': history}
