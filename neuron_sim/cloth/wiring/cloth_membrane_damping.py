"""Viscous membrane damping as a cloth term: adds its node force to ``cloth_applied_force`` before the step.

Constants ``stretch`` and ``shear`` (viscosities, scalars or arrays in material face order); needs
``Options(uv=...)``.
"""

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, count, face_id, faces, position, velocity, total, stretch, shear):
    model, _ = _glue.cloth(sim)
    for row in range(len(count)):
        live, order = count[row], face_id[row]
        membrane = ops.run(
            'cloth_membrane_damping', _glue.face_uv(model, _glue.uv(sim), order), position[row:row + 1, :live],
            velocity[row:row + 1, :live], faces[row], _glue.by_id(stretch, order, model.nface),
            _glue.by_id(shear, order, model.nface), device=sim._device)
        total = _glue.add_force(total, row, live, membrane.node_force)
    return {'total': total}
