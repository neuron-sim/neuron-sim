"""Two-sided hydrostatic pressure on the cloth faces, added to the cloth applied force.

Levels and densities are scalars or one value per material face; they are put in the row's face slot
order with ``face_id``. ``gravity`` is the (3,) acceleration that sets the vertical.
"""

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(position, faces, face_id, fixed, count, total, level_minus, level_plus, density_minus, density_plus,
        gravity, device='reference'):
    for row, live in enumerate(count):
        nodes = slice(row, row + 1), slice(None, live)
        order, nface = face_id[row], len(face_id[row])
        result = ops.run(
            'cloth_hydrostatic', position[nodes], faces[row], _glue.by_id(level_minus, order, nface),
            _glue.by_id(level_plus, order, nface), _glue.by_id(density_minus, order, nface),
            _glue.by_id(density_plus, order, nface), gravity=gravity, fixed=fixed[nodes], device=device)
        total = _glue.add_force(total, row, live, result.node_force)
    return {'total': total}
