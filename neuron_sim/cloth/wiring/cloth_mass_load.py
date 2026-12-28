"""Body and traction loads on the cloth faces, added to the cloth applied force.

``density`` (per reference area) is a scalar or one value per material face, ``traction`` (per current
area) a (3,) vector or one per material face; both are put in the row's face slot order with
``face_id``. ``acceleration`` is the (3,) body acceleration. The body force is the lumped mass of
``density`` times ``acceleration``; the node mass of the cloth step state is not changed.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, position, faces, face_id, node_id, fixed, count, total, density, acceleration, traction):
    model, _ = _glue.cloth(sim)
    for row, live in enumerate(count):
        nodes = slice(row, row + 1), slice(None, live)
        order, nface = face_id[row], len(face_id[row])
        result = ops.run(
            'cloth_mass_load', _glue.node_reference(model, node_id[row], live), position[nodes], faces[row],
            _glue.by_id(density, order, nface), fixed[nodes], acceleration,
            _glue.by_id(traction, order, nface) if np.ndim(traction) == 2 else traction, device=sim._device)
        total = _glue.add_force(total, row, live, result.body_force + result.face_force)
    return {'total': total}
