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
    """One operator call per group of environment rows with the same live node count and faces (every row of a
    sheet that has not changed its topology): the operator runs each environment in its own partition, so a row
    gets the bits it gets alone, and the step makes one launch for the group, not one per environment."""
    model, _ = _glue.cloth(sim)
    groups = {}
    for row, live in enumerate(count):
        key = int(live), np.ascontiguousarray(faces[row]).tobytes()
        groups.setdefault(key, []).append(row)
    for (live, _), rows in groups.items():
        nodes = np.asarray(rows)[:, None], np.arange(live)[None, :]
        nface = len(face_id[rows[0]])
        result = ops.run(
            'cloth_mass_load', np.stack([_glue.node_reference(model, node_id[row], live) for row in rows]),
            position[nodes], faces[rows[0]], _per_row(density, face_id, rows, nface), fixed[nodes], acceleration,
            _per_row(traction, face_id, rows, nface) if np.ndim(traction) == 2 else traction, device=sim._device)
        for index, row in enumerate(rows):
            total = _glue.add_force(total, row, live, result.body_force[index] + result.face_force[index])
    return {'total': total}


def _per_row(value, face_id, rows, nface):
    """``_glue.by_id`` of each row, stacked (one row per environment), or the value itself when it is a scalar or a
    vector that is the same for every face."""
    values = [_glue.by_id(value, face_id[row], nface) for row in rows]
    return np.stack(values) if np.ndim(value) and np.shape(value)[0] == nface else values[0]
