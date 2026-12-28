"""Rotational spring and damper against twist between the two panels of each seam: a cloth term that runs
before each step.

Each side of a seam is framed by its stitched face edge and the third corner of that face. Constants
``stiffness`` and ``damping`` (one value or one per material seam). Needs the field ``cloth_seam_angle``
(the last measured twist per seam, zero by default), which lifts the new angle to the nearest turn and is
written back. Released seams (``seam_active`` false) exert no force. Adds the node force to
``cloth_applied_force``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, count, face_id, faces, seam_id, seam_active, position, velocity, fixed, angle, total, stiffness,
        damping):
    model, _ = _glue.cloth(sim)
    angle = np.array(angle)
    for row in range(len(count)):
        live, order = count[row], seam_id[row]
        result = ops.run(
            'cloth_seam_rotation', position[row:row + 1, :live], velocity[row:row + 1, :live],
            _glue.seam_frames(model, faces[row], face_id[row], order), 0.,
            stiffness=_glue.by_id(stiffness, order, model.nseam), damping=_glue.by_id(damping, order, model.nseam),
            fixed=fixed[row:row + 1, :live], active=seam_active[row:row + 1], previous_angle=angle[row:row + 1],
            device=sim._device)
        angle[row] = result.angle[0]
        total = _glue.add_force(total, row, live, result.node_force)
    return {'angle': angle, 'total': total}
