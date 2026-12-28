"""Strain limiting along warp and weft: a cloth term that projects the advanced positions after each step.

Constants ``lower`` and ``upper`` (bounds on the warp and weft stretch: one value, (2,) warp then weft, or
(F, 2) in material face order) and ``iterations`` (Jacobi rounds). Needs ``Options(uv=...)``. The inverse
mass is ``1 / mass`` on free nodes and zero on fixed or massless ones, so those keep their state. Writes
``position`` and ``velocity`` (the projected displacement over the advance's timestep). Runs on the reference
and ``sim`` devices; on trn the step owns ``position`` and ``velocity`` and the cloth options refuse it.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, count, face_id, faces, position, velocity, mass, fixed, lower, upper, iterations):
    model, _ = _glue.cloth(sim)
    dt = _glue.timestep(sim)
    position, velocity = np.array(position), np.array(velocity)
    for row in range(len(count)):
        live, order = (slice(row, row + 1), slice(None, count[row])), face_id[row]
        inverse = np.divide(1, mass[live], out=np.zeros_like(mass[live]), where=~fixed[live] & (mass[live] > 0))
        result = ops.run(
            'cloth_strain_limit', _glue.face_uv(model, _glue.uv(sim), order), position[live], velocity[live],
            faces[row], inverse, _glue.by_face(lower, order, model.nface, 1),
            _glue.by_face(upper, order, model.nface, 1), dt, iterations, device=sim._device)
        position[live], velocity[live] = result.position, result.velocity
    return {'position': position, 'velocity': velocity}
