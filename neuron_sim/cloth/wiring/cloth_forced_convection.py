"""Wind-driven convection: a cloth term that updates ``cloth_temperature`` after each step.

Constants ``wind`` (xyz, or (F, 3) in material face order), ``ambient``, ``still_coeff`` and ``speed_coeff``
(one value, or arrays in material face order: (F,) for both sides or (F, 2) per side). Runs on the advanced
positions and velocities with the advance's timestep; needs the fields ``cloth_temperature`` and
``cloth_heat_capacity``. A row whose positions, velocities or temperatures are not finite (a diverged
environment) keeps its temperatures; the other rows are updated as usual.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, count, face_id, faces, position, velocity, temperature, heat_capacity, wind, ambient, still_coeff,
        speed_coeff):
    model, _ = _glue.cloth(sim)
    dt = _glue.timestep(sim)
    updated = np.array(temperature)
    for row in range(len(count)):
        live, order = count[row], face_id[row]
        if not _glue.finite(position[row, :live], velocity[row, :live], updated[row, :live]):
            continue
        air = _glue.by_face(wind, order, model.nface, rank=1)
        sides = [_glue.by_side(value, order, model.nface) for value in (ambient, still_coeff, speed_coeff)]
        result = ops.run(
            'cloth_forced_convection', position[row:row + 1, :live], velocity[row:row + 1, :live], faces[row],
            updated[row:row + 1, :live], heat_capacity[row:row + 1, :live], air[:, None] if air.ndim == 2 else air,
            *sides, dt, device=sim._device)
        updated[row, :live] = result.temperature[0]
    return {'temperature': updated}
