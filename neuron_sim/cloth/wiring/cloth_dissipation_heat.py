"""Membrane damping work as heat: a cloth term that updates ``cloth_temperature`` after each step.

Constants ``warp``, ``weft``, ``shear`` (membrane viscosities), ``reference_temperature``, ``alpha_warp`` and
``alpha_weft`` (thermal expansion): scalars or arrays in material face order. Runs on the advanced positions
and velocities with the advance's timestep; needs ``Options(uv=...)`` and the fields ``cloth_temperature`` and
``cloth_heat_capacity``. The thermal rest metric it also returns is not kept. A row whose positions,
velocities or temperatures are not finite (a diverged environment) keeps its temperatures; the other rows are
updated as usual.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, count, face_id, faces, position, velocity, temperature, heat_capacity, warp, weft, shear,
        reference_temperature, alpha_warp, alpha_weft):
    model, _ = _glue.cloth(sim)
    dt = _glue.timestep(sim)
    updated = np.array(temperature)
    for row in range(len(count)):
        live, order = count[row], face_id[row]
        if not _glue.finite(position[row, :live], velocity[row, :live], updated[row, :live]):
            continue
        face = {key: _glue.by_face(value, order, model.nface) for key, value in dict(
            warp=warp, weft=weft, shear=shear, reference_temperature=reference_temperature,
            alpha_warp=alpha_warp, alpha_weft=alpha_weft).items()}
        result = ops.run(
            'cloth_dissipation_heat', _glue.face_uv(model, _glue.uv(sim), order), position[row:row + 1, :live],
            velocity[row:row + 1, :live], faces[row], updated[row:row + 1, :live], heat_capacity[row:row + 1, :live],
            dt, **face, device=sim._device)
        updated[row, :live] = result.temperature[0]
    return {'temperature': updated}
