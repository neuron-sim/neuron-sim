"""In-plane heat conduction: a cloth term that updates ``cloth_temperature`` after each step.

Constants ``warp`` and ``weft`` (conductivities), ``thickness`` and ``heat_capacity`` (volumetric, J/(m³ K)):
scalars or arrays in material face order. The conduction lumps its own node capacities from the warp/weft
area, thickness and volumetric capacity, so it reads no ``cloth_heat_capacity``. Uses the advance's timestep;
needs ``Options(uv=...)`` and the field ``cloth_temperature``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, count, face_id, faces, temperature, warp, weft, thickness, heat_capacity):
    model, _ = _glue.cloth(sim)
    dt = _glue.timestep(sim)
    updated = np.array(temperature)
    for row in range(len(count)):
        live, order = count[row], face_id[row]
        face = [_glue.by_face(value, order, model.nface) for value in (warp, weft, thickness, heat_capacity)]
        uv = _glue.face_uv(model, _glue.uv(sim), order)
        result = ops.run(
            'cloth_heat_diffusion', uv, faces[row], face[0], face[1], face[2], face[3], updated[row:row + 1, :live], dt,
            device=sim._device)
        updated[row, :live] = result.temperature[0]
    return {'temperature': updated}
