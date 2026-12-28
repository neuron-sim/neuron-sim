"""Grey-body radiation: a cloth term that updates ``cloth_temperature`` (kelvin) after each step.

Constants ``emissivity`` and ``radiation_temperature`` (kelvin): one value, or arrays in material face order,
(F,) for both sides or (F, 2) per side. Runs on the advanced positions with the advance's timestep; needs
the fields ``cloth_temperature`` and ``cloth_heat_capacity``. A row whose positions or temperatures are not
finite (a diverged environment) keeps its temperatures; the other rows are updated as usual.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, count, face_id, faces, position, temperature, heat_capacity, emissivity, radiation_temperature):
    model, _ = _glue.cloth(sim)
    dt = _glue.timestep(sim)
    updated = np.array(temperature)
    for row in range(len(count)):
        live, order = count[row], face_id[row]
        if not _glue.finite(position[row, :live], updated[row, :live]):
            continue
        result = ops.run(
            'cloth_radiative_heat', position[row:row + 1, :live], faces[row], updated[row:row + 1, :live],
            _glue.by_side(emissivity, order, model.nface), _glue.by_side(radiation_temperature, order, model.nface),
            heat_capacity[row:row + 1, :live], dt, device=sim._device)
        updated[row, :live] = result.temperature[0]
    return {'temperature': updated}
