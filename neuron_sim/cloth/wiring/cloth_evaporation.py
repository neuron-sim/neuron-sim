"""Evaporation from both sides of the cloth: a cloth term that updates ``cloth_water`` and
``cloth_temperature`` after each step.

Constants ``humidity`` and ``transfer`` (ambient humidity and mass transfer coefficient: one value, (2,)
for the two sides, minus then plus along the face normal, or (F, 2) in material face order) and ``latent_heat`` (J/kg). Runs on the
advanced positions with the advance's timestep; needs the fields ``cloth_water`` (nodal water mass, zero
by default), ``cloth_temperature`` and ``cloth_heat_capacity``. Evaporated water leaves the cloth and its
latent heat cools the nodes. A row whose positions, water masses or temperatures are not finite (a diverged
environment) keeps its water and temperatures; the other rows are updated as usual.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, count, face_id, faces, position, water, temperature, heat_capacity, humidity, transfer, latent_heat):
    model, _ = _glue.cloth(sim)
    dt = _glue.timestep(sim)
    water, updated = np.array(water), np.array(temperature)
    for row in range(len(count)):
        live, order = count[row], face_id[row]
        if not _glue.finite(position[row, :live], water[row, :live], updated[row, :live]):
            continue
        result = ops.run(
            'cloth_evaporation', position[row:row + 1, :live], faces[row], water[row:row + 1, :live],
            updated[row:row + 1, :live], heat_capacity[row:row + 1, :live],
            _glue.by_face(humidity, order, model.nface, rank=1), _glue.by_face(transfer, order, model.nface, rank=1),
            latent_heat, dt, device=sim._device)
        water[row, :live] = result.water_mass[0]
        updated[row, :live] = result.temperature[0]
    return {'water': water, 'temperature': updated}
