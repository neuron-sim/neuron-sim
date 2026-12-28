"""Heat carried by air through porous cloth: a cloth term that updates ``cloth_temperature`` after each step.

Constants ``pressure_minus``, ``pressure_plus``, ``temperature_minus``, ``temperature_plus`` (air on either
side, minus behind the winding normal), ``porosity``, ``impedance``, ``volumetric_heat_capacity`` (of the
air) and ``effectiveness``: scalars or arrays in material face order. Runs on the advanced positions with
the advance's timestep; needs the fields ``cloth_temperature`` and ``cloth_heat_capacity``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue

FACE = ('pressure_minus', 'pressure_plus', 'temperature_minus', 'temperature_plus', 'porosity', 'impedance',
        'volumetric_heat_capacity', 'effectiveness')


def run(sim, count, face_id, faces, position, temperature, heat_capacity, **constants):
    model, _ = _glue.cloth(sim)
    dt = _glue.timestep(sim)
    updated = np.array(temperature)
    for row in range(len(count)):
        live, order = count[row], face_id[row]
        face = {key: _glue.by_face(constants[key], order, model.nface) for key in FACE}
        result = ops.run(
            'cloth_porous_heat', position[row:row + 1, :live], faces[row], updated[row:row + 1, :live],
            heat_capacity[row:row + 1, :live], **face, dt=dt, device=sim._device)
        updated[row, :live] = result.temperature[0]
    return {'temperature': updated}
