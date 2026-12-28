"""Isothermal gas exchange between closed cloth chambers: a cloth term that runs before each step.

Constants ``sides`` ((F, 2) chamber on each side of every material face, wound from side 0 to side 1;
-1 is the exterior), ``openings`` ((O, 2) chamber pairs, -1 the exterior), ``conductance`` (one value or
one per opening, area included) and ``external_pressure``. Every chamber is one closed shell of the
cloth's faces (a cloth edge has at most two faces, so chambers do not share a face). Needs the field
``cloth_gas`` (the amount pV per chamber). Writes the exchanged gas and adds the pressure loads of the
new pressures to ``cloth_applied_force``; uses the advance's timestep.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, count, face_id, faces, position, gas, total, sides, openings, conductance, external_pressure):
    model, _ = _glue.cloth(sim)
    dt = _glue.timestep(sim)
    gas = np.array(gas)
    for row in range(len(count)):
        live, order = count[row], face_id[row]
        result = ops.run(
            'cloth_chamber_exchange', position[row:row + 1, :live], faces[row], _glue.by_id(sides, order, model.nface),
            gas[row], openings, conductance, dt, external_pressure, device=sim._device)
        gas[row] = result.gas[0]
        total = _glue.add_force(total, row, live, result.node_force)
    return {'gas': gas, 'total': total}
