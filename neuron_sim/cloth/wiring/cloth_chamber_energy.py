"""Adiabatic volume work, heat and gas transport between closed cloth chambers: a cloth term that runs
before each step.

Constants ``sides`` and ``openings`` (as for cloth_chamber_exchange), ``heat`` (signed energy per step:
one value or one per chamber), ``conductance`` (one value or one per opening), ``external_pressure``,
``external_temperature``, and the ideal gas constants ``gas_constant`` (R) and ``cv`` (pressure is
``R / cv`` times the internal energy per volume, so air with gamma 1.4 has ``gas_constant = 0.4 * cv``).
Needs the fields ``cloth_gas`` (gas mass per chamber), ``cloth_gas_energy`` (internal energy per
chamber) and ``cloth_previous_position`` (the positions of the last call; the snapshot positions by
default, so the first call does no volume work). The volume work is taken between those positions and the
current ones, which then become ``cloth_previous_position``. Writes gas and energy and adds the pressure
loads of the current shape to ``cloth_applied_force``, which the step that follows applies. Here
``cloth_gas`` is a mass, not the amount pV of the isothermal chamber terms; the cloth options refuse this
term together with cloth_chamber_exchange or cloth_seam_vent.

A cooling ``heat`` larger than the energy a chamber holds after its volume work cannot be applied. Such an
environment row is kept as it is for that step (gas, energy and ``cloth_previous_position`` unchanged, no
pressure load added), and the other rows step as usual; the row steps again once its cooling fits.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue

# The refusal of the operator when a cooling heat exceeds the energy a chamber holds after its volume work.
_COOLING = 'cooling exceeds stored energy'


def run(sim, count, face_id, faces, previous, position, gas, energy, total, sides, openings, heat, conductance,
        external_pressure, external_temperature, gas_constant, cv):
    model, _ = _glue.cloth(sim)
    dt = _glue.timestep(sim)
    gas, energy = np.array(gas), np.array(energy)
    kept = np.array(position)
    for row in range(len(count)):
        live, order = count[row], face_id[row]
        try:
            result = ops.run(
                'cloth_chamber_energy', previous[row:row + 1, :live], position[row:row + 1, :live], faces[row],
                _glue.by_id(sides, order, model.nface), gas[row], energy[row], heat, openings, conductance, dt,
                external_pressure, external_temperature, gas_constant=gas_constant, cv=cv, device=sim._device)
        except ValueError as error:
            if str(error) != _COOLING:
                raise
            kept[row] = previous[row]
            continue
        gas[row], energy[row] = result.gas[0], result.energy[0]
        total = _glue.add_force(total, row, live, result.node_force)
    return {'gas': gas, 'energy': energy, 'previous': kept, 'total': total}
