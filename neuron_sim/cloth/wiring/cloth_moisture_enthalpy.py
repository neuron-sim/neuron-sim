"""Capillary wicking of water along the cloth edges, carrying its heat: a cloth term that updates
``cloth_water`` and ``cloth_temperature`` after each step.

Constants ``dry_mass`` (kg) and ``dry_heat_capacity`` (J/K) per node (one value or one per material
vertex), ``water_specific_heat`` (J/(kg K)) and ``conductance`` (kg/s: one value or one per material edge,
``ClothModel.edges`` order). The edges are those of each row's faces, so split nodes stay connected only
through the faces they share. Uses the advance's timestep; needs the fields ``cloth_water`` (nodal water
mass, zero by default) and ``cloth_temperature``. A row whose water masses or temperatures are not finite
(a diverged environment) keeps both; the other rows are updated as usual.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, count, node_id, faces, water, temperature, dry_mass, dry_heat_capacity, water_specific_heat,
        conductance):
    model, _ = _glue.cloth(sim)
    dt = _glue.timestep(sim)
    vertices = len(model.reference)
    water, updated = np.array(water), np.array(temperature)
    for row in range(len(count)):
        live = count[row]
        if not _glue.finite(water[row, :live], updated[row, :live]):
            continue
        edges = _glue.slot_edges(faces[row])
        result = ops.run(
            'cloth_moisture_enthalpy', edges, water[row:row + 1, :live], updated[row:row + 1, :live],
            _glue.by_node(dry_mass, node_id[row], live, vertices),
            _glue.by_node(dry_heat_capacity, node_id[row], live, vertices), water_specific_heat,
            _glue.by_edge(conductance, model, node_id[row], edges), dt, device=sim._device)
        water[row, :live] = result.water_mass[0]
        updated[row, :live] = result.temperature[0]
    return {'water': water, 'temperature': updated}
