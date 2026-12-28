"""Heat conduction across stitched seams: a cloth term that updates ``cloth_temperature`` after each step.

Constants ``length`` (effective stitched length) and ``resistance`` (line resistance): one value or one per
material seam. Stitch points are the seam edges at the model's seam coordinates; released stitches
(``seam_active`` false) insulate. Runs with the advance's timestep; needs the fields ``cloth_temperature``
and ``cloth_heat_capacity``. A row whose temperatures are not finite (a diverged environment) keeps them;
the other rows are updated as usual.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, count, seam_id, seam_edges, seam_active, temperature, heat_capacity, length, resistance):
    model, _ = _glue.cloth(sim)
    dt = _glue.timestep(sim)
    updated = np.array(temperature)
    for row in range(len(count)):
        live, seams = count[row], seam_id[row]
        if not _glue.finite(updated[row, :live]):
            continue
        result = ops.run(
            'cloth_seam_heat', updated[row:row + 1, :live], heat_capacity[row:row + 1, :live], seam_edges[row],
            model.binding.coordinate[seams], _glue.by_id(length, seams, model.nseam),
            _glue.by_id(resistance, seams, model.nseam), dt, active=seam_active[row:row + 1], device=sim._device)
        updated[row, :live] = result.temperature[0]
    return {'temperature': updated}
