"""Friction heat of sliding stitches in the cloth step: ``Options(stitch='sliding', friction_heat=True)``.

Runs inside the sliding stitch force (``cloth_sliding_seam``) of each row, on that row's result: the
stitch point velocities, the friction force on side 0 (the stitch force along the rail tangent) and the
stitches that slide this step. Each stitch's two sample edges and coordinates are the anchor and rail
nodes ``cloth_sliding_seam`` sampled, at the material coordinate and at the updated slip. The heat is
added to ``cloth_temperature``; ``cloth_heat_capacity`` gives the node capacities. Give both initial values
in ``Options(fields=...)``. Parameters ``effusivity`` ((Z, 2) per stitch side, or one value) and optionally
``heat_fraction``; ``dt`` is the step's timestep. A row whose temperatures, slips or sliding stitch velocities
and forces are not finite (a diverged environment) keeps its temperatures; the other rows are heated as usual.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.seams.cloth_sliding_seam import reference as sliding_seam
from neuron_sim.cloth.wiring import _glue

REQUIRED = ('effusivity',)
ACCEPTED = ('heat_fraction',)


def step(mesh, wiring, data, fields, row, sliding, edges):
    """Heat one row's ``cloth_temperature`` from its ``cloth_sliding_seam`` result ``sliding`` over the
    anchor and rail node slots ``edges``."""
    values = dict(wiring.parameters_of('cloth_seam_friction_heat'))
    stitches = wiring.parameters_of('cloth_sliding_seam')
    dtype = sliding.point_velocity.dtype
    knots = tuple(np.asarray(side, dtype) for side in stitches['knots'])
    base, neutral = np.asarray(stitches['coordinate'], dtype).T
    pairs, coordinate = [], []
    for nodes, grid, location in zip(edges, knots, (base, neutral + sliding.slip[0]), strict=True):
        index, fraction = sliding_seam._locate(grid, location)
        pairs.append(nodes[index[:, None] + np.arange(2)])
        coordinate.append(fraction)
    tangent = sliding.tangent
    force = (sliding.point_force[:, :, 0] * tangent).sum(axis=-1, keepdims=True) * tangent
    count = data.count[row]
    temperature = fields['cloth_temperature']
    moving = np.asarray(sliding.sliding, bool)
    if not _glue.finite(temperature[row, :count], coordinate, sliding.point_velocity[moving], force[moving]):
        return
    heat = ops.run(
        'cloth_seam_friction_heat', sliding.point_velocity, force, np.stack(pairs, axis=1),
        np.stack(coordinate, axis=1), temperature[row:row + 1, :count],
        fields['cloth_heat_capacity'][row:row + 1, :count], values.pop('effusivity'), _glue.timestep(wiring.timestep),
        sliding=sliding.sliding, **values, device=wiring.device)
    temperature[row, :count] = heat.temperature[0]
