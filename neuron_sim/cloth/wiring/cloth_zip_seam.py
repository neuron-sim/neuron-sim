"""A zipper that closes stitches between two cloth polylines as its progress moves: a cloth term that runs
before each step.

Constants ``lines`` (two polylines of material vertices; each vertex must have one live node slot),
``lengths`` (increasing material length per line node), ``samples`` ((Z, 2) length on each line per
stitch), ``bounds`` ((Z + 1,) from 0 to 1, one interval per stitch), ``stiffness`` and ``damping`` (one
value or one per stitch). Needs the fields ``cloth_zip_progress`` (one value in [0, 1] per environment,
zero by default; move it with ``sim.solver('cloth').write(cloth_zip_progress=...)``) and
``cloth_zip_closure`` (closure per stitch, zero by default), which is written back. Adds the stitch force
to ``cloth_applied_force``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, count, node_id, position, velocity, fixed, closure, progress, total, lines, lengths, samples, bounds,
        stiffness, damping):
    closure = np.array(closure)
    for row in range(len(count)):
        live = count[row]
        slots = tuple(_glue.node_slots(node_id[row], live, np.asarray(line), 'lines', 'terms') for line in lines)
        result = ops.run(
            'cloth_zip_seam', position[row:row + 1, :live], velocity[row:row + 1, :live], slots, lengths, samples,
            bounds, progress[row], stiffness, damping, previous_closure=closure[row:row + 1],
            fixed=fixed[row:row + 1, :live], device=sim._device)
        closure[row] = result.closure[0]
        total = _glue.add_force(total, row, live, result.node_force)
    return {'closure': closure, 'total': total}
