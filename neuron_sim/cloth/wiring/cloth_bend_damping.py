"""Viscous hinge damping on every cloth environment, added to the cloth applied force.

The hinges, their activity and the fixed flags come from the cloth step state, one environment row at
a time over its live node slots. ``damping`` is a scalar or one value per material hinge.
"""

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(position, velocity, hinges, hinge_id, active, fixed, count, total, damping, device='reference'):
    for row, live in enumerate(count):
        nodes = slice(row, row + 1), slice(None, live)
        coefficient = _glue.by_id(damping, hinge_id[row], len(hinge_id[row]))
        result = ops.run(
            'cloth_bend_damping', position[nodes], velocity[nodes], hinges[row], damping=coefficient,
            active=active[row:row + 1], fixed=fixed[nodes], device=device)
        total = _glue.add_force(total, row, live, result.node_force)
    return {'total': total}
