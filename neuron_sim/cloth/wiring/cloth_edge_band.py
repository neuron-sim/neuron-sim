"""Springs, dampers and preload along the cloth boundary loops, added to the cloth applied force.

Each environment row is evaluated on its live node slots against the material reference of those
slots, so the boundary follows the row's current (possibly torn) topology. The coefficients are
scalars or broadcast to the row's boundary edges in ``boundary_loops`` order.
"""

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, position, velocity, faces, node_id, fixed, count, total, stiffness, damping, pretension):
    model, _ = _glue.cloth(sim)
    for row, live in enumerate(count):
        nodes = slice(row, row + 1), slice(None, live)
        result = ops.run(
            'cloth_edge_band', _glue.node_reference(model, node_id[row], live), position[nodes], velocity[nodes],
            faces[row], stiffness, damping=damping, pretension=pretension, fixed=fixed[nodes], device=sim._device)
        total = _glue.add_force(total, row, live, result.node_force)
    return {'total': total}
