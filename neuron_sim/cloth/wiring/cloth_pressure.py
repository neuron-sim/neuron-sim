"""Volume-dependent internal pressure of closed cloth shells, added to the cloth applied force.

The faces of every environment row must form closed, outward-wound shells; an open or torn row
raises the operator's ValueError. The parameters are scalars or one value per chamber, in the
operator's chamber numbering of the row's faces.
"""

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(position, faces, count, total, reference_volume, coefficient, external_pressure, device='reference'):
    for row, live in enumerate(count):
        nodes = slice(row, row + 1), slice(None, live)
        result = ops.run(
            'cloth_pressure', position[nodes], faces[row], reference_volume, coefficient, external_pressure,
            device=device)
        total = _glue.add_force(total, row, live, result.node_force)
    return {'total': total}
