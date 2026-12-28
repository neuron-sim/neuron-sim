"""Airflow through porous cloth (screen law), with its pressure load added to the cloth applied force.

Pressures, porosity and impedance are scalars or one value per material face; the flow velocities are
(3,) vectors or one per material face. Per-face values are put in the row's face slot order with
``face_id``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(position, velocity, faces, face_id, fixed, count, total, pressure_minus, pressure_plus, flow_minus,
        flow_plus, porosity, impedance, device='reference'):
    for row, live in enumerate(count):
        nodes = slice(row, row + 1), slice(None, live)
        order, nface = face_id[row], len(face_id[row])

        # Called only inside this iteration; the defaults bind this row's face order explicitly.
        def face(value, order=order, nface=nface):
            return _glue.by_id(value, order, nface)

        def flow(value):
            return face(value) if np.ndim(value) == 2 else value

        result = ops.run(
            'cloth_permeability', position[nodes], velocity[nodes], faces[row], face(pressure_minus),
            face(pressure_plus), flow(flow_minus), flow(flow_plus), face(porosity), face(impedance), fixed=fixed[nodes],
            device=device)
        total = _glue.add_force(total, row, live, result.node_force)
    return {'total': total}
