"""Linearly implicit membrane step in the cloth step: ``Options(integrator='implicit')``.

Replaces the SVK membrane and the explicit node update of each row. The crease, stitch, aerodynamic and
applied forces and the step's linear drag are assembled on the nodes by ``cloth_node_step`` with no
membrane force and enter the implicit step as its external force. ``triangle_force`` holds the elastic
membrane corner forces at the start of the step and ``total_force`` the assembled load plus their node
sum. Parameters ``warp``, ``weft`` and ``shear`` and optionally ``stretch_damping``, ``shear_damping`` and
``iterations`` (scalars or arrays in material face order; the advance needs one timestep for every node).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue

REQUIRED = ('warp', 'weft', 'shear')
ACCEPTED = ('stretch_damping', 'shear_damping', 'iterations')


def step(mesh, wiring, data, result, fields, row, dt, damping):
    count, order = data.count[row], data.face_id[row]
    live = (slice(row, row + 1), slice(None, count))
    values = {key: value if key == 'iterations' else _glue.by_id(value, order, mesh.nface)
              for key, value in wiring.parameters_of('cloth_membrane_implicit').items()}
    position, velocity, mass, fixed = data.position[live], data.velocity[live], data.mass[live], data.fixed[live]
    load = ops.run(
        'cloth_node_step', data.faces[row], np.zeros_like(result.triangle_force[row:row + 1]), data.hinges[row],
        result.bending_force[row:row + 1], result.external_force[live], mass, position, velocity, fixed, position, dt,
        damping, device=wiring.device)
    implicit = ops.run(
        'cloth_membrane_implicit', _glue.face_uv(mesh, wiring.uv, order), position, velocity, data.faces[row], mass,
        load.total_force, _glue.timestep(dt), **values, fixed=fixed, device=wiring.device)
    result.triangle_force[row] = implicit.face_force[0]
    result.total_force[live] = load.total_force + implicit.node_force
    result.reaction[live] = implicit.reaction
    result.velocity[live] = implicit.velocity
    result.position[live] = implicit.position
