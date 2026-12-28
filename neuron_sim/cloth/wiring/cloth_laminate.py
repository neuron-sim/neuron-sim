"""Layered membrane and bending in the cloth step: ``Options(membrane='laminate')``.

The laminate node force (membrane and edge curvature, from the 3D material reference) enters the step
as external force; the SVK membrane force and the crease hinge force of the row are zero (the crease
history still advances). Parameters ``thickness``, ``offset``, ``angle``, ``warp``, ``weft``, ``shear``
and optionally ``active``: scalars, or arrays (F, L) in material face order with one column per layer.
"""

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue

REQUIRED = ('thickness', 'offset', 'angle', 'warp', 'weft', 'shear')
ACCEPTED = ('active',)


def step(mesh, wiring, data, result, fields, row):
    count, order = data.count[row], data.face_id[row]
    values = {key: _glue.by_id(value, order, mesh.nface)
              for key, value in wiring.parameters_of('cloth_laminate').items()}
    laminate = ops.run(
        'cloth_laminate', _glue.node_reference(mesh, data.node_id[row], count), data.position[row:row + 1, :count],
        data.faces[row], **values, fixed=data.fixed[row:row + 1, :count], device=wiring.device)
    result.triangle_force[row] = 0
    result.bending_force[row] = 0
    result.external_force[row, :count] += laminate.node_force[0]
