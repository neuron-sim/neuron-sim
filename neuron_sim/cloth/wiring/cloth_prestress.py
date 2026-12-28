"""Membrane with a sewing-pattern rest shape in the cloth step: ``Options(membrane='prestress')``.

Parameters ``warp``, ``weft``, ``shear`` and optionally ``warp_scale``, ``weft_scale``, ``initial_shear``
(scalars or arrays in material face order).
"""

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue

REQUIRED = ('warp', 'weft', 'shear')
ACCEPTED = ('warp_scale', 'weft_scale', 'initial_shear')


def step(mesh, wiring, data, result, fields, row):
    count, order = data.count[row], data.face_id[row]
    values = {key: _glue.by_id(value, order, mesh.nface)
              for key, value in wiring.parameters_of('cloth_prestress').items()}
    membrane = ops.run(
        'cloth_prestress', _glue.face_uv(mesh, wiring.uv, order), data.position[row:row + 1, :count], data.faces[row],
        **values, fixed=data.fixed[row:row + 1, :count], device=wiring.device)
    result.triangle_force[row] = membrane.face_force[0]
