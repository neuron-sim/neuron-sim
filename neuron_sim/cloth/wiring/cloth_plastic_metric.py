"""Permanent warp/weft stretching in the cloth step: ``Options(membrane='plastic_metric')``.

The membrane force replaces the SVK force and the updated length ratios are written to the step's
``plastic_stretch`` history. Parameters ``warp``, ``weft``, ``shear``, ``warp_yield``, ``weft_yield``
(scalars or arrays in material face order).
"""

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue

REQUIRED = ('warp', 'weft', 'shear', 'warp_yield', 'weft_yield')
ACCEPTED = ()


def step(mesh, wiring, data, result, fields, row):
    count, order = data.count[row], data.face_id[row]
    values = {key: _glue.by_id(value, order, mesh.nface)
              for key, value in wiring.parameters_of('cloth_plastic_metric').items()}
    membrane = ops.run(
        'cloth_plastic_metric', _glue.face_uv(mesh, wiring.uv, order), data.position[row:row + 1, :count],
        data.faces[row], **values, plastic_stretch=data.plastic_stretch[row:row + 1], device=wiring.device)
    result.triangle_force[row] = membrane.face_force[0]
    result.plastic_stretch[row] = membrane.plastic_stretch[0]
