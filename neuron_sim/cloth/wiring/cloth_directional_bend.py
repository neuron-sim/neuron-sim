"""Warp/weft-dependent hinge bending in the cloth step: ``Options(bending='directional')``.

Replaces the crease hinge force; the crease history (``rest_angle``) still advances and the bend is
measured from the updated rest angle. Parameters ``warp`` and ``weft`` are scalars or arrays in material
hinge order.
"""

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue

REQUIRED = ('warp', 'weft')
ACCEPTED = ()


def step(mesh, wiring, data, result, fields, row):
    count, order = data.count[row], data.hinge_id[row]
    values = wiring.parameters_of('cloth_directional_bend')
    bend = ops.run(
        'cloth_directional_bend', _glue.hinge_uv(mesh, wiring.uv, order), data.position[row:row + 1, :count],
        data.hinges[row], *(_glue.by_id(values[key], order, mesh.nhinge) for key in REQUIRED),
        rest_angle=result.rest_angle[row:row + 1], active=data.active[row:row + 1], device=wiring.device)
    result.bending_force[row] = bend.force[0]
