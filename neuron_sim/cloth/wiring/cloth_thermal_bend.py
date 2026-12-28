"""Bending driven by a top-to-bottom temperature difference in the cloth step: ``Options(bending='thermal')``.

Replaces the crease hinge force; the crease history (``rest_angle``) still advances and the thermal bend
is added to the updated rest angle. The top temperature is the step's ``cloth_temperature`` field, the
bottom one ``cloth_temperature_back`` (equal to the top by default); give their initial values in
``Options(fields=...)``. Parameters ``thickness``, ``alpha_warp``, ``alpha_weft`` and ``stiffness``: one
value or one per material hinge. Warp/weft coordinates are taken per node slot, so ``Options(uv=...)``
must give one coordinate per node.
"""

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue

REQUIRED = ('thickness', 'alpha_warp', 'alpha_weft', 'stiffness')
ACCEPTED = ()


def step(mesh, wiring, data, result, fields, row):
    count, order = data.count[row], data.hinge_id[row]
    values = {key: _glue.by_id(value, order, mesh.nhinge)
              for key, value in wiring.parameters_of('cloth_thermal_bend').items()}
    live = (slice(row, row + 1), slice(None, count))
    bend = ops.run(
        'cloth_thermal_bend',
        _glue.node_uv(mesh, wiring.uv, data.node_id[row], count, data.faces[row], data.face_id[row]),
        data.position[live], data.hinges[row], fields['cloth_temperature'][live],
        fields['cloth_temperature_back'][live], values['thickness'], values['alpha_warp'], values['alpha_weft'],
        rest_angle=result.rest_angle[row:row + 1], stiffness=values['stiffness'], active=data.active[row:row + 1],
        device=wiring.device)
    result.bending_force[row] = bend.force[0]
