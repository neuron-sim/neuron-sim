"""Thermally expanding woven membrane in the cloth step: ``Options(membrane='thermal_metric')``.

The membrane force, measured against a rest shape that expands with the face temperature, replaces the
SVK force. The temperature is the step's ``cloth_temperature`` field (give its initial value in
``Options(fields=...)``; a thermal term or ``sim.solver('cloth').write`` changes it). Parameters
``reference_temperature``, ``alpha_warp``, ``alpha_weft``, ``warp``, ``weft`` and ``shear`` (scalars or
arrays in material face order).
"""

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue

REQUIRED = ('reference_temperature', 'alpha_warp', 'alpha_weft', 'warp', 'weft', 'shear')
ACCEPTED = ()


def step(mesh, wiring, data, result, fields, row):
    count, order = data.count[row], data.face_id[row]
    values = {key: _glue.by_face(value, order, mesh.nface)
              for key, value in wiring.parameters_of('cloth_thermal_metric').items()}
    membrane = ops.run(
        'cloth_thermal_metric', _glue.face_uv(mesh, wiring.uv, order), data.position[row:row + 1, :count],
        data.faces[row], fields['cloth_temperature'][row:row + 1, :count], **values, device=wiring.device)
    result.triangle_force[row] = membrane.face_force[0]
