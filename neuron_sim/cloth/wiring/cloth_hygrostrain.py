"""Moisture-swollen woven membrane in the cloth step: ``Options(membrane='hygrostrain')``.

The orthotropic membrane force, measured against a rest shape that swells with the face moisture,
replaces the SVK force. The moisture of a face is its water mass (the step's ``cloth_face_water`` field,
zero by default; a moisture term or ``sim.solver('cloth').write`` changes it) over its dry mass.
Parameters ``dry_mass``, ``alpha_warp``, ``alpha_weft``, ``warp``, ``weft`` and ``shear``: one value or
one per material face.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue

REQUIRED = ('dry_mass', 'alpha_warp', 'alpha_weft', 'warp', 'weft', 'shear')
ACCEPTED = ()


def moisture(mesh, wiring, fields, row, order, name):
    """Dry-basis moisture (1, F) of one row's face slots: ``cloth_face_water`` over the dry face mass."""
    water = fields['cloth_face_water'][row:row + 1]
    dry = _glue.by_face(wiring.parameters_of(name)['dry_mass'], order, mesh.nface)
    return water / np.asarray(dry, water.dtype)


def step(mesh, wiring, data, result, fields, row):
    count, order = data.count[row], data.face_id[row]
    values = {key: _glue.by_face(value, order, mesh.nface)
              for key, value in wiring.parameters_of('cloth_hygrostrain').items() if key != 'dry_mass'}
    membrane = ops.run(
        'cloth_hygrostrain', _glue.face_uv(mesh, wiring.uv, order), data.position[row:row + 1, :count], data.faces[row],
        moisture(mesh, wiring, fields, row, order, 'cloth_hygrostrain'), **values, device=wiring.device)
    result.triangle_force[row] = membrane.face_force[0]
