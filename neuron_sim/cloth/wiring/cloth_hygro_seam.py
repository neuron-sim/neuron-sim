"""Moisture-swollen membrane with moisture-driven bending at shared edges in the cloth step:
``Options(membrane='hygro_seam')``.

The swollen orthotropic membrane force replaces the SVK force (as ``membrane='hygrostrain'``, with the
moisture ``cloth_face_water`` over ``dry_mass``); each listed seam edge adds a bending spring whose
natural angle follows the different swelling of its two faces, as external node force. Parameters
``dry_mass``, ``alpha_warp``, ``alpha_weft``, ``warp``, ``weft``, ``shear`` (one value or one per material
face), ``seams`` ((S, 4) rows: the two material vertices of the shared edge, then the two material
faces; each vertex must have one live node slot), ``coupling`` and ``stiffness`` (one value or one per
seam row) and optionally ``rest_angle`` and ``released`` (per seam row).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.seams.cloth_hygro_seam.static import edge_frames
from neuron_sim.cloth.wiring import _glue
from neuron_sim.cloth.wiring.cloth_hygrostrain import moisture

REQUIRED = ('dry_mass', 'alpha_warp', 'alpha_weft', 'warp', 'weft', 'shear', 'seams', 'coupling', 'stiffness')
ACCEPTED = ('rest_angle', 'released')
FACE = ('alpha_warp', 'alpha_weft', 'warp', 'weft', 'shear')


def seam_rows(seams, node_id_row, count, face_id_row):
    """The material seam rows (S, 4) in one row's node and face slots."""
    from neuron_sim.errors import OptionsError

    seams = np.asarray(seams)
    if seams.ndim != 2 or seams.shape[1] != 4:
        raise OptionsError('cloth Options.parameters: seams of cloth_hygro_seam: expected (S, 4) rows (a, b, left, '
                           'right)')
    return np.concatenate((_glue.node_slots(node_id_row, count, seams[:, :2], 'seams'),
                           _glue.face_slots(face_id_row, seams[:, 2:])), axis=1)


def step(mesh, wiring, data, result, fields, row):
    count, order = data.count[row], data.face_id[row]
    values = dict(wiring.parameters_of('cloth_hygro_seam'))
    face = {key: _glue.by_face(values.pop(key), order, mesh.nface) for key in FACE}
    seams = seam_rows(values.pop('seams'), data.node_id[row], count, order)
    values.pop('dry_mass')
    hygro = ops.run(
        'cloth_hygro_seam', _glue.face_uv(mesh, wiring.uv, order), data.position[row:row + 1, :count], data.faces[row],
        seams, moisture(mesh, wiring, fields, row, order, 'cloth_hygro_seam'), **face, **values,
        fixed=data.fixed[row:row + 1, :count], device=wiring.device)
    result.triangle_force[row] = hygro.face_force[0]
    nodes, _ = edge_frames(data.faces[row], seams)
    np.add.at(result.external_force[row, :count], nodes, hygro.seam_force[0])
