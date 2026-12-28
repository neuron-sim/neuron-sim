"""Cohesive stitch damage driven jointly by opening, slip and folding in the cloth step:
``Options(stitch='mixed')``.

Replaces the stitch damage advance: each side of a seam is framed by its stitched face edge and the
third corner of that face, and the stitch joins the midpoints of the two edges. ``seam_damage`` is the
damage history and a stitch whose damage reaches 1 is released (``seam_active``). ``point_force`` holds
the cohesive traction on each side. Parameters ``stiffness`` and ``onset`` ((3,) for opening, slip and
bend, or (S, 3) in material seam order), ``failure`` (one value or one per material seam, above 1) and
optionally ``target_angle``.
"""

from neuron_sim import ops
from neuron_sim.cloth.seams.cloth_seam_damage.reference import ClothSeamDamage
from neuron_sim.cloth.wiring import _glue

REQUIRED = ('stiffness', 'onset', 'failure')
ACCEPTED = ('target_angle',)
_RANK = {'stiffness': 1, 'onset': 1}


def step(mesh, wiring, data, fields, row, position, velocity, damage, active):
    order = data.seam_id[row]
    values = {key: _glue.by_face(value, order, mesh.nseam, _RANK.get(key, 0))
              for key, value in wiring.parameters_of('cloth_mixed_seam_damage').items()}
    mixed = ops.run(
        'cloth_mixed_seam_damage', position, _glue.seam_frames(mesh, data.faces[row], data.face_id[row], order), 0.,
        **values, damage=damage, active=active, device=wiring.device)
    return ClothSeamDamage(mixed.force, mixed.damage, mixed.failed, mixed.force, mixed.node_force)
