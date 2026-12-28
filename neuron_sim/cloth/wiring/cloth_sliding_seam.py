"""Stitches that stick or slide with friction along a rail in the cloth step: ``Options(stitch='sliding')``.

The sliding stitches replace the fixed stitches of the model's seams: those exert no force, their damage
and ``seam_active`` stay as they are and ``point_force`` is zero. Parameters ``rails`` (two lists of
material vertices: the anchor polyline and the rail; each vertex must have one live node slot),
``knots`` (increasing material coordinates per list), ``coordinate`` ((Z, 2) anchor point and neutral
rail location per stitch), ``limits``, ``stiffness``, ``tangent_stiffness``, ``friction`` and optionally
``damping``. Needs the field ``cloth_slip`` (slip per stitch, zero by default), written back each step.
With ``Options(friction_heat=True)`` the sliding stitches also heat ``cloth_temperature``
(cloth_seam_friction_heat).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.seams.cloth_seam_damage.reference import ClothSeamDamage
from neuron_sim.cloth.wiring import _glue

REQUIRED = ('rails', 'knots', 'coordinate', 'limits', 'stiffness', 'tangent_stiffness', 'friction')
ACCEPTED = ('damping',)


def step(mesh, wiring, data, fields, row, position, velocity, damage, active):
    from neuron_sim.errors import OptionsError

    count = data.count[row]
    values = dict(wiring.parameters_of('cloth_sliding_seam'))
    rails = values.pop('rails')
    if len(rails) != 2:
        raise OptionsError('cloth Options.parameters: rails of cloth_sliding_seam: expected the anchor and rail '
                           'vertex lists')
    edges = tuple(_glue.node_slots(data.node_id[row], count, np.asarray(side), 'rails') for side in rails)
    slip = fields['cloth_slip']
    sliding = ops.run(
        'cloth_sliding_seam', position, velocity, edges, **values, slip=slip[row:row + 1],
        fixed=data.fixed[row:row + 1], device=wiring.device)
    slip[row] = sliding.slip[0]
    heat = wiring.variant('friction_heat')
    if heat is not None:
        heat(mesh, wiring, data, fields, row, sliding, edges)
    zero = np.zeros((1, mesh.nseam, 2, 3), position.dtype)
    return ClothSeamDamage(zero, damage[None], np.zeros((1, mesh.nseam), bool), zero.copy(), sliding.node_force)
