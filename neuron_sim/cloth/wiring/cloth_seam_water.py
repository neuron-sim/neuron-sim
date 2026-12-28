"""Water flow across breakable stitches between two sheets, with the wet swelling loads: a cloth term
that runs before each step.

Constants ``pairs`` ((S, 2) material vertices joined by a stitch; each vertex must have one live node
slot), ``density`` (dry mass per warp/weft area: one value or one per material face), ``capacity`` (nodal
water capacity: one value or one per material vertex), ``conductance`` (one value or one per stitch),
``damage_rate`` (overload damage per unit time: one value or one per stitch; a stitch whose damage reaches
one fails and no longer passes water) and the swelling membrane ``alpha_warp``, ``alpha_weft``, ``warp``,
``weft``, ``shear`` (one value or one per material face). Needs ``Options(uv=...)``, the fields
``cloth_water`` (nodal water mass, zero by default) and ``cloth_stitch_damage`` (one value per stitch, zero
by default). Writes the new water and stitch damage, and adds the swelling node force to
``cloth_applied_force``; that force comes on top of the step's membrane force.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue

FACE = ('density', 'alpha_warp', 'alpha_weft', 'warp', 'weft', 'shear')


def run(sim, count, node_id, face_id, faces, position, fixed, water, damage, total, pairs, density, capacity,
        conductance, damage_rate, alpha_warp, alpha_weft, warp, weft, shear):
    model, _ = _glue.cloth(sim)
    dt = _glue.timestep(sim)
    water, damage = np.array(water), np.array(damage)
    values = dict(density=density, alpha_warp=alpha_warp, alpha_weft=alpha_weft, warp=warp, weft=weft, shear=shear)
    for row in range(len(count)):
        live, order = count[row], face_id[row]
        face = {key: _glue.by_face(values[key], order, model.nface) for key in FACE}
        result = ops.run(
            'cloth_seam_water', _glue.face_uv(model, _glue.uv(sim), order), position[row:row + 1, :live], faces[row],
            _glue.node_slots(node_id[row], live, pairs, 'pairs', 'terms'), face['density'],
            _glue.by_node(capacity, node_id[row], live, len(model.reference)), water[row:row + 1, :live], conductance,
            dt, face['alpha_warp'], face['alpha_weft'], face['warp'], face['weft'], face['shear'],
            damage=damage[row:row + 1], damage_rate=damage_rate, fixed=fixed[row:row + 1, :live], device=sim._device)
        water[row, :live] = result.water[0]
        damage[row] = result.damage[0]
        total = _glue.add_force(total, row, live, result.node_force)
    return {'water': water, 'damage': damage, 'total': total}
