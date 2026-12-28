"""Woven membrane in the cloth step: ``Options(membrane='orthotropic')`` replaces the SVK membrane force.

Parameters ``warp``, ``weft`` and ``shear`` (``Options(parameters={'cloth_orthotropic': {...}})``) are scalars
or arrays in material face order. The operator runs on the Sim's device (``Config.device``): on ``"cpu"`` its
NumPy reference, on ``"simulator"`` its kernel. ``membrane='tension_field'`` (``cloth_tension_field``) runs the
reference on every device: no kernel returns the orthotropic stress that the tension-field kernel takes.
"""

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue

REQUIRED = ('warp', 'weft', 'shear')
ACCEPTED = ()


def step(mesh, wiring, data, result, fields, row, *, name='cloth_orthotropic', **switches):
    count, order = data.count[row], data.face_id[row]
    values = wiring.parameters_of(name)
    arguments = (_glue.face_uv(mesh, wiring.uv, order), data.position[row:row + 1, :count], data.faces[row],
                 *(_glue.by_id(values[key], order, mesh.nface) for key in REQUIRED))
    if switches:
        # membrane='tension_field': the kernel of cloth_orthotropic has no tension-field mode and the kernel of
        # cloth_tension_field takes the orthotropic stress as an input, which no kernel returns; the NumPy
        # reference runs on every device
        membrane = ops.reference('cloth_orthotropic')(*arguments, **switches)
    else:
        membrane = ops.run('cloth_orthotropic', *arguments, device=wiring.device)
    result.triangle_force[row] = membrane.force[0]
