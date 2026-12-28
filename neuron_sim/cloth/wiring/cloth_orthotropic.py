"""Woven membrane in the cloth step: ``Options(membrane='orthotropic')`` replaces the SVK membrane force.

Parameters ``warp``, ``weft`` and ``shear`` (``Options(parameters={'cloth_orthotropic': {...}})``) are scalars
or arrays in material face order. The operator runs on the Sim's device (``Config.device``): on ``"cpu"`` its
NumPy reference, on ``"simulator"`` its kernel (a membrane variant runs in the wired host step, which trainium
refuses). ``membrane='tension_field'`` (``cloth_tension_field``) runs the same operator with ``tension_field=True``:
its kernel relaxes the stress with the ``cloth_tension_field`` emitter before the forces.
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
    membrane = ops.run('cloth_orthotropic', *arguments, device=wiring.device, **switches)
    result.triangle_force[row] = membrane.force[0]
