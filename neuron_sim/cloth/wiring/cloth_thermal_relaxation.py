"""Temperature-dependent viscoelastic membrane in the cloth step: ``Options(membrane='thermal_relaxation')``.

The generalized Maxwell membrane force replaces the SVK force; its relaxation clock runs faster when the
step's ``cloth_temperature`` is above the reference temperature. The viscous strain of each branch is the
step's ``cloth_relaxation_history`` field (face slots, branch, 3; zero by default), read and written back
every step. Parameters ``reference_temperature`` (scalar or (F,)), ``stiffness`` (one value, (3,) or (F, 3)),
``branch_stiffness`` ((B, 3) or (F, B, 3)), ``reference_time`` and ``shift_rate`` (broadcast to (B, 3), or
(F, B, 3)); arrays with a leading face axis are in material face order. The timestep is the advance's.
"""

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue

REQUIRED = ('reference_temperature', 'stiffness', 'branch_stiffness', 'reference_time', 'shift_rate')
ACCEPTED = ()
RANK = {'reference_temperature': 0, 'stiffness': 1, 'branch_stiffness': 2, 'reference_time': 2, 'shift_rate': 2}
HISTORY = 'cloth_relaxation_history'


def step(mesh, wiring, data, result, fields, row):
    count, order = data.count[row], data.face_id[row]
    values = {key: _glue.by_face(value, order, mesh.nface, RANK[key])
              for key, value in wiring.parameters_of('cloth_thermal_relaxation').items()}
    membrane = ops.run(
        'cloth_thermal_relaxation', _glue.face_uv(mesh, wiring.uv, order), data.position[row:row + 1, :count],
        data.faces[row], fields['cloth_temperature'][row:row + 1, :count], **values, dt=_glue.timestep(wiring.timestep),
        history=fields[HISTORY][row:row + 1], device=wiring.device)
    result.triangle_force[row] = membrane.face_force[0]
    fields[HISTORY][row] = membrane.history[0]
