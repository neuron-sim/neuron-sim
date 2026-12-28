"""pgs_compliant_joint as a row-family solve of method="pgs": connect and weld rows of two free boxes in body space."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from neuron_sim.types import ConstraintType
from tests.solver.pgs.test_pgs_solve import scene
from tests.solver.wiring._kernel_route import counted, counts, launches, prepared, within
from tests.solver.wiring.test_pgs_anisotropic import free_inputs, stepped

BOXES = '''<body name="a" pos="0 0 1"><freejoint/><geom type="box" size=".1 .1 .1" mass="1"/></body>
           <body name="b" pos=".5 0 1"><freejoint/><geom type="box" size=".1 .2 .1" mass="2"/></body>'''
JOINTS = '<equality><connect body1="a" body2="b" anchor=".25 0 0"/><weld body1="b"/></equality>'
QPOS = np.array([[0, 0, 1, 1, 0, 0, 0, .5, 0, 1.05, 1, 0, 0, 0]])
QVEL = np.array([[.5, 0, -.25, 0, .5, 0, 0, -.5, 0, .25, 0, 0]])
# the three connect rows and six weld rows; the fixed layout reserves contact rows after them for the
# box pair (inactive here: the boxes are apart)
JOINT_ROWS = slice(0, 9)


def joint_rows_active(data):
    """Assert the nine equality rows are active and the reserved contact rows are not; return the former."""
    active = data.efc_active
    assert_array_equal(data.efc_type[:, JOINT_ROWS], ConstraintType.EQUALITY)
    assert active[:, JOINT_ROWS].all() and not active[:, JOINT_ROWS.stop:].any()
    return active[:, JOINT_ROWS]


def body_rows(bodies=BOXES, extra=JOINTS, qpos=QPOS, qvel=QVEL):
    """The free body arguments and the body-space covectors (E,R,B,6) and responses of every assembled row."""
    state, args, linear, angular = free_inputs(bodies, qpos, qvel, extra=extra)
    data, model = state.data, state.model
    covectors = np.zeros((*data.efc_J.shape[:2], model.nbody, 6))
    for body in (1, 2):
        dofs = slice(model.body_dofadr[body], model.body_dofadr[body] + 6)
        transpose = np.concatenate((angular[:, body, dofs], linear[:, body, dofs]), axis=-1)
        covectors[:, :, body] = np.linalg.solve(transpose, data.efc_J[..., dofs].swapaxes(1, 2)).swapaxes(1, 2)
    response = np.empty_like(covectors)
    response[..., :3] = np.einsum('ebij,erbj->erbi', args['inv_inertia'], covectors[..., :3])
    response[..., 3:] = args['inv_mass'][:, None, :, None] * covectors[..., 3:]
    return state, args, covectors, response


def test_pgs_compliant_joint_rows():
    sim = stepped(Options(method='pgs', pgs_rows=('compliant_joint',)), BOXES, QPOS, QVEL, extra=JOINTS)
    state, args, jac, response = body_rows()
    data = state.data
    active = joint_rows_active(data)
    rows = JOINT_ROWS
    jac, response = jac[:, rows], response[:, rows]
    stiffness, damping, impedance = ops.reference('constraint_assemble', 'kbi')(
        state.model, data.efc_solref[:, rows], data.efc_solimp[:, rows], data.efc_pos_imp[:, rows])
    mass = 1 / np.einsum('erbi,erbi->er', jac, response)
    result = ops.reference('pgs_compliant_joint')(args['cvel'], jac, response,
                                                  data.efc_pos[:, rows] - data.efc_margin[:, rows],
                                                  stiffness * impedance * mass, damping * mass, active, state.dt,
                                                  args['iterations'])
    expected = np.einsum('erv,er->ev', data.efc_J[:, rows], result.impulse) / state.dt
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected, rtol=1e-9, atol=1e-9)


@pytest.mark.simulator
def test_pgs_compliant_joint_rows_on_simulator():
    """On the simulator the row-family hook builds and launches the pgs_compliant_joint kernel and never runs its
    NumPy reference; on cpu it runs the reference and builds no kernel. Each launch's impulse is the reference's
    on the same ports within 16 float32 eps of 1 + |value| (the bound of
    tests/solver/pgs/test_pgs_compliant_joint.py::_check), and the stepped state agrees with the cpu Sim."""
    source, _ = scene(BOXES, JOINTS)
    options = Options(method='pgs', pgs_rows=('compliant_joint',))
    final = {}
    for device in ('sim', 'reference'):
        sim = prepared(source, QPOS, QVEL, options, device)
        with counted('pgs_compliant_joint') as (build, numpy), launches() as calls:
            sim.step()
        counts(device, build, numpy)
        assert (len(calls) >= 1) == (device == 'sim')
        for build_keywords, ports, outputs in calls:
            expected = ops.reference('pgs_compliant_joint')(
                *(ports[name] for name in ('cvel', 'efc_J', 'response', 'efc_pos', 'stiffness', 'damping')),
                ports['efc_active'].astype(bool), ports['timestep'], build_keywords['iterations'])
            within('impulse', outputs['impulse'], expected.impulse)
            assert np.any(expected.impulse != 0)
        final[device] = sim.read('qvel', 'qfrc_constraint')
    for name in ('qvel', 'qfrc_constraint'):
        assert_allclose(final['sim'][name], final['reference'][name], rtol=1e-4, atol=1e-5, err_msg=name)
