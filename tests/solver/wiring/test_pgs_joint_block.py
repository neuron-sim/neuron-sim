"""pgs_joint_block as a row-family solve of method="pgs": one block per connect and weld of two free boxes."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from tests.solver.pgs.test_pgs_solve import scene
from tests.solver.wiring._kernel_route import routed, within
from tests.solver.wiring.test_pgs_anisotropic import stepped
from tests.solver.wiring.test_pgs_compliant_joint import (BOXES, JOINT_ROWS, JOINTS, QPOS, QVEL, body_rows,
                                                     joint_rows_active)


def test_pgs_joint_block_rows():
    sim = stepped(Options(method='pgs', pgs_rows=('joint_block',)), BOXES, QPOS, QVEL, extra=JOINTS)
    state, args, covectors, _ = body_rows()
    data = state.data
    joint_rows_active(data)
    target = np.einsum('erv,ev->er', data.efc_J, data.qvel) + state.dt * data.efc_aref
    body_id = np.array([[[1, 2], [0, 2]]])
    jac = np.zeros((1, 2, 6, 2, 6))
    block_target = np.zeros((1, 2, 6))
    live = np.zeros((1, 2, 6), bool)
    for block, rows in enumerate((range(0, 3), range(3, 9))):
        for slot, row in enumerate(rows):
            jac[:, block, slot] = covectors[:, row, body_id[0, block]]
            block_target[:, block, slot] = target[:, row]
            live[:, block, slot] = True
    result = ops.reference('pgs_joint_block')(args['cvel'], args['inv_mass'], args['inv_inertia'], body_id, jac,
                                              block_target, live, args['iterations'])
    impulse = np.concatenate((result.impulse[:, 0, :3], result.impulse[:, 1]), axis=1)
    expected = np.einsum('erv,er->ev', data.efc_J[:, JOINT_ROWS], impulse) / state.dt
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected, rtol=1e-9, atol=1e-9)


@pytest.mark.simulator
def test_pgs_joint_block_rows_on_simulator():
    """On the simulator the row-family hook builds and launches the pgs_joint_block kernel and never runs its NumPy
    reference; on cpu it runs the reference and builds no kernel. Each launch's impulse is the reference's on the
    same ports within 16 float32 eps of 1 + |value| (the bound of tests/solver/pgs/test_pgs_joint_block.py::_check),
    and the stepped state agrees with the cpu Sim."""
    def compare(build_keywords, ports, outputs):
        expected = ops.reference('pgs_joint_block')(
            *(ports[name] for name in ('cvel', 'inv_mass', 'inv_inertia', 'body_id', 'efc_J', 'target')),
            ports['efc_active'].astype(bool), build_keywords['iterations'])
        within('impulse', outputs['impulse'], expected.impulse)
        return expected.impulse

    routed('pgs_joint_block', None, scene(BOXES, JOINTS)[0], QPOS, QVEL,
           Options(method='pgs', pgs_rows=('joint_block',)), compare)
