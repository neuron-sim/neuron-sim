"""pgs_joint_rows as a row-family solve of method="pgs": connect and weld rows of two free boxes in body space."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from tests.solver.pgs.test_pgs_solve import scene
from tests.solver.wiring._kernel_route import routed, within
from tests.solver.wiring.test_pgs_anisotropic import stepped
from tests.solver.wiring.test_pgs_compliant_joint import (BOXES, JOINT_ROWS, JOINTS, QPOS, QVEL, body_rows,
                                                     joint_rows_active)


def test_pgs_joint_rows_rows():
    sim = stepped(Options(method='pgs', pgs_rows=('joint_rows',)), BOXES, QPOS, QVEL, extra=JOINTS)
    state, args, jac, response = body_rows()
    data = state.data
    active = joint_rows_active(data)
    rows = JOINT_ROWS
    jac, response = jac[:, rows], response[:, rows]
    target = np.einsum('erv,ev->er', data.efc_J[:, rows], data.qvel) + state.dt * data.efc_aref[:, rows]
    shape = active.shape
    result = ops.reference('pgs_joint_rows')(args['cvel'], jac, response, target, np.full(shape, -np.inf),
                                             np.full(shape, np.inf), active, np.zeros(shape), np.zeros(shape, bool),
                                             np.arange(shape[1]), args['iterations'])
    expected = np.einsum('erv,er->ev', data.efc_J[:, rows], result.impulse) / state.dt
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected, rtol=1e-9, atol=1e-9)
    history = sim.solver('solver').read('pgs_valid', 'pgs_impulse')
    assert_array_equal(history['pgs_valid'], active)
    assert_allclose(history['pgs_impulse'], result.impulse, rtol=1e-9, atol=1e-12)


@pytest.mark.simulator
def test_pgs_joint_rows_rows_on_simulator():
    """On the simulator the row-family hook builds and launches the pgs_joint_rows kernel and never runs its NumPy
    reference; on cpu it runs the reference and builds no kernel. Each launch's impulse is the reference's on the
    same ports within 16 float32 eps of 1 + |value| (the bound of tests/solver/pgs/test_pgs_joint_rows.py::_check),
    and the stepped state agrees with the cpu Sim."""
    def compare(build_keywords, ports, outputs):
        values = {name: ports[name].astype(bool) if name in ('efc_active', 'initial_valid') else ports[name]
                  for name in ports}
        expected = ops.reference('pgs_joint_rows')(**values, order=build_keywords['order'],
                                                   iterations=build_keywords['iterations'])
        within('impulse', outputs['impulse'], expected.impulse)
        return expected.impulse

    routed('pgs_joint_rows', None, scene(BOXES, JOINTS)[0], QPOS, QVEL,
           Options(method='pgs', pgs_rows=('joint_rows',)), compare)
