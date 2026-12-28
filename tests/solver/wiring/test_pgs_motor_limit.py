"""pgs_motor_limit inserted into the PGS solve with Options(motors=...): the stepped force against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Motors, Options
from tests.solver.pgs.test_pgs_solve import FLOOR, MIXED, scene
from tests.solver.wiring._kernel_route import routed, within
from tests.solver.wiring.test_pgs_anisotropic import BOX, stepped
from tests.solver.wiring.test_pgs_clutch import POSITION, SPEED, after_mixed


def test_pgs_motor_limit_after_mixed_rows():
    motors = Motors(axes=[0, 1], target=[1.5, -.5], torque_limit=[2., 1.])
    sim = stepped(Options(method='pgs', motors=motors), MIXED, POSITION, SPEED)
    state, args, taken, velocity = after_mixed()
    data = state.data
    inverse = np.diagonal(args['inv_mass'], axis1=1, axis2=2)
    limits = np.array([[[-1., 1.], [0., 0.]]])
    enabled = np.array([[True, True, True, True, False, False]])
    result = ops.reference('pgs_motor_limit')(
        data.qpos, velocity, inverse, np.array([0, 1]), np.array([[1.5, -.5]]), np.array([[2., 1.]]), limits, enabled,
        state.dt, args['iterations'])
    motor = np.stack((result.impulse[:, [0, 2, 3]].sum(axis=1), result.impulse[:, [1, 4, 5]].sum(axis=1)), axis=1)
    assert np.abs(result.impulse[:, :2]).max() > 0
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], (taken + motor) / state.dt, rtol=1e-9, atol=1e-9)
    written = sim.solver('solver').read('pgs_motor_target', 'pgs_motor_enabled')
    assert_array_equal(written['pgs_motor_target'], [[1.5, -.5]])
    assert_array_equal(written['pgs_motor_enabled'], True)


def test_pgs_motor_limit_options_are_checked():
    motors = Motors([0], 1., 1.)
    with pytest.raises(ValueError, match='needs method="pgs"'):
        Options(motors=motors)
    with pytest.raises(ValueError, match='nonnegative'):
        Motors([0], 1., -1.)
    source, _ = scene(FLOOR + BOX)
    with pytest.raises(ValueError, match='hinge or slide'):
        Sim(source, 1, 'reference', options=(Options(method='pgs', motors=motors),))


@pytest.mark.simulator
def test_pgs_motor_limit_on_simulator():
    """On the simulator the insert hook builds and launches the pgs_motor_limit kernel and never runs its NumPy
    reference; on cpu it runs the reference and builds no kernel. Each launch's impulse (motors, then the stops
    of the limited joint) is the reference's on the same ports within 16 float32 eps of 1 + |value| (the bound of
    tests/solver/pgs/test_pgs_motor_limit.py::_check), and the stepped state agrees with the cpu Sim."""
    def compare(build_keywords, ports, outputs):
        expected = ops.reference('pgs_motor_limit')(
            ports['qpos'], ports['qvel'], ports['inv_inertia'], np.array(build_keywords['motor_axis']),
            ports['target'], ports['torque_limit'], ports['limits'], ports['enabled'].astype(bool), ports['dt'][0],
            build_keywords['iterations'])
        within('impulse', outputs['impulse'], expected.impulse)
        return expected.impulse

    motors = Motors(axes=[0, 1], target=[1.5, -.5], torque_limit=[2., 1.])
    routed('pgs_motor_limit', None, scene(MIXED)[0], POSITION, SPEED, Options(method='pgs', motors=motors), compare)
