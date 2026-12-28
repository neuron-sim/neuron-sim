"""tgs_joint_loss with Options(method="tgs", joint_loss=True): the step against the operator on a slide joint."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options
from neuron_sim.solver.tgs.tgs_contact_joint.reference import tgs_contact_joint
from tests.solver.wiring.test_tgs_active_rows import SETTINGS, check_commit, committed, entry, stepped

SLIDE = '''<mujoco><option timestep=".125" gravity="0 0 0"/>
  <worldbody><body pos="0 0 1"><joint type="slide" axis="1 0 0" frictionloss="2"/><geom size=".1" mass="1"/></body>
  </worldbody></mujoco>'''
QPOS = np.array([[0.]])
QVEL = np.array([[1.]])


def test_tgs_joint_loss_slide():
    sim = stepped(Options(method='tgs', joint_loss=True, **SETTINGS), SLIDE, QPOS, QVEL)
    state, args = entry(SLIDE, QPOS, QVEL)
    accumulated = np.zeros((1, 1))

    def insert(linear, angular, position, xquat, impulse, duration, sweep):
        if not sweep:
            accumulated[...] = 0
        trace = ops.reference('tgs_joint_loss')(
            position, xquat, linear, angular, args['inv_mass'], args['inv_inertia'], np.array([[[0, 1]]]),
            np.array([[[1., 0, 0]]]), np.zeros((1, 1), bool), np.full((1, 1), 2.), np.ones((1, 1), bool), duration,
            1, 1, accumulated=accumulated)
        linear[...], angular[...] = trace.linear[:, :, -1], trace.angular[:, :, -1]
        accumulated[...] = trace.impulse[:, :, -1]
        assert np.all(np.abs(accumulated) <= 2 * duration * (1 + 1e-12))

    trace = tgs_contact_joint(**args, inserts=(('sweep', insert),))
    qpos, qvel = committed(state, trace)
    check_commit(sim, qpos, qvel)
    assert 0 < qvel[0, 0] < QVEL[0, 0]


def test_tgs_joint_loss_refusals():
    with pytest.raises(NotImplementedError, match='slide limits'):
        Sim(SLIDE, 1, 'reference', np.float64, options=(Options(method='tgs', **SETTINGS),)).step()
    with pytest.raises(ValueError, match='method="tgs"'):
        Options(joint_loss=True)
    hinge = SLIDE.replace('type="slide"', 'type="hinge"')
    with pytest.raises(NotImplementedError):
        Sim(hinge, 1, 'reference', options=(Options(method='tgs', joint_loss=True),))


@pytest.mark.simulator
def test_tgs_joint_loss_on_simulator():
    """On the simulator the joint_loss insert launches the tgs_joint_loss kernel (built at least once, its NumPy
    reference never called); on cpu the reverse. Each sweep after the first starts from the impulse of the
    substep's earlier sweeps on both devices: with three sweeps a slipping joint loses exactly the substep's
    budget per substep (a zero start would remove it once per sweep), and after two steps qpos and qvel are the
    cpu Sim's within 16 float32 eps of 1 + |value|, the bound of the kernel tests."""
    from tests.solver.wiring._tgs_device import check_device

    qpos, qvel = np.zeros((3, 1)), np.array([[1.], [-.0625], [-2.]])
    check_device(SLIDE, [Options(method='tgs', joint_loss=True, **SETTINGS)], ['tgs_joint_loss'], qpos=qpos,
                 qvel=qvel)
    sim = Sim(SLIDE, 3, 'sim', np.float32, options=(Options(method='tgs', joint_loss=True, **SETTINGS),))
    sim.reset(qpos=qpos.astype(np.float32), qvel=qvel.astype(np.float32))
    sim.step(2)
    # budget per step: frictionloss 2 times the timestep .125 (four substeps of .0625 in two steps)
    np.testing.assert_allclose(sim.read('qvel')['qvel'], [[.5], [0], [-1.5]], rtol=0, atol=1e-6)
