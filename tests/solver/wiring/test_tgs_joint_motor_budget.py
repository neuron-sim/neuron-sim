"""tgs_joint_motor_budget as a before term: a slide and a hinge drive, against the operator on the same state."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options

XML = '''<mujoco><option timestep=".125" gravity="0 0 0"/>
  <worldbody>
    <body><joint type="slide" range="-.5 .5"/><geom size=".1" mass="1"/></body>
    <body pos="1 0 0"><joint type="hinge" axis="0 0 1"/><geom type="box" size=".1 .2 .3" mass="2"/></body>
  </worldbody></mujoco>'''
MOTORS = dict(joints=np.array([0, 1]), target_pos=np.array([1 / 4, 0], np.float32),
              target_speed=np.array([0, 1], np.float32), kp=np.array([4, 0], np.float32),
              kd=np.array([1, 0], np.float32), max_force=np.array([10, 1], np.float32), substeps=2, iterations=2)


def inverse_mass(sim, model):
    """M^-1 (nenv, nv, nv) of every environment from the factored mass matrix of the last forward pass."""
    factor = sim.read('qLD', 'qLDiagInv')
    unit = np.broadcast_to(np.eye(model.nv, dtype=np.float32), (len(factor['qLD']), model.nv, model.nv)).copy()
    return solve_m.solve(model, factor['qLD'], factor['qLDiagInv'], unit)


def test_tgs_joint_motor_budget_term():
    plain = Sim(XML, 2, 'reference')
    termed = Sim(XML, 2, 'reference', options=(Options(terms=(ops.Use('tgs_joint_motor_budget', **MOTORS),)),))
    qpos = np.array([[0, 0], [1 / 2, 1]], np.float32)
    qvel = np.array([[1, 0], [-1, 2]], np.float32)
    for sim in (plain, termed):
        sim.reset(qpos=qpos, qvel=qvel)
        sim.forward()

    model = plain._model.cast(np.float32)
    limits = np.array([[-.5, .5], [-np.inf, np.inf]], np.float32)
    expected = ops.reference('tgs_joint_motor_budget')(
        qpos, qvel, inverse_mass(plain, model), np.eye(2, dtype=np.float32), MOTORS['target_pos'],
        MOTORS['target_speed'], MOTORS['kp'], MOTORS['kd'], MOTORS['max_force'], limits, model.opt.timestep,
        MOTORS['substeps'], MOTORS['iterations'])
    plain.write(qvel=expected.qvel)
    plain.step()
    termed.step()
    final, wanted = termed.read('qpos', 'qvel'), plain.read('qpos', 'qvel')
    for name in ('qpos', 'qvel'):
        assert_array_equal(final[name], wanted[name], strict=True)
    assert np.any(expected.qvel != qvel)


def test_tgs_joint_motor_budget_steps_without_a_forward():
    """A fresh Sim and a partly reset batch hold no mass factor; the term factors those rows from their positions.

    The step matches the same term on a Sim that runs an explicit forward first, before the first step and
    after resetting environment 0.
    """
    options = (Options(terms=(ops.Use('tgs_joint_motor_budget', **MOTORS),)),)
    qpos = np.array([[0, 0], [1 / 2, 1]], np.float32)
    qvel = np.array([[1, 0], [-1, 2]], np.float32)
    bare = Sim(XML, 2, 'reference', options=options)
    forwarded = Sim(XML, 2, 'reference', options=options)
    for sim in (bare, forwarded):
        sim.reset(qpos=qpos, qvel=qvel)
    assert np.all(bare.read('qLDiagInv')['qLDiagInv'] == 0)
    forwarded.forward()
    bare.step()
    forwarded.step()
    final, wanted = bare.read('qpos', 'qvel'), forwarded.read('qpos', 'qvel')
    for name in ('qpos', 'qvel'):
        assert_allclose(final[name], wanted[name], rtol=1e-6, atol=1e-7)
    for sim in (bare, forwarded):
        sim.reset([0])
    forwarded.forward([0])
    bare.step()
    forwarded.step()
    final, wanted = bare.read('qpos', 'qvel'), forwarded.read('qpos', 'qvel')
    for name in ('qpos', 'qvel'):
        assert_allclose(final[name], wanted[name], rtol=1e-6, atol=1e-7)


def test_tgs_joint_motor_budget_names_a_broken_factor():
    """A non-finite factor in one environment is refused naming that environment."""
    from neuron_sim.solver.wiring import _coordinates

    sim = Sim(XML, 2, 'reference')
    sim.forward()
    factor = sim.read('qLD', 'qLDiagInv')
    broken = factor['qLDiagInv'].copy()
    broken[1, 0] = np.nan
    model = sim._model.cast(np.float32)
    with pytest.raises(ValueError, match=r'environments \[1\]'):
        _coordinates.inverse_mass(model, factor['qLD'], broken, [0, 1], 'tgs_joint_motor_budget', sim)


@pytest.mark.simulator
def test_tgs_joint_motor_budget_on_simulator():
    """On the simulator the before term tgs_joint_motor_budget, which has no array-level entry (built and launched
    port by port), launches its kernel (built at least once per run, never its NumPy reference); on cpu the reverse.
    After two steps qpos and qvel are the cpu Sim's within 16 float32 eps of 1 + |value|, the bound of its kernel
    tests, and the steps moved qvel by more than that bound."""
    from neuron_sim.solver.wiring import tgs_joint_motor_budget
    from tests.solver.wiring._tgs_device import check_device

    check_device(XML, [Options(terms=(ops.Use('tgs_joint_motor_budget', **MOTORS),))], ['tgs_joint_motor_budget'],
                 nenv=2, clear=(tgs_joint_motor_budget._kernel,))
