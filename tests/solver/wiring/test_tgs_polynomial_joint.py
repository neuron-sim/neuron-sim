"""tgs_polynomial_joint as a before term: two slides coupled by a joint equality, against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options

XML = '''<mujoco><option timestep=".125" gravity="0 0 0"/>
  <worldbody>
    <body><joint name="a" type="slide"/><geom size=".1" mass="1"/></body>
    <body pos="1 0 0"><joint name="b" type="slide"/><geom size=".1" mass="2"/></body>
  </worldbody>
  <equality><joint joint1="a" joint2="b" polycoef="0 2 .5 0 0"/></equality></mujoco>'''
CONSTANTS = dict(substeps=2, iterations=3)


def inverse_mass(sim, model):
    """M^-1 (nenv, nv, nv) of every environment from the factored mass matrix of the last forward pass."""
    factor = sim.read('qLD', 'qLDiagInv')
    unit = np.broadcast_to(np.eye(model.nv, dtype=np.float32), (len(factor['qLD']), model.nv, model.nv)).copy()
    return solve_m.solve(model, factor['qLD'], factor['qLDiagInv'], unit)


def test_tgs_polynomial_joint_term():
    plain = Sim(XML, 2, 'reference')
    termed = Sim(XML, 2, 'reference', options=(Options(terms=(ops.Use('tgs_polynomial_joint', **CONSTANTS),)),))
    qpos = np.array([[1 / 4, 0], [0, 1 / 2]], np.float32)
    qvel = np.array([[0, 1], [1, -1]], np.float32)
    for sim in (plain, termed):
        sim.reset(qpos=qpos, qvel=qvel)
        sim.forward()

    model = plain._model.cast(np.float32)
    expected = ops.reference('tgs_polynomial_joint')(
        qpos, qvel, np.diagonal(inverse_mass(plain, model), axis1=1, axis2=2), np.array([[0, 1]]),
        model.eq_data[:, :5], model.opt.timestep, CONSTANTS['substeps'], CONSTANTS['iterations'],
        eq_active=plain.read('eq_active')['eq_active'], qpos0=model.qpos0)
    plain.write(qvel=expected.qvel[..., -1].copy())
    plain.step()
    termed.step()
    final, wanted = termed.read('qpos', 'qvel'), plain.read('qpos', 'qvel')
    for name in ('qpos', 'qvel'):
        assert_array_equal(final[name], wanted[name], strict=True)
    assert np.any(expected.qvel[..., -1] != qvel)


@pytest.mark.simulator
def test_tgs_polynomial_joint_on_simulator():
    """On the simulator the before term tgs_polynomial_joint launches its kernel (built at least once per run, never
    its NumPy reference); on cpu the reverse. After two steps qpos and qvel are the cpu Sim's within 16 float32 eps
    of 1 + |value|, the bound of its kernel tests, and the steps moved qvel by more than that bound."""
    from tests.solver.wiring._tgs_device import check_device

    check_device(XML, [Options(terms=(ops.Use('tgs_polynomial_joint', **CONSTANTS),))], ['tgs_polynomial_joint'],
                 qpos=[[1 / 4, 0], [0, 1 / 2]], qvel=[[0, 1], [1, -1]])
