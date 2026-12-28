"""tgs_transmission_limit as a before term: two geared slide motors held inside length bounds, against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options

XML = '''<mujoco><option timestep=".125" gravity="0 0 0"/>
  <worldbody>
    <body><joint name="x" type="slide"/><geom size=".1" mass="1"/></body>
    <body pos="1 0 0"><joint name="y" type="slide" axis="0 1 0"/><geom size=".1" mass="2"/></body>
  </worldbody>
  <actuator><motor joint="x" gear="2"/><motor joint="y"/></actuator></mujoco>'''
CONSTANTS = dict(lower=np.array([-1 / 4, -1], np.float32), upper=np.array([1 / 4, 1], np.float32),
                 substeps=2, iterations=2)


def inverse_mass(sim, model):
    """M^-1 (nenv, nv, nv) of every environment from the factored mass matrix of the last forward pass."""
    factor = sim.read('qLD', 'qLDiagInv')
    unit = np.broadcast_to(np.eye(model.nv, dtype=np.float32), (len(factor['qLD']), model.nv, model.nv)).copy()
    return solve_m.solve(model, factor['qLD'], factor['qLDiagInv'], unit)


def test_tgs_transmission_limit_term():
    plain = Sim(XML, 2, 'reference')
    termed = Sim(XML, 2, 'reference', options=(Options(terms=(ops.Use('tgs_transmission_limit', **CONSTANTS),)),))
    qpos = np.array([[1 / 10, 0], [-1 / 10, 1 / 2]], np.float32)
    qvel = np.array([[4, 0], [-1, 8]], np.float32)
    for sim in (plain, termed):
        sim.reset(qpos=qpos, qvel=qvel)
        sim.forward()

    state = plain.read('actuator_length', 'actuator_moment', 'qvel')
    model = plain._model.cast(np.float32)
    expected = ops.reference('tgs_transmission_limit')(
        state['actuator_length'], state['actuator_moment'], state['qvel'],
        np.diagonal(inverse_mass(plain, model), axis1=1, axis2=2),
        CONSTANTS['lower'], CONSTANTS['upper'], model.opt.timestep, CONSTANTS['substeps'], CONSTANTS['iterations'])
    plain.write(qvel=expected.qvel[..., -1].copy())
    plain.step()
    termed.step()
    final, wanted = termed.read('qpos', 'qvel'), plain.read('qpos', 'qvel')
    for name in ('qpos', 'qvel'):
        assert_array_equal(final[name], wanted[name], strict=True)
    assert np.any(expected.qvel[..., -1] != qvel)


def test_tgs_transmission_limit_steps_without_a_forward():
    """A fresh Sim and a reset row hold zero lengths and moments; the term takes them from the current positions.

    The step matches the same term on a Sim that runs an explicit forward first, before the first step and after
    resetting environment 0 to a new start. The start lengths are not zero, so a stale zero length would move the
    bound and change the velocity.
    """
    options = (Options(terms=(ops.Use('tgs_transmission_limit', **CONSTANTS),)),)
    qpos = np.array([[1 / 10, 0], [-1 / 10, 1 / 2]], np.float32)
    qvel = np.array([[4, 0], [-1, 8]], np.float32)
    bare = Sim(XML, 2, 'reference', options=options)
    forwarded = Sim(XML, 2, 'reference', options=options)
    for sim in (bare, forwarded):
        sim.reset(qpos=qpos, qvel=qvel)
    stale = bare.read('actuator_length', 'actuator_moment', 'qLDiagInv')
    assert np.all(stale['qLDiagInv'] == 0) and np.all(stale['actuator_length'] == 0)
    assert np.all(stale['actuator_moment'] == 0)
    forwarded.forward()
    bare.step()
    forwarded.step()
    final, wanted = bare.read('qpos', 'qvel'), forwarded.read('qpos', 'qvel')
    for name in ('qpos', 'qvel'):
        assert_allclose(final[name], wanted[name], rtol=1e-6, atol=1e-7)
    restart = dict(qpos=np.array([[-1 / 8, -1 / 2]], np.float32), qvel=np.array([[-4, -8]], np.float32))
    for sim in (bare, forwarded):
        sim.reset([0], **restart)
    forwarded.forward([0])
    bare.step()
    forwarded.step()
    final, wanted = bare.read('qpos', 'qvel'), forwarded.read('qpos', 'qvel')
    for name in ('qpos', 'qvel'):
        assert_allclose(final[name], wanted[name], rtol=1e-6, atol=1e-7)


def test_tgs_transmission_limit_refreshes_only_the_unfactored_rows():
    """The host transmission gives a reset row the lengths and moments a forward gives it; other rows keep theirs."""
    from neuron_sim.solver.wiring import _coordinates

    qpos = np.array([[1 / 10, 0], [-1 / 10, 1 / 2]], np.float32)
    sim = Sim(XML, 2, 'reference')
    sim.reset(qpos=qpos)
    sim.forward()
    wanted = sim.read('actuator_length', 'actuator_moment')
    sim.reset([1], qpos=qpos[1:])
    model = sim._model.cast(np.float32)
    rows = _coordinates.unfactored_rows(model, sim.read('qLDiagInv')['qLDiagInv'])
    assert_array_equal(rows, [1])
    length, moment = _coordinates.host_transmission(sim, rows, np.dtype(np.float32), 'tgs_transmission_limit')
    assert length.dtype == np.float32 and moment.dtype == np.float32
    assert_allclose(length, wanted['actuator_length'][1:], rtol=1e-6, atol=1e-7)
    assert_allclose(moment, wanted['actuator_moment'][1:], rtol=1e-6, atol=1e-7)


@pytest.mark.simulator
def test_tgs_transmission_limit_on_simulator():
    """On the simulator the before term tgs_transmission_limit launches its kernel (built at least once per run,
    never its NumPy reference); on cpu the reverse. After two steps qpos and qvel are the cpu Sim's within 16
    float32 eps of 1 + |value|, the bound of its kernel tests, and the steps moved qvel by more than that bound."""
    from tests.solver.wiring._tgs_device import check_device

    check_device(XML, [Options(terms=(ops.Use('tgs_transmission_limit', **CONSTANTS),))], ['tgs_transmission_limit'],
                 qpos=[[1 / 10, 0], [-1 / 10, 1 / 2]], qvel=[[4, 0], [-1, 8]])
