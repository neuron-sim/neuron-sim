"""pgs_clutch inserted into the PGS solve with Options(clutches=...): the stepped force and clutch state against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Clutches, Options
from tests.solver.pgs.test_pgs_solve import BALL, FLOOR, MIXED, scene
from tests.solver.wiring._kernel_route import routed, within
from tests.solver.wiring.test_pgs_anisotropic import stepped
from tests.solver.wiring.test_pgs_coupled_sweep import mixed_inputs

POSITION = np.array([[-.5, .25]])
SPEED = np.array([[-1., 1.5]])


def after_mixed(qpos=POSITION, qvel=SPEED):
    """The PGS solve's state, mixed arguments, generalized mixed impulse and the velocity after the mixed scan."""
    state, args = mixed_inputs(MIXED, '', qpos, qvel)
    result = ops.reference('pgs_mixed_history')(**args)
    taken = np.einsum('erv,er->ev', args['efc_J'], result.impulse)
    data = state.data
    velocity = args['qvel'] + solve_m.solve(state.model, data.qLD, data.qLDiagInv, taken)
    return state, args, taken, velocity


def test_pgs_clutch_after_mixed_rows():
    clutches = Clutches([[0, 1]], ratio=2., torque_limit=3., engagement=.75)
    sim = stepped(Options(method='pgs', clutches=clutches), MIXED, POSITION, SPEED)
    state, args, taken, velocity = after_mixed()
    assert args['efc_active'].any()
    ones = np.ones((1, 1))
    result = ops.reference('pgs_clutch')(
        velocity, np.diagonal(args['inv_mass'], axis1=1, axis2=2).copy(), np.array([[0, 1]]), 2 * ones, 3 * ones,
        .75 * ones, state.dt, np.zeros((1, 1)), np.zeros((1, 1), bool), np.arange(1), args['iterations'])
    assert np.abs(result.impulse).max() > 0
    clutch = np.concatenate((result.impulse, -2 * result.impulse), axis=1)
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], (taken + clutch) / state.dt, rtol=1e-9, atol=1e-9)
    written = sim.solver('solver').read('pgs_clutch_impulse', 'pgs_clutch_connected', 'pgs_clutch_engagement')
    assert_allclose(written['pgs_clutch_impulse'], result.impulse, rtol=1e-9, atol=1e-12)
    assert_array_equal(written['pgs_clutch_connected'], result.connected)
    assert_array_equal(written['pgs_clutch_engagement'], .75 * ones)
    sim.solver('solver').write(pgs_clutch_engagement=np.zeros((1, 1)))
    assert_array_equal(sim.solver('solver').read('pgs_clutch_engagement')['pgs_clutch_engagement'], 0)


def test_pgs_clutch_options_are_checked():
    clutches = Clutches([[0, 1]], 1., 1.)
    with pytest.raises(ValueError, match='needs method="pgs"'):
        Options(clutches=clutches)
    with pytest.raises(ValueError, match='whole PGS solve'):
        Options(method='pgs', pgs_solve='island_step', clutches=clutches)
    with pytest.raises(ValueError, match='two distinct'):
        Clutches([[1, 1]], 1., 1.)
    with pytest.raises(ValueError, match='nonnegative'):
        Clutches([[0, 1]], 1., -1.)
    source, _ = scene(FLOOR + BALL)
    with pytest.raises(ValueError, match='beyond'):
        Sim(source, 1, 'reference', options=(Options(method='pgs', clutches=clutches),))


@pytest.mark.simulator
def test_pgs_clutch_on_simulator():
    """On the simulator the insert hook builds and launches the pgs_clutch kernel and never runs its NumPy
    reference; on cpu it runs the reference and builds no kernel. Over two steps (the second warm started from the
    first's impulse and connection) each launch's impulse is the reference's on the same ports within 16 float32
    eps of 1 + |value| and its connection flags are equal (the checks of tests/solver/pgs/test_pgs_clutch.py::
    _check), and the stepped state agrees with the cpu Sim."""
    def compare(build_keywords, ports, outputs):
        expected = ops.reference('pgs_clutch')(
            ports['qvel'], ports['inv_inertia'], build_keywords['shaft_id'], ports['ratio'], ports['torque_limit'],
            ports['engagement'], ports['dt'][0], ports['initial_impulse'], ports['initial_valid'].astype(bool),
            build_keywords['order'], build_keywords['iterations'])
        within('impulse', outputs['impulse'], expected.impulse)
        assert_array_equal(outputs['connected'], expected.connected)
        return expected.impulse

    clutches = Clutches([[0, 1]], ratio=2., torque_limit=3., engagement=.75)
    routed('pgs_clutch', None, scene(MIXED)[0], POSITION, SPEED, Options(method='pgs', clutches=clutches), compare,
           steps=2)
