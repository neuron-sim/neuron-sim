"""noslip_sleep in place of noslip_step with Options(noslip="sleep"): the stepped force against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.primitives.support import reference as support
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.solver.solver import Options, Sleep
from tests.solver.sleep.test_step_sleep_behaviour import PARAMS
from tests.solver.wiring.test_noslip_sweep import ITERATIONS, on_device, solved, stepped

QUIET = np.array([[1 / 4, 0]])


def sleep(dtype=np.float64):
    """Sleep body 0 is model body 1 (asleep), sleep body 1 is model body 2 (awake); one island each."""
    return Sleep(nbody=2, bodies=[1, 2], initial=dict(sleeping=np.array([[True, False]]),
                                                      body_island=np.array([[0, 1]], np.int32),
                                                      quiet_time=QUIET.astype(dtype)),
                 **PARAMS)


def test_noslip_sleep_correction():
    sim = stepped(Options(method='newton', noslip_iterations=ITERATIONS, noslip='sleep', sleep=sleep()))
    model, data, args, _, _, load, valid = solved()
    assert valid.sum() == 2
    pos, bodies, frame = data.contact_pos[0], args['body_id'][0], args['frame']
    point = [support.jac(model, data, pos[None], bodies[:, side])[0] for side in (0, 1)]
    jacobian = np.einsum('ecvi,ecki->eckv', point[1] - point[0], frame[..., 1:3, :])
    jacobian = np.where(valid[..., None, None], jacobian, 0)
    nenv, ncon = valid.shape
    response = solve_m.solve(model, data.qLD, data.qLDiagInv, jacobian.reshape(nenv, 2 * ncon, -1))
    response = response.reshape(jacobian.shape).swapaxes(-1, -2)
    dt = model.opt.timestep
    column = np.array([2, 0, 1])
    seed = np.where(valid[..., None], load[..., 1:3], 0)
    result = ops.reference('noslip_sleep')(
        np.array([[0, 1, -1]], np.int32), np.array([[True, True, False]]), np.array([[True, False, False]]),
        np.array([[1 / 4, 0, 0]]), np.pad((data.qvel + dt * data.qacc).reshape(1, 2, 6), ((0, 0), (0, 1), (0, 0))),
        np.where(valid[..., None], column[bodies][None], 2), valid, np.where(valid, load[..., 0], 0),
        np.where(valid, data.contact_friction[..., 0], 0), np.pad(jacobian, ((0, 0), (0, 0), (0, 0), (0, 6))),
        np.pad(response, ((0, 0), (0, 0), (0, 6), (0, 0))), seed, np.zeros_like(seed), ITERATIONS,
        PARAMS['linear_threshold'])
    assert_array_equal(result.active, [[False, True, False]])
    impulse = np.einsum('eckv,eck->ev', jacobian, result.tangent_impulse - seed)
    impulse[:, :6] = 0
    assert np.abs(impulse[:, 6:]).max() > 0
    expected = data.qfrc_constraint + impulse / dt
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected, rtol=1e-6, atol=1e-8)
    assert_array_equal(sim.solver('solver').read('sleeping')['sleeping'], [[True, False]])


def test_noslip_sleep_options_are_checked():
    with pytest.raises(ValueError, match='Sleep\\(..., bodies=...\\)'):
        Options(method='newton', noslip_iterations=1, noslip='sleep')
    with pytest.raises(ValueError, match='stepped together only'):
        Options(method='newton', noslip_iterations=1, sleep=Sleep(nbody=1, **PARAMS))
    with pytest.raises(ValueError, match='bodies'):
        Options(sleep=Sleep(nbody=1, bodies=[1], **PARAMS))


@pytest.mark.simulator
def test_noslip_sleep_on_simulator():
    on_device('noslip_sleep', Options(method='newton', noslip_iterations=ITERATIONS, noslip='sleep',
                                      sleep=sleep(np.float32)))
