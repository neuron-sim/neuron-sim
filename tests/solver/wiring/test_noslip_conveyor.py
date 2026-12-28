"""noslip_conveyor after the NoSlip pass with Options(conveyor=...): the stepped force and belt state against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from tests.solver.wiring.test_noslip_sweep import ITERATIONS, on_device, solved, stepped
from tests.solver.wiring.test_pgs_anisotropic import generalized

BELT = np.array([[.5, -.25, 0], [0, 0, 0], [0, 0, 0]])


def test_noslip_conveyor_after_noslip_step():
    sim = stepped(Options(method='newton', noslip_iterations=ITERATIONS, conveyor=BELT))
    model, data, args, linear, angular, load, valid = solved(noslip=True)
    assert valid.sum() == 2
    geom = np.where(valid[..., None], data.contact_geom, 0)
    result = ops.reference('noslip_conveyor')(
        args['cvel'], args['inv_mass'], args['inv_inertia'], args['body_id'], args['arm'], args['frame'],
        data.geom_xmat[0][geom], BELT[geom], np.where(valid, load[..., 0], 0),
        np.where(valid, data.contact_friction[..., 0], 0), valid, ITERATIONS)
    assert np.abs(result.target).max() > 0
    force = np.einsum('eck,ecki->eci', result.impulse, args['frame'][..., 1:3, :])
    expected = data.qfrc_constraint + generalized(args, linear, angular, force) / model.opt.timestep
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected, rtol=1e-6, atol=1e-8)
    handle = sim.solver('solver')
    assert_array_equal(handle.read('noslip_conveyor_velocity')['noslip_conveyor_velocity'], BELT[None])
    handle.write(noslip_conveyor_velocity=np.zeros((1, *BELT.shape)))
    assert_array_equal(handle.read('noslip_conveyor_velocity')['noslip_conveyor_velocity'], 0)


@pytest.mark.simulator
def test_noslip_conveyor_on_simulator():
    on_device('noslip_conveyor', Options(method='newton', noslip_iterations=ITERATIONS, conveyor=BELT))
