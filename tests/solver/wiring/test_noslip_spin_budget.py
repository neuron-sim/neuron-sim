"""noslip_spin_budget in place of noslip_step with Options(noslip="spin_budget"): the stepped force against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from tests.solver.wiring.test_noslip_restart import XML
from tests.solver.wiring.test_noslip_sweep import ITERATIONS, QPOS, on_device, solved, stepped, torque_impulse
from tests.solver.wiring.test_pgs_anisotropic import generalized

SPIN = XML.replace('mass="1"', 'mass="1" condim="4" friction="1 .5 .05"')
# The correction shares only what the main solve leaves of each friction budget, so the contacts must stick:
# slow spins about the normal and a slight slip (the sliding QVEL of noslip_sweep saturates both cones).
STICKING = np.array([[.01, 0, 0, 0, 0, .5, 0, .01, 0, 0, 0, -.25]])


def test_noslip_spin_budget_correction():
    sim = stepped(Options(method='newton', noslip_iterations=ITERATIONS, noslip='spin_budget'), SPIN, QPOS,
                  STICKING)
    model, data, args, linear, angular, load, valid = solved(SPIN, QPOS, STICKING)
    assert valid.sum() == 2 and (data.contact_dim[valid] == 4).all()
    friction = np.where(valid[..., None], data.contact_friction[..., :3], 0)
    impulse, _, _ = ops.reference('noslip_spin_budget')(
        args['cvel'], args['inv_mass'], args['inv_inertia'], args['body_id'], args['frame'], args['arm'],
        np.where(valid, load[..., 0], 0), friction, np.where(friction > 0, load[..., 1:4], 0), valid, ITERATIONS)
    assert np.abs(impulse[..., 2]).max() > 0
    frame = args['frame']
    force = np.einsum('eck,ecki->eci', impulse[..., :2], frame[..., 1:3, :])
    torque = impulse[..., 2, None] * frame[..., 0, :]
    expected = data.qfrc_constraint + (generalized(args, linear, angular, force)
                                       + torque_impulse(args, angular, torque)) / model.opt.timestep
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected, rtol=1e-6, atol=1e-8)


@pytest.mark.simulator
def test_noslip_spin_budget_on_simulator():
    on_device('noslip_spin_budget', Options(method='newton', noslip_iterations=ITERATIONS, noslip='spin_budget'), SPIN, QPOS, STICKING)
