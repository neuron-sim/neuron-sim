"""noslip_patch_motion in place of noslip_step with Options(noslip="patch_motion"): the stepped force against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from tests.solver.wiring.test_noslip_sweep import ITERATIONS, on_device, solved, stepped
from tests.solver.wiring.test_pgs_anisotropic import generalized


def test_noslip_patch_motion_one_contact_per_patch():
    sim = stepped(Options(method='newton', noslip_iterations=ITERATIONS, noslip='patch_motion'))
    model, data, args, linear, angular, load, valid = solved()
    assert valid.sum() == 2
    pairs = {tuple(pair) for pair in data.contact_geom[valid]}
    assert len(pairs) == 2
    patch = np.where(valid, np.cumsum(valid, axis=1) - 1, -1)
    frame = args['frame']
    main = np.einsum('eck,ecki->eci', np.where(valid[..., None], load[..., 1:3], 0), frame[..., 1:3, :])
    _, impulse, _ = ops.reference('noslip_patch_motion')(
        args['cvel'], data.xipos, args['inv_mass'], args['inv_inertia'], args['body_id'], data.contact_pos, frame,
        valid, patch, np.where(valid, load[..., 0], 0), np.where(valid, data.contact_friction[..., 0], 0),
        np.linalg.norm(main, axis=-1))
    expected = data.qfrc_constraint + generalized(args, linear, angular, impulse) / model.opt.timestep
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected, rtol=1e-6, atol=1e-8)


@pytest.mark.simulator
def test_noslip_patch_motion_on_simulator():
    on_device('noslip_patch_motion', Options(method='newton', noslip_iterations=ITERATIONS, noslip='patch_motion'))
