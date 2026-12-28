"""noslip_anchor_history in place of noslip_step with Options(noslip="anchor_history"): force and anchors against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from tests.solver.wiring.test_noslip_sweep import ITERATIONS, on_device, solved, stepped
from tests.solver.wiring.test_pgs_anisotropic import generalized


def test_noslip_anchor_history_first_frame():
    sim = stepped(Options(method='newton', noslip_iterations=ITERATIONS, noslip='anchor_history'))
    model, data, args, linear, angular, load, valid = solved()
    assert valid.sum() == 2
    history = ops.reference('noslip_anchor_history', 'AnchorHistory')
    slots = valid.shape[1]
    empty = history(np.zeros((1, slots), np.int32), np.zeros((1, slots, 2), np.int32), np.zeros((1, slots), bool),
                    np.zeros((1, slots, 2, 3)))
    result = ops.reference('noslip_anchor_history')(
        args['contact_id'], args['body_id'], valid, data.contact_pos, args['frame'], data.xipos, data.ximat,
        args['cvel'], args['inv_mass'], args['inv_inertia'], np.where(valid, load[..., 0], 0),
        np.where(valid, data.contact_friction[..., 0], 0), np.where(valid[..., None], load[..., 1:3], 0),
        model.opt.timestep, ITERATIONS, empty)
    force = np.einsum('eck,ecki->eci', result.impulse, args['frame'][..., 1:3, :])
    expected = data.qfrc_constraint + generalized(args, linear, angular, force) / model.opt.timestep
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected, rtol=1e-6, atol=1e-8)
    kept = sim.solver('solver').read('noslip_anchor_valid', 'noslip_anchor_contact_id', 'noslip_anchor_local')
    assert_array_equal(kept['noslip_anchor_valid'], result.history.valid)
    assert_array_equal(kept['noslip_anchor_contact_id'], result.history.contact_id)
    assert_allclose(kept['noslip_anchor_local'], result.history.anchor, rtol=1e-6, atol=1e-9)
    sim.step()
    assert sim.solver('solver').read('noslip_anchor_valid')['noslip_anchor_valid'].shape == (1, slots)


@pytest.mark.simulator
def test_noslip_anchor_history_on_simulator():
    on_device('noslip_anchor_history', Options(method='newton', noslip_iterations=ITERATIONS, noslip='anchor_history'))
