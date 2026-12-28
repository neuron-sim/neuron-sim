"""pgs_patch_transfer as the warm start of method="pgs": the second step's contact history against the operators."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from neuron_sim.solver.wiring import pgs_patch_transfer
from tests.solver.wiring.test_pgs_anisotropic import free_inputs, stepped


def test_pgs_patch_transfer_warm_start():
    sim = stepped(Options(method='pgs', pgs_warmstart='patch_transfer'))
    old = sim.solver('solver').read()
    assert old['pgs_contact_valid'].any()
    positions = sim.read('qpos', 'qvel')
    sim.step()
    state, args, _, _ = free_inputs(qpos=positions['qpos'], qvel=positions['qvel'])
    data, valid, frame = state.data, args['valid'], args['frame']
    pair = np.sort(args['body_id'][0, np.argmax(valid[0])])[None]
    center = data.contact_pos[0, valid[0]].mean(axis=0)[None]
    seed, _, _, _ = ops.reference('pgs_patch_transfer')(
        pair, center, old['pgs_contact_body'], old['pgs_contact_valid'], old['pgs_contact_pos'],
        old['pgs_contact_frame'], old['pgs_contact_impulse'][..., :3], args['body_id'], valid, data.contact_pos,
        frame, args['friction'][..., 0], data.xipos, args['cvel'], args['inv_mass'], args['inv_inertia'],
        args['iterations'])
    impulse = np.zeros((*valid.shape, 6))
    impulse[..., :3] = seed
    history = ops.reference('pgs_rigid_step', 'ContactHistory')(np.where(valid, args['contact_id'], 0), valid,
                                                                 frame, impulse)
    expected = ops.reference('pgs_rigid_step')(**{**args, 'history': history})
    written = sim.solver('solver').read('pgs_contact_impulse', 'pgs_contact_pos', 'pgs_contact_body')
    assert_allclose(written['pgs_contact_impulse'], expected.history.impulse, rtol=1e-9, atol=1e-12)
    assert_allclose(written['pgs_contact_pos'], np.where(valid[..., None], data.contact_pos, 0))


@pytest.mark.simulator
def test_pgs_patch_transfer_on_simulator():
    """On a simulator Sim the variant builds and launches the kernels of pgs_patch_transfer and never runs their NumPy
    references; on cpu the reverse. Every launch of two steps matches the references on the same inputs: the
    transferred impulses of the second step (16 eps of 1 + |value|: tests/solver/pgs/test_pgs_patch_transfer.py
    _check). The stepped qvel is the cpu Sim's within the bound of tests/solver/wiring/test_simulator_variants.py."""
    from tests.solver.wiring import _pgs_device

    assert _pgs_device.check(dict(pgs_warmstart='patch_transfer'), pgs_patch_transfer,
                            ('pgs_patch_transfer',)) >= 2
