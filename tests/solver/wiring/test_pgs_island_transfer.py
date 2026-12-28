"""pgs_island_transfer as the whole solve of method="pgs": a free box on the floor against the operator, and its history."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from neuron_sim.solver.wiring import pgs_island_transfer
from tests.solver.wiring.test_pgs_anisotropic import free_inputs, stepped
from tests.solver.wiring.test_pgs_joint_contact import body_impulse, contact_rows


def test_pgs_island_transfer_solve():
    sim = stepped(Options(method='pgs', pgs_solve='island_transfer'), cone='elliptic')
    state, args, linear, angular = free_inputs(cone='elliptic')
    valid, ends = args['valid'], args['body_id']
    nenv, ncon = valid.shape
    jac = contact_rows(args)
    efc_J = np.stack([jac[np.arange(nenv)[:, None], np.arange(ncon), :, ends[..., side]] for side in range(2)],
                     axis=3)
    contact = ops.reference('pgs_island_transfer', 'CONTACT')
    result = ops.reference('pgs_island_transfer')(
        args['cvel'], args['inv_mass'], args['inv_inertia'], ends, efc_J, np.zeros((nenv, ncon, 3)), valid,
        args['contact_id'], np.full(valid.shape, contact), args['frame'], args['friction'][..., 0],
        args['iterations'])
    assert result.history.valid.any()
    wrench = np.einsum('ecrbk,ecr->ebk', jac, result.history.impulse)
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'],
                    body_impulse(linear, angular, wrench) / state.dt, rtol=1e-9, atol=1e-9)
    written = sim.solver('solver').read('pgs_island_valid', 'pgs_island_impulse')
    assert_array_equal(written['pgs_island_valid'], result.history.valid)
    assert_allclose(written['pgs_island_impulse'], result.history.impulse, rtol=1e-9, atol=1e-12)


@pytest.mark.simulator
def test_pgs_island_transfer_on_simulator():
    """On a simulator Sim the variant builds and launches the kernels of pgs_island_transfer and pgs_body_response and
    never runs their NumPy references; on cpu the reverse. Every launch of two steps matches the references on the
    same inputs: the island history: ids, kinds, ends, validity and frames exact, impulses within 16 eps of 1 +
    |value| (tests/solver/pgs/test_pgs_island_transfer.py _check), and the contact rows of pgs_body_response
    (exact). The stepped qvel is the cpu Sim's within the bound of tests/solver/wiring/test_simulator_variants.py."""
    from tests.solver.wiring import _pgs_device

    assert _pgs_device.check(dict(pgs_solve='island_transfer'), pgs_island_transfer, ('pgs_island_transfer',),
                            settings=dict(cone='elliptic'), exact=(0, 1, 2, 3, 4), rows=True) >= 2
