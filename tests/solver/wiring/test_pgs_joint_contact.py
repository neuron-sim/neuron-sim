"""pgs_joint_contact as the whole solve of method="pgs": a free box on the floor against the operator in body space."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from neuron_sim.solver.wiring import pgs_joint_contact
from tests.solver.wiring.test_pgs_anisotropic import free_inputs, stepped


def contact_rows(args):
    """Body-space contact rows (E,C,3,B,6) from the contact frames."""
    valid, cvel = args['valid'], args['cvel']
    jac, _, _ = ops.reference('pgs_body_response')(args['body_id'], args['frame'], args['arm'], valid, cvel,
                                                   args['inv_mass'], args['inv_inertia'])
    return jac.reshape(*valid.shape, 3, *cvel.shape[1:])


def body_impulse(linear, angular, wrench):
    return np.einsum('ebvi,ebi->ev', angular, wrench[..., :3]) + np.einsum('ebvi,ebi->ev', linear, wrench[..., 3:])


def test_pgs_joint_contact_solve():
    sim = stepped(Options(method='pgs', pgs_solve='joint_contact'), cone='elliptic')
    state, args, linear, angular = free_inputs(cone='elliptic')
    valid = args['valid']
    nenv, ncon = valid.shape
    jac = contact_rows(args)
    empty = np.zeros((nenv, 0), bool)
    result = ops.reference('pgs_joint_contact')(
        args['cvel'], args['inv_mass'], args['inv_inertia'], jac.reshape(nenv, 3 * ncon, -1),
        np.zeros((nenv, 3 * ncon)), empty, empty, valid, args['friction'][..., 0], args['iterations'])
    assert result.contact.valid.any()
    wrench = np.einsum('ecrbk,ecr->ebk', jac, result.contact.impulse)
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'],
                    body_impulse(linear, angular, wrench) / state.dt, rtol=1e-9, atol=1e-9)


@pytest.mark.simulator
def test_pgs_joint_contact_on_simulator():
    """On a simulator Sim the variant builds and launches the kernels of pgs_joint_contact and pgs_body_response and
    never runs their NumPy references; on cpu the reverse. Every launch of two steps matches the references on the
    same inputs: the family impulses and exit velocity (16 eps of 1 + |value|:
    tests/solver/pgs/test_pgs_joint_contact.py _ratio) and the contact rows of pgs_body_response (exact, as its
    kernel test). The stepped qvel is the cpu Sim's within the bound of
    tests/solver/wiring/test_simulator_variants.py."""
    from tests.solver.wiring import _pgs_device

    assert _pgs_device.check(dict(pgs_solve='joint_contact'), pgs_joint_contact,
                            ('pgs_joint_contact',), settings=dict(cone='elliptic'), rows=True) >= 2
