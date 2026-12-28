"""pgs_patch after pgs_normal_patch as the contact solve of method="pgs": one shared friction ball per patch."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from neuron_sim.solver.wiring import pgs_normal_patch, pgs_patch
from tests.solver.wiring.test_pgs_anisotropic import free_inputs, generalized, stepped
from tests.solver.wiring.test_pgs_normal_patch import patch_normal


def test_pgs_patch_contact_solve():
    sim = stepped(Options(method='pgs', pgs_contact='patch'))
    state, args, linear, angular = free_inputs()
    load, velocity, slots = patch_normal(args)
    valid, frame, cvel = args['valid'], args['frame'], args['cvel']
    jac, _, _ = ops.reference('pgs_body_response')(args['body_id'], frame, args['arm'], valid, cvel,
                                                   args['inv_mass'], args['inv_inertia'])
    jac = jac.reshape(*valid.shape, 3, *cvel.shape[1:])[:, :, 1:]
    response = np.empty_like(jac)
    response[..., :3] = np.einsum('ebij,ectbj->ectbi', args['inv_inertia'], jac[..., :3])
    response[..., 3:] = args['inv_mass'][:, None, None, :, None] * jac[..., 3:]
    patch_id = np.where(valid, 0, -1)
    friction = args['friction'][:, slots[:1], 0]
    tangent, _, _ = ops.reference('pgs_patch')(velocity, jac, response, valid, patch_id, load, friction,
                                               args['iterations'])
    point = np.einsum('eci,ecij->ecj', np.concatenate((load[..., None], tangent), axis=-1), frame)
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'],
                    generalized(args, linear, angular, point) / state.dt, rtol=1e-9, atol=1e-9)


@pytest.mark.simulator
def test_pgs_patch_on_simulator():
    """On a simulator Sim the variant builds and launches the kernels of pgs_normal_patch, pgs_patch and
    pgs_body_response and never runs their NumPy references; on cpu the reverse. Every launch of two steps matches
    the references on the same inputs: the normal and tangent impulses (16 eps of 1 + |value|: the _check of
    tests/solver/pgs/test_pgs_patch.py and test_pgs_normal_patch.py) and the contact rows of pgs_body_response
    (exact, as its kernel test). The stepped qvel is the cpu Sim's within the bound of
    tests/solver/wiring/test_simulator_variants.py."""
    from tests.solver.wiring import _pgs_device

    assert _pgs_device.check(dict(pgs_contact='patch'), (pgs_normal_patch,
                            pgs_patch), ('pgs_normal_patch', 'pgs_patch'), rows=True) >= 2
