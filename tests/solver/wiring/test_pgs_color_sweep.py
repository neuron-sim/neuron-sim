"""pgs_color_sweep as the contact solve of method="pgs": the stepped constraint force against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from neuron_sim.solver.wiring import pgs_color_sweep
from tests.solver.wiring.test_pgs_anisotropic import free_inputs, generalized, stepped


def test_pgs_color_sweep_contact_solve():
    sim = stepped(Options(method='pgs', pgs_contact='color_sweep'))
    state, args, linear, angular = free_inputs()
    frame = args['frame']
    expected = ops.reference('pgs_color_sweep')(
        args['cvel'], args['inv_mass'], args['inv_inertia'], args['body_id'], args['arm'], frame, args['valid'],
        args['friction'][..., 0], args['iterations'])
    assert expected.active.any()
    point = np.einsum('eci,ecij->ecj', expected.impulse, frame)
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'],
                    generalized(args, linear, angular, point) / state.dt, rtol=1e-9, atol=1e-9)
    assert_array_equal(sim.solver('solver').read('pgs_contact_valid')['pgs_contact_valid'], False)


@pytest.mark.simulator
def test_pgs_color_sweep_on_simulator():
    """On a simulator Sim the variant builds and launches the kernels of pgs_color_sweep and never runs their NumPy
    references; on cpu the reverse. Every launch of two steps matches the references on the same inputs: the contact
    impulses (16 eps of 1 + |value|: tests/solver/pgs/test_pgs_color_sweep.py _check). The stepped qvel is the cpu
    Sim's within the bound of tests/solver/wiring/test_simulator_variants.py."""
    from tests.solver.wiring import _pgs_device

    assert _pgs_device.check(dict(pgs_contact='color_sweep'), pgs_color_sweep, ('pgs_color_sweep',)) >= 2
