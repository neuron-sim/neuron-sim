"""pgs_island_step as the whole solve of method="pgs": a free box on the floor against the operator in body space."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from neuron_sim.solver.wiring import pgs_island_step
from tests.solver.wiring.test_pgs_anisotropic import free_inputs, stepped


def test_pgs_island_step_solve():
    sim = stepped(Options(method='pgs', pgs_solve='island_step'))
    state, args, linear, angular = free_inputs()
    data = state.data
    active = data.efc_active
    assert active.any()
    transpose = np.concatenate((angular[:, 1], linear[:, 1]), axis=-1)
    covector = np.linalg.solve(transpose, data.efc_J.swapaxes(1, 2)).swapaxes(1, 2)
    jac = np.zeros((*active.shape, 2, 6))
    jac[..., 1, :] = covector
    body_id = np.broadcast_to(np.array([0, 1]), (*active.shape, 2))
    result = ops.reference('pgs_island_step')(args['cvel'], args['inv_mass'], args['inv_inertia'], body_id, jac,
                                              np.zeros(active.shape), active, np.ones(active.shape, bool),
                                              args['iterations'])
    expected = np.einsum('erv,er->ev', data.efc_J, np.where(active, result.impulse, 0)) / state.dt
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected, rtol=1e-9, atol=1e-9)


@pytest.mark.simulator
def test_pgs_island_step_on_simulator():
    """On a simulator Sim the variant builds and launches the kernels of pgs_island_step and never runs their NumPy
    references; on cpu the reverse. Every launch of two steps matches the references on the same inputs: the row
    impulses (16 eps of 1 + |value|: tests/solver/pgs/test_pgs_island_step.py _check). The stepped qvel is the cpu
    Sim's within the bound of tests/solver/wiring/test_simulator_variants.py."""
    from tests.solver.wiring import _pgs_device

    assert _pgs_device.check(dict(pgs_solve='island_step'), pgs_island_step, ('pgs_island_step',)) >= 2
