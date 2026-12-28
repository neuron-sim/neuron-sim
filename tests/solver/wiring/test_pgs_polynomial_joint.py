"""pgs_polynomial_joint as a row-family solve of method="pgs": the joint equality by the operator, the rest mixed."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from neuron_sim.types import ConstraintType
from tests.solver.pgs.test_pgs_solve import EQUALITY, MIXED, scene
from tests.solver.wiring._kernel_route import counted, counts, launches, prepared, within
from tests.solver.wiring.test_pgs_anisotropic import stepped
from tests.solver.wiring.test_pgs_coupled_sweep import POSITION, SPEED, mixed_inputs, remaining

BETA = .5


def test_pgs_polynomial_joint_rows():
    options = Options(method='pgs', pgs_rows=('polynomial_joint',), pgs_rows_beta=BETA)
    sim = stepped(options, MIXED, POSITION, SPEED, extra=EQUALITY)
    state, args = mixed_inputs()
    model, data = state.model, state.data
    taken = np.broadcast_to(args['efc_type'] == ConstraintType.EQUALITY, args['efc_active'].shape)
    rows = taken[0]
    assert args['efc_active'][:, rows].all()
    inverse = args['inv_mass'][:, [0, 1], [0, 1]]
    result = ops.reference('pgs_polynomial_joint')(
        data.qpos - model.qpos0, args['qvel'], inverse, np.array([[0, 1]]), model.eq_data[[0], :5],
        args['efc_active'][:, rows], np.zeros((data.nenv, 1)), BETA, state.dt, args['iterations'])
    rest, rest_impulse = remaining(args, taken)
    expected = (np.einsum('erj,er->ej', result.efc_J, result.impulse) + rest) / state.dt
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected, rtol=1e-9, atol=1e-9)
    history = sim.solver('solver').read('pgs_impulse')['pgs_impulse']
    assert_allclose(history[:, rows], result.impulse, rtol=1e-9, atol=1e-12)
    assert_allclose(history[:, ~rows], rest_impulse[:, ~rows], rtol=1e-9, atol=1e-12)


@pytest.mark.simulator
def test_pgs_polynomial_joint_rows_on_simulator():
    """On the simulator the row-family hook builds and launches the pgs_polynomial_joint kernel and never runs
    its NumPy reference; on cpu it runs the reference and builds no kernel. Each launch's row Jacobian and impulse
    are the reference's on the same ports within 16 float32 eps of 1 + |value| (the bound of
    tests/solver/pgs/test_pgs_polynomial_joint.py for both fields), and the stepped state agrees with the cpu Sim."""
    source, _ = scene(MIXED, EQUALITY)
    options = Options(method='pgs', pgs_rows=('polynomial_joint',), pgs_rows_beta=BETA)
    final = {}
    for device in ('sim', 'reference'):
        sim = prepared(source, POSITION, SPEED, options, device)
        with counted('pgs_polynomial_joint', 'run') as (build, numpy), launches() as calls:
            sim.step()
        counts(device, build, numpy)
        assert (len(calls) >= 1) == (device == 'sim')
        for build_keywords, ports, outputs in calls:
            expected = ops.reference('pgs_polynomial_joint')(
                ports['qpos'], ports['qvel'], ports['inv_mass'], build_keywords['joint_id'], ports['polycoef'],
                ports['efc_active'].astype(bool), ports['warmstart'], ports['beta'][0], ports['dt'][0],
                build_keywords['iterations'])
            within('efc_J', outputs['efc_J'], expected.efc_J)
            within('impulse', outputs['impulse'], expected.impulse)
            assert np.any(expected.impulse != 0)
        final[device] = sim.read('qvel', 'qfrc_constraint')
    for name in ('qvel', 'qfrc_constraint'):
        assert_allclose(final['sim'][name], final['reference'][name], rtol=1e-4, atol=1e-5, err_msg=name)
