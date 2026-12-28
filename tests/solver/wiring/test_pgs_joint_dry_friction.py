"""pgs_joint_dry_friction as a row-family solve of method="pgs": friction loss by the operator, the rest mixed."""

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


def test_pgs_joint_dry_friction_rows():
    sim = stepped(Options(method='pgs', pgs_rows=('dry_friction',)), MIXED, POSITION, SPEED, extra=EQUALITY)
    state, args = mixed_inputs()
    taken = np.broadcast_to(args['efc_type'] == ConstraintType.FRICTION_DOF, args['efc_active'].shape)
    valid = args['efc_active'] & taken
    assert valid.any() and (args['efc_active'] & ~taken).any()
    jac = np.where(valid[..., None], args['efc_J'], 0)
    response = np.einsum('evw,erw->erv', args['inv_mass'], jac)
    result = ops.reference('pgs_joint_dry_friction')(args['qvel'], jac, response, args['efc_frictionloss'], state.dt,
                                                     valid, np.zeros(valid.shape), args['iterations'])
    rest, rest_impulse = remaining(args, taken)
    expected = (np.einsum('erv,er->ev', jac, result.impulse) + rest) / state.dt
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected, rtol=1e-9, atol=1e-9)
    history = sim.solver('solver').read('pgs_impulse')['pgs_impulse']
    assert_allclose(history, np.where(taken, result.impulse, rest_impulse), rtol=1e-9, atol=1e-12)


@pytest.mark.simulator
def test_pgs_joint_dry_friction_rows_on_simulator():
    """On the simulator the row-family hook builds and launches the pgs_joint_dry_friction kernel and never runs
    its NumPy reference; on cpu it runs the reference and builds no kernel. Each launch's impulse is the
    reference's on the same ports within 16 float32 eps of 1 + |value| (the bound of
    tests/solver/pgs/test_pgs_joint_dry_friction.py::_check), and the stepped state agrees with the cpu Sim."""
    source, _ = scene(MIXED, EQUALITY)
    options = Options(method='pgs', pgs_rows=('dry_friction',))
    final = {}
    for device in ('sim', 'reference'):
        sim = prepared(source, POSITION, SPEED, options, device)
        with counted('pgs_joint_dry_friction', 'run') as (build, numpy), launches() as calls:
            sim.step()
        counts(device, build, numpy)
        assert (len(calls) >= 1) == (device == 'sim')
        for build_keywords, ports, outputs in calls:
            expected = ops.reference('pgs_joint_dry_friction')(
                *(ports[name] for name in ('qvel', 'efc_J', 'response', 'efc_frictionloss', 'dt')),
                ports['valid'].astype(bool), ports['impulse'], build_keywords['iterations'])
            within('impulse', outputs['impulse'], expected.impulse)
            assert np.any(expected.impulse != 0)
        final[device] = sim.read('qvel', 'qfrc_constraint')
    for name in ('qvel', 'qfrc_constraint'):
        assert_allclose(final['sim'][name], final['reference'][name], rtol=1e-4, atol=1e-5, err_msg=name)
