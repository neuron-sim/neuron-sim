"""pgs_coupled_sweep as a row-family solve of method="pgs": the stepped force and history against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.sim import Sim
from neuron_sim.solver.core.iterative_step_state import IterativeStepState
from neuron_sim.solver.solver import Options
from neuron_sim.types import ConstraintType
from tests.solver.pgs.test_pgs_solve import BALL, EQUALITY, FLOOR, MIXED, assemble, scene
from tests.solver.wiring._kernel_route import counted, counts, launches, prepared, within
from tests.solver.wiring.test_pgs_anisotropic import stepped

POSITION = np.array([[-1.125, -1.25]])
SPEED = np.array([[-1., -1.]])


def mixed_inputs(bodies=MIXED, extra=EQUALITY, qpos=POSITION, qvel=SPEED):
    """The assembled state the PGS solve starts from and its mixed-scan arguments (free velocity included)."""
    models = scene(bodies, extra)
    model = models[1]
    data = assemble(models, qpos, qvel, np.float64)
    state = IterativeStepState(model, data)
    basis = np.broadcast_to(np.eye(model.nv), (data.nenv, model.nv, model.nv))
    inverse = solve_m.solve(model, data.qLD, data.qLDiagInv, basis).swapaxes(1, 2)
    args = state.mixed(inverse, model.opt.iterations)
    args['qvel'] += state.dt * data.qacc_smooth
    return state, args


def remaining(args, taken):
    """Generalized impulse (E,V) and row impulses (E,R) of the mixed scan on the rows not taken."""
    result = ops.reference('pgs_mixed_history')(**{**args, 'efc_active': args['efc_active'] & ~taken})
    return np.einsum('erv,er->ev', args['efc_J'], result.impulse), result.impulse


def test_pgs_coupled_sweep_rows():
    sim = stepped(Options(method='pgs', pgs_rows=('coupled_sweep',)), MIXED, POSITION, SPEED, extra=EQUALITY)
    state, args = mixed_inputs()
    active, kinds = args['efc_active'], args['efc_type']
    assert active[:, :3].all()
    jac = np.where(active[..., None], args['efc_J'], 0)
    matrix = jac @ args['inv_mass'] @ jac.swapaxes(1, 2)
    rhs = args['target_vel'] - np.einsum('erv,ev->er', jac, args['qvel'])
    friction = kinds == ConstraintType.FRICTION_DOF
    cap = state.dt * np.where(active & friction, args['efc_frictionloss'], 0)
    lower = np.where(friction, -cap, np.where(kinds == ConstraintType.LIMIT_JOINT, 0, -np.inf))
    upper = np.where(friction, cap, np.inf)
    force, _, _ = ops.reference('pgs_coupled_sweep')(matrix, rhs, lower, upper, np.zeros(active.shape), active,
                                                     np.arange(active.shape[1]), args['iterations'])
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], np.einsum('erv,er->ev', jac, force) / state.dt,
                    rtol=1e-9, atol=1e-9)
    history = sim.solver('solver').read('pgs_valid', 'pgs_impulse')
    assert_array_equal(history['pgs_valid'], active)
    assert_allclose(history['pgs_impulse'], force, rtol=1e-9, atol=1e-12)


def test_pgs_rows_options_are_checked():
    with pytest.raises(ValueError, match='needs method="pgs"'):
        Options(pgs_rows=('coupled_sweep',))
    with pytest.raises(ValueError, match='expected one of'):
        Options(method='pgs', pgs_rows=('other',))
    with pytest.raises(ValueError, match='both take'):
        Options(method='pgs', pgs_rows=('coupled_sweep', 'dry_friction'))
    with pytest.raises(ValueError, match='both take'):
        Options(method='pgs', pgs_rows=('tendon_coupling', 'tendon_rows'))
    with pytest.raises(ValueError, match='whole PGS solve'):
        Options(method='pgs', pgs_solve='island_step', pgs_rows=('dry_friction',))
    with pytest.raises(ValueError, match='needs pgs_rows'):
        Options(method='pgs', pgs_rows_beta=.5)
    source, _ = scene(FLOOR + BALL)
    with pytest.raises(ValueError, match='one free'):
        Sim(source, 1, 'reference', options=(Options(method='pgs', pgs_rows=('joint_block',)),))


@pytest.mark.simulator
def test_pgs_coupled_sweep_rows_on_simulator():
    """On the simulator the row-family hook builds and launches the pgs_coupled_sweep kernel and never runs its
    NumPy reference; on cpu it runs the reference and builds no kernel. Each launch's force is the reference's on
    the same ports within 16 float32 eps of 1 + |value| (the bound of tests/solver/pgs/test_pgs_coupled_sweep.py
    ::_check), and the stepped state agrees with the cpu Sim."""
    source, _ = scene(MIXED, EQUALITY)
    options = Options(method='pgs', pgs_rows=('coupled_sweep',))
    final = {}
    for device in ('sim', 'reference'):
        sim = prepared(source, POSITION, SPEED, options, device)
        with counted('pgs_coupled_sweep') as (build, numpy), launches() as calls:
            sim.step()
        counts(device, build, numpy)
        assert (len(calls) >= 1) == (device == 'sim')
        for build_keywords, ports, outputs in calls:
            expected, _, _ = ops.reference('pgs_coupled_sweep')(
                *(ports[name] for name in ('matrix', 'rhs', 'lower', 'upper', 'efc_force')),
                ports['efc_active'].astype(bool), build_keywords['order'], build_keywords['iterations'])
            within('efc_force', outputs['efc_force'], expected)
            assert np.any(expected != 0)
        final[device] = sim.read('qvel', 'qfrc_constraint')
    for name in ('qvel', 'qfrc_constraint'):
        assert_allclose(final['sim'][name], final['reference'][name], rtol=1e-4, atol=1e-5, err_msg=name)
