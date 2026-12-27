"""newton_initial_limit_direction: the first Newton direction over joint-limit rows from the smooth acceleration."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.newton_directions.newton_initial_limit_direction.reference import newton_initial_limit_direction
from tests.primitives.test_chol import _assert_close, check_residual
from tests.constraint.core.test_efc_jac import compile_program


XML = '''<mujoco><option solver="Newton" iterations="0" jacobian="dense" gravity="0 0 0">
  <flag island="disable"/></option><worldbody><body><joint type="slide"/>
  <geom size=".125" mass="2" contype="0" conaffinity="0"/>
  <body><joint type="slide" range="-1 1" solreflimit="-7 -1" solimplimit=".875 .875 .001"/>
  <geom size=".125" mass="2"/></body></body></worldbody></mujoco>'''


def _source(mjm, warmstart):
    source = mujoco.MjData(mjm)
    source.qpos[1] = 1.125
    source.qacc_warmstart[:] = warmstart
    for stage in (mujoco.mj_fwdPosition, mujoco.mj_fwdVelocity, mujoco.mj_fwdActuation, mujoco.mj_fwdAcceleration):
        stage(mjm, source)
    assert source.nefc == 1 and source.efc_type[0] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
    return source


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('envs', [(0, 1), (0,), (1,)], ids=['mixed', 'accept', 'reject'])
def test_reference_initial_limit_direction(dtype, envs):
    mjm = mujoco.MjModel.from_xml_string(XML)
    warmstarts = np.array([[0.625, -1.25], [4, -8]], dtype=dtype)
    sources = [_source(mjm, warmstarts[index]) for index in envs]
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype)
    result = newton_initial_limit_direction(model, data)
    assert result.direction.dtype == result.grad.dtype == dtype

    for env, (index, source) in enumerate(zip(envs, sources, strict=True)):
        probe = copy.copy(source)
        mujoco.mj_fwdConstraint(mjm, probe)
        assert not probe.solver_niter.any()
        use_warm = np.array_equal(probe.qacc, source.qacc_warmstart)
        assert result.use_warmstart[env] == use_warm == (index == 0)
        np.testing.assert_array_equal(result.qacc[env], probe.qacc)

        jac = source.efc_J.reshape(mjm.nv)
        aref, = source.efc_aref
        weight, = source.efc_D
        other = source.qacc_smooth if use_warm else source.qacc_warmstart
        residual = jac @ probe.qacc - aref
        other_residual = jac @ other - aref
        assert residual * other_residual < 0
        row, = np.flatnonzero(data.efc_active[env])
        active = residual < 0
        assert active == (probe.efc_state[0] == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC)
        np.testing.assert_array_equal(result.active[env], (np.arange(data.efc_active.shape[1]) == row) & active)

        mass = np.empty((mjm.nv, mjm.nv))
        mujoco.mj_fullM(mjm, source, mass)
        grad = mass @ probe.qacc - source.qfrc_smooth + jac * (weight * min(residual, 0))
        np.testing.assert_array_equal(result.grad[env], grad)
        row_curvature = weight * np.outer(jac, jac)
        hessian = mass + active * row_curvature
        expected = np.linalg.solve(hessian, -grad)
        _assert_close(result.direction[env], expected)
        if dtype == np.float32:
            check_residual(hessian[None], result.direction[env][None, :, None], -grad[None, :, None], 'float32')

        wrong = np.linalg.solve(mass + (other_residual < 0) * row_curvature, -grad)
        with pytest.raises(AssertionError, match='solve_m_residual: .* > '):
            _assert_close(wrong.astype(dtype), expected)


@pytest.mark.parametrize('nenv,first', [(1, 0), (1, 1), (7, 1), (129, 0)])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_initial_limit_direction(level, nenv, first, tmp_path):
    import nki
    from neuron_sim.solver.newton_directions.newton_initial_limit_direction import kernel as initial
    from tests.support import kernel_contract_checks as _testing

    from tests.support.mujoco_reference.kernel_compare import metrics

    mjm = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(mjm).cast(np.float32)
    sources = [_source(mjm, warm) for warm in ((0.625, -1.25), (4., -8.))]
    order = (np.random.default_rng(121).permutation(nenv) + first) % 2
    data = loader.put_data(mjm, [sources[index] for index in order], model, np.float32)
    numpy_ref = newton_initial_limit_direction(model, data)
    np.testing.assert_array_equal(numpy_ref.use_warmstart, order == 0)
    witnesses = []
    for source in sources:
        reference = copy.copy(source)
        mujoco.mj_fwdConstraint(mjm, reference)
        assert not reference.solver_niter.any()
        mass = np.empty((model.nv, model.nv))
        mujoco.mj_fullM(mjm, reference, mass)
        jac = reference.efc_J.reshape(-1, model.nv)
        quadratic = reference.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
        hessian = mass + jac.T @ ((reference.efc_D * quadratic)[:, None] * jac)
        grad = mass @ reference.qacc - source.qfrc_smooth - jac.T @ reference.efc_force
        witnesses.append(dict(qacc=reference.qacc.copy(), grad=grad, direction=np.linalg.solve(hessian, -grad),
                              quadratic=quadratic.item(), use_warmstart=np.array_equal(reference.qacc,
                                                                                       source.qacc_warmstart)))

    program = initial.build(model, (nenv + 127) // 128)
    args, = program.batches(data)
    if level == 'nki':
        with _testing.simulator_only():
            outputs = nki.simulate(program.function)(*args)
    else:
        outputs, _, _ = compile_program(program, args, tmp_path)
    actual = {name: out.reshape(-1, *getattr(numpy_ref, name).shape[1:])[:nenv]
              for name, out in zip(program.writes, outputs, strict=True)}
    rules = metrics.Tolerances.load()
    for name, field in (('direction', 'solve_m_residual'), ('grad', 'solver_grad'), ('qacc', 'qacc'),
                        ('use_warmstart', 'use_warmstart'), ('active', 'active')):
        exact = name in ('active', 'use_warmstart')
        segment = 'solve_m' if name == 'direction' else 'solve_newton@training'
        if name == 'active':
            witness = data.efc_active & np.array([witnesses[index]['quadratic'] for index in order])[:, None]
        else:
            witness = np.stack([witnesses[index][name] for index in order])
        for expected, tier in ((getattr(numpy_ref, name), 'kernel'), (witness, 'float32')):
            bounds = (0, 0) if exact else rules.lookup(segment, field, tier)
            result = metrics.check_array(field, actual[name], expected, *bounds, np.float32, exact_int=exact)
            assert result.ok, result.line()
