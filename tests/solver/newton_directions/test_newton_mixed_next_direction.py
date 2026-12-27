# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
"""newton_mixed_next_direction: the next Newton direction over mixed limit, friction-loss and contact rows after an accepted step."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton.newton_friction_curvature.reference import friction_curvature
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.solver.newton.test_newton_mixed_row_state import constraint_at
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from tests.primitives.test_chol import _assert_close
from tests.constraint.core.test_efc_jac import compile_program


def mixed_direction(model, data, qacc, limit_point, friction_point, limit, friction):
    row_force = np.zeros_like(data.efc_force)
    row_force[:, limit] = limit_point.efc_force[:, limit]
    row_force[:, friction] = friction_point.efc_force[:, friction]
    grad = newton_generalized_gradient(model, data, qacc, row_force).grad
    jac = data.efc_J[:, limit]
    weight = np.where(limit_point.active[:, limit], data.efc_D[:, limit], 0)
    limit_h = weight[:, None, None] * jac[:, :, None] * jac[:, None, :]
    friction_h = friction_curvature(data.efc_J[:, friction], data.efc_D[:, friction],
                                    data.efc_frictionloss[:, friction], friction_point.Jaref[:, friction])
    return newton_direction(mass_base(model, data) + limit_h + friction_h, grad)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 3])
def test_mixed_direction(dtype, nenv):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option solver="Newton" gravity="0 0 0" jacobian="dense"/>
      <default><geom size=".1" mass="1" contype="0" conaffinity="0"/></default>
      <worldbody><body><joint type="slide"/><geom/><body><geom/>
        <joint type="slide" range="-1 1" solimplimit=".5 .5 .001" solreflimit="-8 -1"
               frictionloss="24" solimpfriction=".75 .75 .001"/>
      </body></body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[1] = 1.125
    source.qfrc_applied[:] = [1, 4]
    mujoco.mj_forward(mjm, source)
    kinds = mujoco.mjtConstraint
    np.testing.assert_array_equal(source.efc_type, [kinds.mjCNSTR_FRICTION_DOF, kinds.mjCNSTR_LIMIT_JOINT])
    jac = source.efc_J.reshape(2, mjm.nv)
    np.testing.assert_array_equal(jac, [[0, 1], [0, -1]])
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    assert mass[0, 1] != 0
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source] * nenv, model, dtype)
    slots = np.flatnonzero(data.efc_active[0])
    np.testing.assert_array_equal(data.efc_type[0, slots], source.efc_type)
    friction, limit = slots

    qacc = np.array([[1, 4], [2, -3], [-1, 18]], dtype=dtype)[:nenv]
    trial_qacc = np.array([[1, -28], [2, 18], [-1, -3]], dtype=dtype)[:nenv]
    accepted = init_context(model, data, qacc)
    trial = init_context(model, data, trial_qacc)
    expected = []
    for endpoint, trial_endpoint in zip(qacc, trial_qacc, strict=True):
        _, states, force = constraint_at(mjm, source, endpoint)
        _, trial_states, _ = constraint_at(mjm, source, trial_endpoint)
        quadratic = mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
        np.testing.assert_array_equal(trial_states == quadratic, states != quadratic)
        hessian = mass.copy()
        for row in np.flatnonzero(states == quadratic):
            hessian += source.efc_D[row] * np.outer(jac[row], jac[row])
        rhs = source.qfrc_smooth + jac.T @ force - mass @ endpoint
        expected.append(np.linalg.solve(hessian, rhs))
    expected = np.stack(expected)
    direction = mixed_direction(model, data, qacc, accepted, accepted, limit, friction)
    assert direction.shape == expected.shape and direction.dtype == dtype
    _assert_close(direction, expected)
    for limit_point, friction_point in ((trial, accepted), (accepted, trial)):
        wrong = mixed_direction(model, data, qacc, limit_point, friction_point, limit, friction)
        for actual, reference in zip(wrong, expected, strict=True):
            with pytest.raises(AssertionError, match='solve_m_residual: .* > '):
                _assert_close(actual, reference)


def problem():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option solver="Newton" gravity="0 0 0" jacobian="dense"/>
      <default><geom size=".1" mass="1" contype="0" conaffinity="0"/></default>
      <worldbody><body><joint type="slide"/><geom/><body><geom/>
        <joint type="slide" range="-1 1" solimplimit=".5 .5 .001" solreflimit="-8 -1"
               frictionloss="24" solimpfriction=".75 .75 .001"/>
      </body></body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[1] = 1.125
    source.qfrc_applied[:] = [1, 4]
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source], model, np.float32)
    return mjm, source, model, data


def sample(problem, case):
    mjm, source, model, data = problem
    friction, limit = np.flatnonzero(data.efc_active[0])
    jac = source.efc_J.reshape(2, mjm.nv)
    np.testing.assert_array_equal(jac, [[0, 1], [0, -1]])
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    assert mass[0, 1] != 0
    acc = np.array(([1, 4], [2, -3], [-1, 18]), np.float32)[case]
    last = np.array(([1, -28], [2, 18], [-1, -3]), np.float32)[case]
    index = case % 2
    bank = np.array([acc, (0, 0), last], np.float32)
    if index:
        bank[[0, 1]] = bank[[1, 0]]
    points = [init_context(model, data, endpoint[None]) for endpoint in bank]
    adopted = points[index]
    rows = [friction, limit]
    forces = np.stack([point.efc_force[0, rows] for point in points])
    residual = np.stack([point.Jaref[0, rows] for point in points])
    fields = (index, bank, forces, data.M[0], data.qfrc_smooth[0], data.efc_J[0, rows], residual[:, 1],
              residual[:, 0], data.efc_active[0, limit], data.efc_D[0, limit], data.efc_D[0, friction],
              data.efc_frictionloss[0, friction])
    grad = newton_generalized_gradient(model, data, acc[None], adopted.efc_force).grad[0]
    limit_h = adopted.active[0, limit] * data.efc_D[0, limit] * np.outer(data.efc_J[0, limit], data.efc_J[0, limit])
    friction_h = friction_curvature(data.efc_J[:, friction], data.efc_D[:, friction],
                                    data.efc_frictionloss[:, friction], adopted.Jaref[:, friction])[0]
    numpy_ref = (grad, limit_h, friction_h, mass_base(model, data)[0] + limit_h + friction_h,
            mixed_direction(model, data, acc[None], adopted, adopted, limit, friction)[0])

    def reference(endpoint, keep):
        _, states, force = constraint_at(mjm, source, endpoint)
        quadratic = states == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
        blocks = [weight * active * enabled * np.outer(row, row) for weight, active, enabled, row in
                  zip(source.efc_D, quadratic, keep, jac, strict=True)]
        hessian = mass + blocks[0] + blocks[1]
        gradient = mass @ endpoint - source.qfrc_smooth - jac.T @ (force * keep)
        return (gradient, blocks[1], blocks[0], hessian, np.linalg.solve(hessian, -gradient)), quadratic

    expected, states = reference(acc, [True, True])
    wrong_last, last_states = reference(last, [True, True])
    np.testing.assert_array_equal(last_states, ~states)
    wrong = (wrong_last, reference(acc, [True, False])[0], reference(acc, [False, True])[0])
    return fields, numpy_ref, expected, wrong


FIELDS = (('acceleration', 'qfrc_smooth'), ('acceleration', 'qfrc_smooth'),
          ('solve_newton@training', 'qfrc_constraint'), ('acceleration', 'qfrc_smooth'),
          ('solve_m', 'solve_m_residual'))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_adopted_direction(level, count, tmp_path):
    from neuron_sim.solver.newton_directions import newton_mixed_next_direction as mixed
    from tests.support import kernel_contract_checks as _testing

    fixture = problem()
    samples = [sample(fixture, case) for case in range(min(count, 3))]
    group = (count + 127) // 128
    program = mixed.build(fixture[2], group, record_count=3)
    lanes = np.arange(128 * group) % count % len(samples)
    args = tuple(np.ascontiguousarray(np.stack(values)[lanes], dtype).reshape(shape) for values, dtype, shape in
                 zip(zip(*(entry[0] for entry in samples), strict=True), program.dtypes, program.shapes, strict=True))
    if level == 'nki':
        with _testing.simulator_only():
            actual = program.simulate_batch(*args)
    else:
        actual, _, _ = compile_program(program, args, tmp_path)
    for index, (raw, (segment, key)) in enumerate(zip(actual, FIELDS, strict=True)):
        numpy_ref = np.stack([entry[1][index] for entry in samples])[lanes[:count]]
        expected = np.stack([entry[2][index] for entry in samples])[lanes[:count]]
        tail = (fixture[2].nv, 1) if index in (0, 4) else (fixture[2].nv, fixture[2].nv)
        assert raw.shape == (128, group, *tail) and raw.dtype == np.float32
        value = raw.reshape((-1, *expected.shape[1:]))[:count]
        _testing.assert_kernel_fields(segment, '*', {key: value}, {key: numpy_ref})
        testing.assert_fields({key: value}, {key: expected}, segment, dtype=np.float32)
        if index in (1, 2):
            np.testing.assert_array_equal(value.any(axis=(-2, -1)), expected.any(axis=(-2, -1)))
        if index == 4:
            for wrong in samples[0][3]:
                with pytest.raises(AssertionError, match='solve_m_residual: .* > '):
                    testing.assert_fields({key: value[0]}, {key: wrong[index]}, segment, dtype=np.float32)
