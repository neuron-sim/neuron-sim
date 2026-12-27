# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
"""cg_history_direction: the second-round CG direction, ordinary and restart histories alone and interleaved."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.newton.test_newton_commit_point import run
from tests.support.fixtures import assert_fields
from neuron_sim.solver.cg.cg_search_direction import cg_search_direction
from tests.support.cases.cg_direction_cases import direction_cases, reference_direction


def _check_update(inputs):
    _, expected_beta, expected_search = reference_direction(inputs)
    beta, search = cg_search_direction(**inputs._asdict())
    assert_fields({'qacc': search}, {'qacc': expected_search}, 'solve_cg@training', dtype=inputs.grad.dtype)
    np.testing.assert_array_equal(search, expected_search, strict=True, err_msg='search')
    np.testing.assert_array_equal(beta, expected_beta, strict=True, err_msg='beta')
    return beta, search


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_ordinary_history(dtype):
    inputs = direction_cases(['ordinary', 'ordinary'], dtype)
    inputs.gradold[1] = (-2, 2)
    inputs.Mgradold[1] = (-4, 2)
    beta, search = _check_update(inputs)
    np.testing.assert_array_equal(beta, [3, 1])
    assert np.any(search[0] != search[1])

    _, overwritten = _check_update(inputs._replace(gradold=inputs.grad))
    np.testing.assert_array_equal(overwritten, -inputs.Mgrad, strict=True)
    assert np.all(np.any(overwritten != search, axis=1))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_restart_discards_history(dtype):
    inputs = direction_cases(['restart'], dtype)
    for old_search in [(2, 0), (3, -1)]:
        inputs.search[:] = old_search
        beta, search = _check_update(inputs)
        np.testing.assert_array_equal(beta, [0])
        np.testing.assert_array_equal(search, -inputs.Mgrad, strict=True)


def _cases():
    inputs = direction_cases(['ordinary', 'ordinary', 'restart', 'restart', 'ordinary'], np.float32)
    inputs.gradold[1] = (-2, 2)
    inputs.Mgradold[1] = (-4, 2)
    inputs.search[3] = (3, -1)
    inputs.gradold[4] = inputs.grad[4]
    return inputs


def _execute(model, inputs, level, folder):
    from neuron_sim.solver.cg import cg_history_direction as history
    from tests.support import kernel_contract_checks as _testing

    count = len(inputs.grad)
    kernel = history.build(model, (count + 127) // 128)
    got = run(kernel, tuple(getattr(inputs, name) for name in kernel.reads), level, folder)
    beta, direction = _check_update(inputs)
    _testing.assert_kernel_fields('solve_cg@training', '*', {'qacc': got['next_search']}, {'qacc': direction})
    np.testing.assert_array_equal(got['next_search'], direction, strict=True)
    np.testing.assert_array_equal(got['beta'], beta[:, None], strict=True)
    return got


@pytest.fixture(scope='module')
def model():
    return loader.put_model(mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
        <joint axis="1 0 0"/><joint axis="0 1 0"/><geom size=".1"/></body></worldbody></mujoco>'''))


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def singles(request, model, tmp_path_factory):
    inputs = _cases()
    rows = []
    for index in range(len(inputs.grad)):
        single = type(inputs)(*(field[index:index + 1] for field in inputs))
        rows.append(_execute(model, single, request.param, tmp_path_factory.mktemp('history')))
    return request.param, {name: np.concatenate([row[name] for row in rows]) for name in rows[0]}


def test_history_witnesses(singles):
    _, got = singles
    np.testing.assert_array_equal(got['beta'][:, 0], [3, 1, 0, 0, 0])
    np.testing.assert_array_equal(got['next_search'], [(8, -2), (4, -2), (-1, -2), (-1, -2), (2, -2)])


@pytest.mark.parametrize('count', [7, 129])
def test_mixed_matches_singles(count, singles, model, tmp_path):
    level, isolated = singles
    inputs = _cases()
    indices = np.random.default_rng(108).permutation(count) % len(inputs.grad)
    mixed = type(inputs)(*(field[indices] for field in inputs))
    got = _execute(model, mixed, level, tmp_path)
    for name, values in isolated.items():
        np.testing.assert_array_equal(got[name], values[indices], strict=True)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_no_dofs(level, tmp_path):
    from neuron_sim.solver.cg import cg_history_direction as history
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    kernel = history.build(model)
    assert kernel.shapes == () and kernel.output_names == ('beta',)
    if level == 'nki':
        with _testing.simulator_only():
            beta, = kernel.simulate_batch()
    else:
        (beta,), _, _ = compile_program(kernel, (), tmp_path)
    np.testing.assert_array_equal(beta, np.zeros((128, 1, 1, 1), np.float32), strict=True)
