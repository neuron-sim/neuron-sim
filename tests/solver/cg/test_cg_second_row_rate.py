"""cg_second_row_rate: the row rate of the second CG direction, J times the search, against MuJoCo C and the NumPy reference."""


import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.cg.cg_next_search_input import cg_next_search_input
from tests.constraint.core.test_efc_jac import compile_program
from tests.support.cases.cg_direction_cases import DirectionInputs, direction_cases, reference_direction
from tests.solver.linesearch.test_search_row_slope import XML, jac_vec


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_second_row_rate(nenv, level, tmp_path, tolerances_extra):
    from neuron_sim.solver.cg import cg_second_row_rate as device
    from tests.support import kernel_contract_checks as _testing

    from tests.support.mujoco_reference import metrics

    mjm = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(mjm).cast(np.float32)
    group = (nenv + 127) // 128
    kernel = device.build(model, group)
    states = []
    names = []
    for env in range(nenv):
        state = mujoco.MjData(mjm)
        state.eq_active[:] = (1, 0) if env == nenv - 1 else ((0, 1), (1, 0), (0, 0), (1, 1))[env % 4]
        mujoco.mj_forward(mjm, state)
        states.append(state)
        names.append('ordinary' if env == nenv - 1 or env % 3 else 'restart')
    data = loader.put_data(mjm, states, model, np.float32)
    jac = np.where(data.efc_active[..., None], data.efc_J, np.float32(8))
    history = DirectionInputs(*(np.pad(field, ((0, 0), (0, 1))) for field in direction_cases(names, np.float32)))
    lanes = np.arange(group * 128) % nenv
    bounds = tolerances_extra.lookup('solve_cg@training', 'Jaref', 'float32')

    def checked(label):
        fields = (jac, data.efc_active.astype(np.int32)[..., None],
                  *(getattr(history, name)[..., None] for name in kernel.reads[2:]))
        args = tuple(field[lanes].reshape(shape) for field, shape in zip(fields, kernel.shapes, strict=True))
        if level == 'nki':
            with _testing.simulator_only():
                output = kernel.simulate_batch(*args)
        else:
            output, _, _ = compile_program(kernel, args, tmp_path / label)
        assert output.shape == (128, group, jac.shape[1], 1)
        actual = output.reshape(-1, jac.shape[1])[:nenv]
        dy, _, direction = reference_direction(history)
        expected = cg_next_search_input(jac, data.efc_active, history.search, dy < mujoco.mjMINVAL,
                                        history.Mgrad, direction)
        np.testing.assert_array_equal(actual, expected, strict=True)
        base = np.array([1, 0.5, -2], np.float32)
        start = np.zeros_like(expected)
        end = np.zeros(expected.shape, np.float64)
        for env, state in enumerate(states):
            start[env, state.efc_id] = jac_vec(mjm, state, base) - state.efc_aref
            end[env, state.efc_id] = jac_vec(mjm, state, base + direction[env]) - state.efc_aref
        result = metrics.check_array('Jaref', start + actual, end, *bounds, np.float32)
        assert result.ok, result.line()
        np.testing.assert_array_equal(start + actual, end)
        np.testing.assert_array_equal(actual[~data.efc_active], 0)
        assert np.any(actual[-1, states[-1].efc_id] != jac_vec(mjm, states[-1], history.search[-1]))
        return actual

    before = checked('before')
    history.gradold[-1, 1] = history.grad[-1, 1]
    history.Mgradold[-1, 1] = history.Mgrad[-1, 1]
    after = checked('after')
    assert np.any(before[-1] != after[-1])
    np.testing.assert_array_equal(before[:-1], after[:-1], strict=True)
