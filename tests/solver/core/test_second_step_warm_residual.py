"""second_step_warm_residual: the warm-start row residual of the second solver step on two consecutive Euler snapshots."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common import reference as _solver
from tests.support.cases.cases import CASES, rebuild


def _snapshots(recipe):
    mjm, source = rebuild(recipe)
    model = loader.put_model(mjm).cast(np.float32)
    mujoco.mj_step(mjm, source)
    first = loader.put_data(mjm, [source], model, np.float32)
    mujoco.mj_step1(mjm, source)
    mujoco.mj_fwdActuation(mjm, source)
    mujoco.mj_fwdAcceleration(mjm, source)
    assert not source.warning.number.any() and (source.contact.efc_address >= 0).any()
    expected = np.empty(source.nefc)
    mujoco.mj_mulJacVec(mjm, source, expected, source.qacc_warmstart)
    expected -= source.efc_aref
    second = loader.put_data(mjm, [source], model, np.float32)
    slots = layout_constraint._destinations(mjm, source, model, layout_constraint.make_constraint_layout(model))
    np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(second.efc_active[0]))
    return model, first, second, slots, expected


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                     pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('recipe', CASES, ids=lambda recipe: recipe.label())
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_warm_residual(recipe, nenv, compiled, tmp_path):
    from neuron_sim.solver.core import second_step_warm_residual as device
    from tests.support import kernel_contract_checks as _testing

    model, first, second, slots, expected = _snapshots(recipe)
    name = Path(recipe.xml).stem
    segment = 'solve_' + recipe.solver.name.removeprefix('mjSOL_').lower() + '@training'
    numpy_ref = _solver.init_context(model, second, second.qacc_warmstart).Jaref[0, slots]
    group = (nenv + 127) // 128
    kernel = device.build(model, group)
    stale = name == 'boxstack' and nenv > 1
    if stale:
        np.testing.assert_array_equal(first.efc_active, second.efc_active)
    args = []
    for field, shape, dtype in zip(kernel.reads, kernel.shapes, kernel.dtypes, strict=True):
        packed = np.zeros(shape, dtype=dtype)
        batch = packed.reshape(128 * group, -1)
        batch[:nenv] = getattr(second, field).reshape(-1)
        if stale and field in ('efc_J', 'efc_aref'):
            batch[1] = getattr(first, field).reshape(-1)
        if field == 'efc_aref':
            batch[:nenv, ~second.efc_active[0]] = 13
        args.append(packed)

    if compiled:
        from tests.support.compiled import compile_trn2

        neff, actual = compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            actual = kernel.simulate_batch(*args)

    assert actual.shape == (128, group, second.efc_active.shape[1], 1)
    residual = actual.reshape(128 * group, -1)
    assert not np.any(residual[nenv:]) and not np.any(residual[:nenv, ~second.efc_active[0]])
    valid = np.arange(nenv) != (1 if stale else -1)
    current = residual[:nenv][valid][:, slots]
    testing.assert_fields({'Jaref': current}, {'Jaref': np.broadcast_to(expected, current.shape)},
                          segment, name, np.float32)
    _testing.assert_kernel_fields(segment, name, {'Jaref': current}, {'Jaref': np.broadcast_to(numpy_ref, current.shape)})
    if stale:
        with pytest.raises(AssertionError, match='Jaref:'):
            testing.assert_fields({'Jaref': residual[1, slots]}, {'Jaref': expected}, segment, name, np.float32)
