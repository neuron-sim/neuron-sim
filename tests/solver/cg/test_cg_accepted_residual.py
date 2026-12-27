"""cg_accepted_residual: the accepted CG point advanced along the search and its row residual."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, loader
from tests.support import fixtures as testing
from neuron_sim.types import make_data_class
from tests.constraint.core.test_efc_jac import compile_program
from neuron_sim.solver.cg.cg_apply_step import apply_step
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope
from neuron_sim.solver.core.solver_common.reference import init_context


def advance(model, data, alpha):
    start = init_context(model, data, data.qacc_smooth)
    slope = search_row_slope(data.efc_J, data.efc_active, data.qvel)
    qacc, residual = apply_step(start.qacc, start.Jaref, data.qvel, slope, alpha)
    return qacc, residual, start.Jaref


def rebuild(source, qacc):
    return source.efc_J.reshape(source.nefc, qacc.size) @ qacc.astype(np.float64) - source.efc_aref


def compare(actual, expected, dtype):
    testing.assert_fields({'Jaref': actual}, {'Jaref': expected}, 'solve_cg@training', 'constraints', dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('steps', [(0., 0.5), (0.5, 0.)], ids=['hold-first', 'hold-second'])
def test_reference_accepted_residual(dtype, steps):
    mjm = testing.model('constraints')
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG
    assert not mujoco.mj_isSparse(mjm)
    sources = testing.staged(mjm, testing.states(mjm, 2), 'mj_fwdPosition', 'mj_fwdVelocity',
                             'mj_fwdActuation', 'mj_fwdAcceleration')
    model = loader.put_model(mjm).cast(dtype)
    layout = layout_constraint.make_constraint_layout(model)
    data = loader.put_data(mjm, sources, model, dtype)
    assert np.any(data.qvel[0] != data.qvel[1])
    alpha = np.asarray(steps, dtype=dtype)
    qacc, residual, initial = advance(model, data, alpha)
    assert qacc.dtype == residual.dtype == dtype

    for lane, source in enumerate(sources):
        slots = layout_constraint._destinations(mjm, source, model, layout)
        np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(data.efc_active[lane]))
        start = source.qacc_smooth.astype(dtype)
        direction = source.qvel.astype(dtype)
        expected_qacc = start + alpha[lane] * direction
        np.testing.assert_array_equal(qacc[lane], expected_qacc, strict=True)
        accepted = rebuild(source, qacc[lane])
        compare(residual[lane, slots], accepted, dtype)
        if alpha[lane] == 0:
            np.testing.assert_array_equal(residual[lane, slots], initial[lane, slots], strict=True)
        else:
            assert np.any(residual[lane, slots] != initial[lane, slots])

        wrong_step = rebuild(source, start + alpha[1 - lane] * direction)
        with pytest.raises(AssertionError, match='Jaref:'):
            compare(wrong_step.astype(dtype), accepted, dtype)

        single = loader.put_data(mjm, [source], model, dtype)
        single_qacc, single_residual, _ = advance(model, single, alpha[lane:lane + 1])
        np.testing.assert_array_equal(single_qacc[0], qacc[lane], strict=True)
        compare(residual[lane, slots], single_residual[0, slots], dtype)


def execute(kernel, fields, level, folder):
    from tests.support import kernel_contract_checks as _testing

    batch = make_data_class(fields)(nenv=len(fields['alpha']), dtype=np.float32, **fields)
    args, = kernel.batches(batch)
    if level == 'nki':
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        outputs, _, counts = compile_program(kernel, args, folder)
    return {name: array.reshape(128 * kernel.G, -1)[:batch.nenv]
            for name, array in zip(kernel.output_names, outputs, strict=True)}


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_accepted_residual(nenv, level, tmp_path):
    from neuron_sim.solver.cg import cg_accepted_residual as device
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model('constraints')
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG
    sources = testing.staged(mjm, testing.states(mjm, 2), 'mj_fwdPosition', 'mj_fwdVelocity',
                             'mj_fwdActuation', 'mj_fwdAcceleration')
    model = loader.put_model(mjm).cast(np.float32)
    layout = layout_constraint.make_constraint_layout(model)
    env = np.arange(nenv)
    snapshot = (env // 4) % len(sources)
    data = loader.put_data(mjm, [sources[index] for index in snapshot], model, np.float32)
    proposed = np.where(env % 4 < 2, np.float32(.25), np.float32(.75))
    alpha = np.where(env % 2 == 0, proposed, np.float32(0))
    fields = dict(qacc=data.qacc_smooth, search=data.qvel, alpha=alpha, efc_active=data.efc_active,
                  efc_J=np.where(data.efc_active[..., None], data.efc_J, np.float32(9)),
                  efc_aref=np.where(data.efc_active, data.efc_aref, np.float32(-7)))
    kernel = device.build(model, (nenv + 127) // 128)
    got = execute(kernel, fields, level, tmp_path)
    qacc, residual, _ = advance(model, data, alpha)
    _testing.assert_kernel_fields('solve_cg@training', 'constraints', got, dict(qacc=qacc, Jaref=residual))
    np.testing.assert_array_equal(got['Jaref'][~data.efc_active], 0)
    max_error = 0.
    for index in np.unique(snapshot):
        source = sources[index]
        slots = layout_constraint._destinations(mjm, source, model, layout)
        for step in np.unique(alpha[snapshot == index]):
            lanes = (snapshot == index) & (alpha == step)
            if step == 0:
                np.testing.assert_array_equal(got['qacc'][lanes], fields['qacc'][lanes], strict=True)
            actual = got['Jaref'][lanes][:, slots]
            expected = np.stack([rebuild(source, committed) for committed in got['qacc'][lanes]])
            compare(actual, expected, np.float32)
            max_error = max(max_error, np.max(abs(actual - expected)))
            for wrong in ([0.] if step else np.unique(proposed[lanes])):
                trial = fields['qacc'][lanes] + np.float32(wrong) * fields['search'][lanes]
                stale = np.stack([rebuild(source, candidate) for candidate in trial])
                with pytest.raises(AssertionError, match='Jaref:'):
                    compare(stale.astype(np.float32), expected, np.float32)
    if nenv >= 4:
        for name in kernel.writes:
            np.testing.assert_array_equal(got[name][1], got[name][3], strict=True)
        assert np.any(got['Jaref'][0] != got['Jaref'][2])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('body', ['', '<body><joint/><geom size=".1"/></body>'], ids=['empty', 'no-rows'])
def test_empty_layout(body, level, tmp_path):
    from neuron_sim.solver.cg import cg_accepted_residual as device

    mjm = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{body}</worldbody></mujoco>')
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [mujoco.MjData(mjm)], model, np.float32)
    fields = dict(qacc=data.qacc + 1., search=data.qacc + 4., alpha=np.array([.5], np.float32),
                  efc_J=data.efc_J, efc_aref=data.efc_aref, efc_active=data.efc_active)
    got = execute(device.build(model), fields, level, tmp_path)
    if model.nv:
        assert set(got) == {'qacc'}
        np.testing.assert_array_equal(got['qacc'], data.qacc + 3., strict=True)
    else:
        assert set(got) == {'_empty'}
        np.testing.assert_array_equal(got['_empty'], 0.)
