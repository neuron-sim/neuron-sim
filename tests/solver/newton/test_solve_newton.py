# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver_test.py (MuJoCo 4.1.0).
# Changes: batched C and analytic references.
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.primitives.support.static import mass_indices
from neuron_sim.runtime import flags, layout, loader
from neuron_sim.runtime.flags import bit, counter_index
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.core.solver_common.static import cone_rows
from neuron_sim.solver.linesearch.solver_linesearch import reference as public
from neuron_sim.solver.newton.solve_newton import reference as solver
from neuron_sim.solver.newton.solve_newton import reference as numpy_ref
from neuron_sim.solver.newton.solve_newton.static import BINDING
from neuron_sim.types import DisableBit
from tests.runtime.test_newton_stop_replay_reference import assert_newton_stop_replay, make_newton_stop_replay
from tests.solver.core.test_solver_common import MODELS, run_wrapper
from tests.solver.linesearch.test_newton_accepted_improvement_stop import friction_case
from tests.solver.linesearch.test_newton_linesearch_budget import problem
from tests.support import fixtures as testing
from tests.support.mujoco_reference import adapters
from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import mjref
from tests.support.mujoco_reference import runner
from tests.support.mujoco_reference import segments

STAGES = ('mj_forward',)
SMALL = 'quadratic_frictionloss'


def _case(name, point):
    return runner.build_case(segments.get('solve_newton'), name, mjref.model_files(name)[0],
                             variant=point, seed=0, group=0, nenv=7)


@pytest.mark.parametrize('name', ['humanoid', 'constraints'])
@pytest.mark.parametrize('point', ['training', 'validation'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_segment(name, point, dtype):
    case = _case(name, point)
    got, blocked = runner.execute(adapters.EngineAdapter(), case, dtype)
    results = runner.compare(case, got, metrics.Tolerances.load(), dtype.__name__, dtype.__name__, blocked)
    assert results and all(row.ok for row in results), [row.line() for row in results if not row.ok]
    assert set(solver.BINDING.writes) == {*case.seg.writes, 'efc_force', 'solver_niter', 'flags', 'overflow_count'}
    assert set(solver.BINDING.writes) <= got.keys()
    forces = [mjref.solver_diagnostics(case.mjm_e, source, accel.astype(np.float64))['qfrc_constraint']
              for source, accel in zip(case.inputs, got['qacc'], strict=True)]
    expected = {'qfrc_constraint': np.stack(forces)}
    if point == 'training':
        expected['solver_niter'] = np.full(case.nenv, 8)
    testing.assert_fields(got, expected, case.key, name, dtype)


def test_humanoid_training_budget(monkeypatch, record_property):
    case = _case('humanoid', 'training')
    model = loader.put_model(case.mjm_e)
    data = loader.put_data(case.mjm_e, case.inputs, model)
    reference = testing.staged(case.mjm_e, case.inputs, 'mj_fwdConstraint')
    budget = model.opt.ls_iterations
    assert budget == 4
    prepare = public._prepare
    rounds = []

    def recording(*args):
        evaluate, gauss = prepare(*args)
        trials = [[] for _ in case.inputs]
        rounds.append(trials)

        def probe(alpha, env=slice(None)):
            point = evaluate(alpha, env)
            for lane, step, change in zip(np.arange(case.nenv)[env], point.alpha, point.cost, strict=True):
                trials[lane].append((float(step), float(change)))
            return point

        return probe, gauss

    monkeypatch.setattr(public, '_prepare', recording)
    ctx = solver.init(model, data)
    inertia = data.M[:, mass_indices(model)[2]].sum(axis=1)
    for index in range(8):
        start = ctx
        ctx = solver.iteration(model, data, start)
        assert len(rounds) == index + 1
        np.testing.assert_array_equal(ctx.qacc, start.qacc + ctx.alpha[:, None] * start.search)
        for lane, trials in enumerate(rounds[-1]):
            adopted = (float(ctx.alpha[lane]), float(-ctx.improvement[lane]))
            record_property(f'round_{index + 1}_env_{lane}', str((budget, trials, adopted)))
            assert len(trials) <= budget
            assert adopted in trials if trials else adopted == (0., 0.)
        stats = reference[0].solver[index]
        assert len(rounds[-1][0]) == stats.neval
        testing.assert_fields({'solver_cost': ctx.improvement[0] / inertia[0]}, {'solver_cost': stats.improvement},
                              case.key, case.model)


@pytest.mark.parametrize('budget', [2, 3, 4])
def test_adjacent_budgets(budget):
    _, mjm, source, _, _ = problem(budget, False)
    solved, = testing.staged(mjm, [source], 'mj_fwdConstraint')
    mjm.opt.iterations = 100
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [source], model)
    step = solver.iteration(model, data, solver.init(model, data))
    assert step.alpha.item() == (0 if budget == 2 else 1 / 3)
    testing.assert_fields({'qacc': step.qacc[0], 'efc_force': step.efc_force[0], 'solver_cost': step.improvement[0]},
                          {'qacc': solved.qacc, 'efc_force': solved.efc_force,
                           'solver_cost': solved.solver[0].improvement if solved.solver_niter[0] else 0.},
                          'solve_newton@validation')
    result = solver.run(model, data)
    reference = loader.put_data(mjm, testing.staged(mjm, [source], 'mj_fwdConstraint'), model)
    fields = ('qacc', 'qfrc_constraint', 'efc_force', 'solver_niter')
    testing.assert_fields({key: getattr(result, key) for key in fields},
                          {key: getattr(reference, key) for key in fields}, 'solve_newton@validation')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_accepted_not_last(dtype):
    model, data, _ = friction_case(dtype)
    data = data.replace(qacc_warmstart=data.qacc_smooth)
    result = solver.run(model, data)
    np.testing.assert_array_equal(result.solver_niter, [2])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_frozen_solution(dtype):
    model, data, expected = make_newton_stop_replay(dtype)
    result = solver.run(model, data)
    assert_newton_stop_replay({key: getattr(result, key) for key in expected}, expected, dtype)


def _assert_solution(result, mjm, model, sources, name, point='validation'):
    solved = testing.staged(mjm, sources, 'mj_fwdConstraint')
    for accel, source in zip(result.qacc, solved, strict=True):
        jac_accel = np.empty(source.nefc)
        mujoco.mj_mulJacVec(mjm, source, jac_accel, accel.astype(np.float64, copy=False))
        mujoco.mj_constraintUpdate(mjm, source, jac_accel - source.efc_aref, None)
    reference = loader.put_data(mjm, solved, model)
    outputs = ('qacc', 'qfrc_constraint', 'efc_force')
    testing.assert_fields({key: getattr(result, key) for key in outputs},
                          {key: getattr(reference, key) for key in outputs}, f'solve_newton@{point}', name,
                          result.qacc.dtype)


def _identity_problem(mjm, dtype, nenv=5):
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, testing.staged(mjm, testing.states(mjm, nenv), *STAGES), model, dtype)
    inputs = {name: np.zeros_like(getattr(data, name)) for name in
              ('M', 'efc_J', 'efc_D', 'efc_aref', 'efc_active', 'qacc_smooth', 'qacc_warmstart', 'qfrc_smooth')}
    inputs['M'][:, mass_indices(model)[2]] = 1
    return model, data.replace(**inputs)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('offset', [0, 16384])
def test_single_iteration(dtype, offset):
    mjm = testing.model('constraints')
    mjm.opt.iterations = 1
    model, data = _identity_problem(mjm, dtype)
    data.efc_J[:, 1, 0] = 1
    data.efc_aref[:, :2] = [offset, 1]
    data.efc_D[:, :2] = 1
    data.efc_active[:, :2] = True
    result = solver.run(model, data)
    expected = np.zeros_like(data.qacc)
    expected[:, 0] = 0.5
    testing.assert_fields({'qacc': result.qacc}, {'qacc': expected}, 'solve_newton@validation', 'constraints', dtype)
    np.testing.assert_array_equal(result.solver_niter, 1)


@pytest.mark.parametrize('iterations,tolerance', [(100, 1e-8), (0, 1e-8), (8, 0)])
def test_mask_and_diagnostics(iterations, tolerance):
    mjm = testing.model('constraints')
    mjm.opt.iterations, mjm.opt.tolerance = iterations, tolerance
    model, data = _identity_problem(mjm, np.float64)
    data.qacc_warmstart[:, 0] = [.5, 0, 2, .5, -1]
    data.efc_J[:, 0, 0] = data.efc_aref[:, 0] = data.efc_D[:, 0] = 1
    data.efc_active[:, 0] = True
    data.M[3, mass_indices(model)[2][-1]] = -1
    data.flags[:] = 1
    data.overflow_count[:] = 3
    optimal = data.qacc_warmstart[:, 0] == .5
    result = solver.run(model, data)
    missed = ~optimal & (iterations == 0)
    expected_flags = data.flags | (missed.astype(data.flags.dtype) << flags.bit('SOLVER_NOT_CONVERGED'))
    expected_flags[3] |= 1 << flags.bit('SOLVER_NOT_SPD')
    expected_counts = np.full_like(data.overflow_count, 3)
    expected_counts[:, flags.counter_index('solver_not_converged')] += missed
    np.testing.assert_array_equal(result.flags, expected_flags)
    np.testing.assert_array_equal(result.overflow_count, expected_counts)
    np.testing.assert_array_equal(result.solver_niter, ~optimal if iterations == 100 else iterations)
    np.testing.assert_array_equal(data.flags, 1)
    np.testing.assert_array_equal(data.overflow_count, 3)
    expected = np.zeros_like(data.qacc)
    expected[:, 0] = np.where(missed, 0, .5)
    testing.assert_fields({'qacc': result.qacc}, {'qacc': expected}, 'solve_newton@validation', 'constraints')


@pytest.mark.parametrize('disabled', [False, True])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_warmstart_selection(disabled, dtype, monkeypatch):
    mjm = testing.model('constraints')
    mjm.opt.iterations = 1
    if disabled:
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_WARMSTART
    model, data = _identity_problem(mjm, dtype)
    data.qacc_warmstart[:, 0] = [.5, 1, 2, 0, -.5]
    data.efc_J[:, 0, 0] = data.efc_aref[:, 0] = data.efc_D[:, 0] = 1
    data.efc_active[:, 0] = True
    ctx = solver.init(model, data)
    np.testing.assert_array_equal(ctx.qacc[:, 0], [0 if disabled else .5, 0, 0, 0, 0])
    search = solver.linesearch_result
    calls = []

    def record_search(*args):
        refreshed, alpha, change = search(*args)
        calls.append((alpha, change))
        return refreshed, alpha, change

    with monkeypatch.context() as patch:
        patch.setattr(solver, 'linesearch_result', record_search)
        step = solver.iteration(model, data, ctx)
    (alpha, change), = calls
    assert step.alpha.dtype == step.improvement.dtype == dtype
    np.testing.assert_array_equal(step.alpha, alpha)
    np.testing.assert_array_equal(step.improvement, -change)
    expected = np.array([.25 if disabled else 0, .25, .25, .25, .25])
    np.testing.assert_array_equal(step.alpha > 0, expected > 0)
    np.testing.assert_array_equal(step.alpha[expected == 0], 0)
    np.testing.assert_array_equal(np.sign(step.improvement), np.sign(expected))
    testing.assert_fields({'solver_cost': step.improvement}, {'solver_cost': expected},
                          'solve_newton@validation', 'constraints', dtype)
    np.testing.assert_array_equal(solver.run(model, data).solver_niter, 1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_elliptic_hessian_small_tangent(dtype):
    mjm = testing.model('boxstack', 1)
    mjm.opt.impratio = 1
    model, data = _identity_problem(mjm, dtype, nenv=3)
    cones = cone_rows(model)
    rows = cones.rows[0, cones.valid[0]]
    tangent = np.array([1e-6, 1e-12, 1e-17], dtype=dtype)
    data.contact_friction[:] = 1
    data.efc_D[:, rows] = 2
    data.efc_active[:, rows] = True
    data.efc_J[:, rows, :len(rows)] = np.eye(len(rows), dtype=dtype)
    data.efc_aref[:, rows[0]] = tangent / 2
    data.efc_aref[:, rows[1]] = -tangent
    ctx = solver.init(model, data)
    block = np.diag([1., 1., *([1.5] * (len(rows) - 2))])
    block[0, 1] = block[1, 0] = -1
    np.testing.assert_array_equal(ctx.h[:, 0, :len(rows), :len(rows)], np.broadcast_to(block, (3, *block.shape)))
    expected = np.zeros_like(data.qacc)
    expected[:, :2] = [.5, -.5]
    testing.assert_fields({'qacc': ctx.search / tangent[:, None]}, {'qacc': expected},
                          'solve_newton@validation', 'boxstack', dtype)


@pytest.mark.parametrize('iterations', [1, 2])
@pytest.mark.parametrize('cone', [mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtCone.mjCONE_ELLIPTIC])
def test_keyframes(cone, iterations):
    mjm = testing.model('constraints')
    mjm.opt.cone, mjm.opt.iterations = cone, iterations
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
    model = loader.put_model(mjm)
    sources = testing.states(mjm, mjm.nkey)
    for key, source in enumerate(sources):
        mujoco.mj_resetDataKeyframe(mjm, source, key)
        mujoco.mj_step(mjm, source)
    sources = testing.staged(mjm, sources, *STAGES)
    data = loader.put_data(mjm, sources, model)
    _assert_solution(solver.run(model, data), mjm, model, sources, 'constraints')


@pytest.mark.parametrize('condim', [3, 4, 6])
@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
def test_condim(condim, cone):
    mjm = mujoco.MjModel.from_xml_string(f'''
        <mujoco><option cone="{cone}"/><worldbody>
          <geom type="plane" size="1 1 .1" condim="1"/>
          <body pos="0 0 .09"><freejoint/><geom size=".1" condim="{condim}"/></body>
        </worldbody></mujoco>''')
    model = loader.put_model(mjm)
    sources = testing.staged(mjm, testing.states(mjm, 1), *STAGES)
    np.testing.assert_array_equal(sources[0].contact.dim, [condim])
    data = loader.put_data(mjm, sources, model)
    _assert_solution(solver.run(model, data), mjm, model, sources, '*')


@pytest.mark.parametrize('point,dtype', [('validation', np.float64), ('training', np.float32),
                                         ('training', np.float64)])
def test_quad_frictionloss(point, dtype):
    mjm = testing.model('quadratic_frictionloss')
    if point == 'training':
        mjm.opt.iterations, mjm.opt.tolerance = 8, 0
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
    source = mujoco.MjData(mjm)
    mujoco.mj_resetDataKeyframe(mjm, source, 0)
    sources = testing.staged(mjm, [source], *STAGES)
    friction = sources[0].efc_type == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
    assert np.any(sources[0].efc_state[friction] == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype)
    result = solver.run(model, data)
    if point == 'training':
        np.testing.assert_array_equal(result.solver_niter, 8)
    _assert_solution(result, mjm, model, sources, 'quadratic_frictionloss', point)


@pytest.mark.parametrize('name,index', [('humanoid', 0), ('constraints', 0), ('boxstack', 0), ('boxstack', 1),
                                        ('quadratic_frictionloss', 0)])
def test_reference_validation(name, index):
    mjm = testing.model(name, index)
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
    mjm.opt.iterations = 100
    mjm.opt.tolerance = 1e-8
    model = loader.put_model(mjm)
    sources = testing.staged(mjm, testing.states(mjm, 5), 'mj_forward')
    data = loader.put_data(mjm, sources, model)
    mjm.opt.tolerance = 1e-12
    _assert_solution(solver.run(model, data), mjm, model, sources, name)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_force_at_rounded_acceleration(dtype):
    mjm = testing.model('constraints')
    mjm.opt.iterations = 1
    model, data = _identity_problem(mjm, dtype, nenv=1)
    smooth = dtype(2 ** (np.finfo(dtype).nmant + 2))
    data.qacc_smooth[:, 0] = data.qfrc_smooth[:, 0] = smooth
    data.efc_active[:, 0] = True
    data.efc_J[:, 0, 0] = data.efc_D[:, 0] = 1
    data.efc_aref[:, 0] = smooth - 2
    result = solver.run(model, data)
    np.testing.assert_array_equal(result.qacc[:, 0], smooth)
    np.testing.assert_array_equal(result.efc_force[:, 0], -2)
    np.testing.assert_array_equal(result.qfrc_constraint[:, 0], -2)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_initial_gradient_uses_environment_inertia(dtype):
    mjm = testing.model('constraints')
    mjm.opt.iterations, mjm.opt.tolerance = 2, 1e-8
    model, data = _identity_problem(mjm, dtype, nenv=2)
    data.M[1] *= 4
    data.efc_J[:, 0, 0] = data.efc_D[:, 0] = 1
    data.efc_active[:, 0] = True
    data.efc_aref[:, 0] = 2 * model.nv * mjm.opt.tolerance
    result = solver.run(model, data)
    np.testing.assert_array_equal(result.solver_niter, [1, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_initial_small_gradient_requires_small_decrement(dtype):
    mjm = testing.model('constraints')
    mjm.opt.iterations, mjm.opt.tolerance = 2, 1e-8
    model, data = _identity_problem(mjm, dtype, nenv=2)
    data.M[0, mass_indices(model)[2][0]] = 1e-10
    data.efc_J[:, 0, 0] = 1
    data.efc_D[:, 0] = 1e-10
    data.efc_aref[:, 0] = 1000
    data.efc_active[:, 0] = True
    result = solver.run(model, data)
    np.testing.assert_array_equal(result.solver_niter, [1, 0])
    expected = np.zeros_like(data.qacc)
    expected[0, 0] = 500
    testing.assert_fields({'qacc': result.qacc}, {'qacc': expected}, 'solve_newton@validation', 'constraints', dtype)


@pytest.mark.parametrize('steps,iteration,decrement_small', [(0, 2, True), (21, 7, False)])
def test_rounded_cost_does_not_freeze_environment(steps, iteration, decrement_small):
    mjm = testing.model('constraints')
    mjm.opt.iterations, mjm.opt.tolerance = 100, 1e-8
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
    model = loader.put_model(mjm).cast(np.float32)
    sources = testing.states(mjm, 7, seed=13)
    for _ in range(steps):
        for source in sources:
            mujoco.mj_step(mjm, source)
    sources = testing.staged(mjm, sources, *STAGES)
    data = loader.put_data(mjm, sources, model, np.float32)
    ctx = solver.init(model, data)
    for _ in range(iteration):
        prev = ctx
        ctx = solver.iteration(model, data, prev)
    threshold = mjm.opt.tolerance * data.M[:, mass_indices(model)[2]].sum(axis=1)
    decrement = 0.5 * (ctx.grad * ctx.Mgrad).sum(axis=1)
    witness = ((ctx.cost == prev.cost) & (ctx.improvement >= threshold) &
               (np.linalg.norm(ctx.grad, axis=1) >= threshold) & ((decrement < threshold) == decrement_small))
    assert np.any(witness)
    result = solver.run(model, data)
    if decrement_small:
        np.testing.assert_array_equal(result.solver_niter[witness], iteration)
    else:
        assert np.all(result.solver_niter[witness] > iteration)
    mjm.opt.tolerance = 1e-12
    _assert_solution(result, mjm, model, sources, 'constraints')


def compare(model, data, got, name=SMALL):
    from tests.support import kernel_contract_checks as _testing

    want = numpy_ref.run(model, data)
    point = 'validation' if model.opt.tolerance else 'training'
    actual = {field: getattr(got, field) for field in BINDING.writes}
    expected = {field: getattr(want, field) for field in BINDING.writes}
    _testing.assert_kernel_fields(f'solve_newton@{point}', name, actual, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('name,index', MODELS)
@pytest.mark.parametrize('point', ['training', 'validation'])
def test_operating_points(name, index, point, monkeypatch, record_property):
    from tests.support.mujoco_reference import adapters
    from tests.support.mujoco_reference import kernel_compare
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import runner
    from tests.support.mujoco_reference import segments

    case = runner.build_case(segments.get('solve_newton'), name, mjref.model_files(name)[index],
                             variant=point, nenv=7, opt={'ls_iterations': 4})
    adapter = adapters.EngineAdapter()
    want, _ = runner.execute(adapter, case, 'float32', 'reference')
    got, blocked = runner.execute(adapter, case, 'float32', 'sim')
    tolerances = metrics.Tolerances.load()
    checks = kernel_compare.kernel_vs_reference(case, got, want, tolerances)
    checks += runner.compare(case, got, tolerances, 'float32', 'float32', blocked)
    assert checks and all(row.ok for row in checks), [row.line() for row in checks if not row.ok]
    for key in BINDING.writes:
        record_property(key, float(np.max(np.abs(got[key] - want[key]), initial=0)))
    if point == 'training':
        np.testing.assert_array_equal(got['solver_niter'], 8)
        np.testing.assert_array_equal(got['solver_niter'], want['solver_niter'])
    else:
        assert np.all((got['solver_niter'] >= 0) & (got['solver_niter'] <= 100))
    for key in ('flags', 'overflow_count'):
        np.testing.assert_array_equal(got[key], want[key])


@pytest.mark.compiled
def test_kernel_validation(tmp_path):
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    model, data, reference = make_newton_stop_replay(np.float32)
    batch = layout._select(data, np.arange(128) % 2, 128)
    got = run_wrapper(solve_newton.build(model), batch, 'compiled', tmp_path)
    compare(model, batch, got)
    np.testing.assert_array_equal(got.solver_niter, np.tile(reference['solver_niter'], 64))


@pytest.mark.simulator
def test_chunked():
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    model, data, _ = make_newton_stop_replay(np.float32)
    model = replace(model, opt=replace(model.opt, iterations=9, ls_iterations=9))
    got = solve_newton.build(model).simulate(data)
    split = solve_newton.build(model, chunk_size=2).simulate(data)
    compare(model, data, got)
    for name in BINDING.writes:
        np.testing.assert_array_equal(getattr(got, name), getattr(split, name))


@pytest.mark.simulator
def test_line_search_pieces_after_capacity_error(monkeypatch):
    """A build that does not fit is rebuilt with the line search's plain rows in 24-row pieces: same results."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as line_search
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model('humanoid')

    def problem():
        model = loader.put_model(mjm).cast(np.float32)
        return model, loader.put_data(mjm, testing.staged(mjm, testing.states(mjm, 5), 'mj_forward'), model,
                                      np.float32)

    model, data = problem()
    plain = make_constraint_layout(model).nefc_max - int(cone_rows(model).valid.sum())
    assert plain > 24, plain
    one_piece = solve_newton.build(model)
    with _testing.simulator_only():
        whole = one_piece.simulate(data)

    attempts = []
    build_once = solve_newton._build_once

    def tight(*args, **kwargs):
        attempts.append(line_search._PLAIN_IN_ONE_PIECE.get())
        if attempts[-1]:
            raise _conv.CapacityError('one piece does not fit')
        return build_once(*args, **kwargs)

    monkeypatch.setattr(solve_newton, '_build_once', tight)
    model, data = problem()
    in_pieces = solve_newton.build(model)
    with _testing.simulator_only():
        pieces = in_pieces.simulate(data)
    assert attempts == [True, False]
    assert sum(in_pieces.instructions.values()) > sum(one_piece.instructions.values())
    assert line_search._PLAIN_IN_ONE_PIECE.get()
    compare(model, data, pieces, 'humanoid')
    for name in BINDING.writes:
        np.testing.assert_array_equal(getattr(pieces, name), getattr(whole, name), err_msg=name)


@pytest.mark.simulator
@pytest.mark.parametrize('iterations,disabled', [(0, False), (0, True), (1, True)])
def test_start_and_diagnostics(iterations, disabled):
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model('constraints')
    mjm.opt.iterations, mjm.opt.ls_iterations = iterations, 4
    if disabled:
        mjm.opt.disableflags |= DisableBit.WARMSTART
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, testing.staged(mjm, testing.states(mjm, 5), 'mj_forward'), model, np.float32)
    for name in ('M', 'efc_J', 'efc_D', 'efc_aref', 'efc_active', 'qacc_warmstart', 'qacc_smooth', 'qfrc_smooth'):
        getattr(data, name).fill(0)
    data.M[:, mass_indices(model)[2]] = 1
    data.M[3, mass_indices(model)[2][-1]] = -1
    data.qacc_warmstart[:, 0] = [.5, 0, 2, .5, -1]
    data.efc_J[:, 0, 0] = data.efc_D[:, 0] = data.efc_aref[:, 0] = 1
    data.efc_active[:, 0] = True
    data.flags[:] = (1 << 29) | 1
    data.overflow_count[:] = (1 << 25) + 1
    with _testing.simulator_only():
        got = solve_newton.build(model).simulate(data)
    compare(model, data, got, 'constraints')
    assert got.flags[3] & (1 << bit('SOLVER_NOT_SPD'))
    if iterations == 0:
        missed = (data.qacc_warmstart[:, 0] != .5) | disabled
        column = counter_index('solver_not_converged')
        np.testing.assert_array_equal(got.overflow_count[:, column], data.overflow_count[:, column] + missed)
    else:
        np.testing.assert_array_equal(got.solver_niter, 1)


@pytest.mark.simulator
def test_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding('solve_newton', 'humanoid')


@pytest.mark.simulator
def test_binding_and_capacity():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton
    from tests.support import kernel_contract_checks as _testing

    assert solve_newton.BINDING is numpy_ref.BINDING is BINDING
    assert _testing.check_capacity('solve_newton', 'humanoid', 4) > 0
    model = loader.put_model(testing.model('constraints'))
    with pytest.raises(_conv.CapacityError, match=r'nv=.*nefc_max=.*W=.*available=.*max_contact_points'):
        solve_newton.build(model, 64)


@pytest.mark.compiled
def test_compiles():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles('solve_newton', 'humanoid') > 0
