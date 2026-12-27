"""newton_rejected_limit: a rejected Newton trial on a joint limit, the retained point and its limit response."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton.newton_commit_point.reference import newton_commit_point
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_ls_budget_exit_index import launch, witness
from tests.support.fixtures import assert_fields
from tests.solver.linesearch.test_newton_linesearch_budget import observe, problem


def limit_response(mjm, source, data, row, qacc):
    jar = np.empty(source.nefc)
    mujoco.mj_mulJacVec(mjm, source, jar, qacc[0].astype(np.float64))
    jar -= source.efc_aref
    assert abs(jar.item()) >= 1
    mujoco.mj_constraintUpdate(mjm, source, jar, None)
    force = np.zeros_like(data.efc_force)
    active = np.zeros_like(data.efc_active)
    force[0, row] = source.efc_force.item()
    active[0, row] = source.efc_state.item() == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    return force, active


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('last,selected,direction', [(1, 0, -8), (0.5, 1, 8)], ids=['reject', 'accept'])
def test_reference_limit_commit(dtype, last, selected, direction):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option solver="Newton" jacobian="dense"/>
      <worldbody><body><joint type="slide" range="-1 1" solimplimit=".5 .5 .001" solreflimit="-8 -1"/>
      <geom size=".1" mass="1"/></body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[0] = 1.125
    mujoco.mj_fwdPosition(mjm, source)
    mujoco.mj_fwdVelocity(mjm, source)
    assert source.nefc == 1 and source.efc_type.item() == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    row, = np.flatnonzero(data.efc_active[0])
    boundary = source.efc_aref.item() / source.efc_J.item()
    qacc = np.full_like(data.qacc, boundary - direction / 4)
    search = np.full_like(qacc, direction)

    _, start_active = limit_response(mjm, source, data, row, qacc)
    last_force, last_active = limit_response(mjm, source, data, row, qacc + last * search)
    assert start_active[0, row] != last_active[0, row]
    endpoint = qacc + selected * search
    force, active = limit_response(mjm, source, data, row, endpoint)
    assert force[0, row] != last_force[0, row]

    trial_data = data.replace(efc_force=last_force)
    commit = newton_commit_point(model, trial_data, qacc, search, np.array([selected], dtype=dtype))
    assert_fields(commit._asdict(), {'qacc': endpoint, 'efc_force': force}, 'solve_newton@training', dtype=dtype)
    np.testing.assert_array_equal(init_context(model, trial_data, commit.qacc).active, active)


def decisions(monkeypatch):
    reject = witness(2, False)
    assert reject.selected == 0 and reject.solved.solver_niter[0] == 0
    inputs, _, _, evaluate, _ = problem(4, False)
    trace, alpha, _ = observe(inputs, monkeypatch)
    accept = [evaluate(value) for _, _, value in trace]
    assert accept[-1].alpha == 2/3 and alpha == 1/3
    return (reject.points, 0.), (accept, alpha)


def replay(model, mjm, source, data, row, points, alpha, direction):
    boundary = source.efc_aref.item() / source.efc_J.item()
    start = np.full_like(data.qacc, boundary - direction / 4)
    search = np.full_like(start, direction)
    records = []
    for point in points:
        trial = start + np.float32(point.alpha) * search
        ctx = init_context(model, data, trial)
        records.append((trial[0], ctx.efc_force[0], ctx.active[0]))
    assert records[0][2][row] != records[-1][2][row]

    endpoint = start + np.float32(alpha) * search
    force, active = limit_response(mjm, source, data, row, endpoint)
    assert force[0, row] != records[-1][1][row]
    trial_data = data.replace(efc_force=records[-1][1][None])
    commit = newton_commit_point(model, trial_data, start, search, np.asarray([alpha], np.float32))
    numpy_ref = (*commit, init_context(model, trial_data, commit.qacc).active)
    return records, numpy_ref, (endpoint, force, active)


def run_active(model, selected, records, level, folder):
    from neuron_sim.solver.newton import newton_rejected_limit as limit
    from tests.support import kernel_contract_checks as _testing

    count = len(selected)
    group = (count + 127) // 128
    kernel = limit.build(model, group)
    lanes = np.arange(128 * group) % count
    args = tuple(value[lanes].astype(np.int32).reshape(shape) for value, shape in
                 zip((selected, records), kernel.shapes, strict=True))
    if level == 'nki':
        with _testing.simulator_only():
            active = kernel.simulate_batch(*args)
    else:
        active, _, _ = compile_program(kernel, args, folder)
    assert active.dtype == np.int32 and active.shape == (128, group, records.shape[-1], 1)
    return active.reshape(len(lanes), -1)[:count]


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_limit_commit(count, level, tmp_path, monkeypatch):
    from tests.solver.newton.test_newton_commit_point import run
    from neuron_sim.solver.newton.newton_commit_point import kernel as _newton_commit_point
    from tests.support.mujoco_reference.kernel_compare import metrics

    exits = decisions(monkeypatch)
    capacity = max(len(points) for points, _ in exits)
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option solver="Newton" jacobian="dense" ls_iterations="{capacity}"/>
      <worldbody><body><joint type="slide" range="-1 1" solimplimit=".5 .5 .001" solreflimit="-8 -1"/>
      <geom size=".1" mass="1"/></body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[0] = 1.125
    mujoco.mj_fwdPosition(mjm, source)
    mujoco.mj_fwdVelocity(mjm, source)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source], model, np.float32)
    row, = np.flatnonzero(data.efc_active[0])
    cases = [replay(model, mjm, source, data, row, *exits[index % 2], direction)
             for index, direction in enumerate((-8, 24, 8))]
    order = np.random.default_rng(115).permutation(np.arange(count) % len(cases))
    traces = [exits[index % 2][0] for index in order]

    def column(name):
        return [[getattr(point, name) for point in trace] + [0.] * (capacity - len(trace)) for trace in traces]

    selected = launch(column('delta'), column('slope'), list(map(len, traces)), level, tmp_path / 'index')
    for lane, index in enumerate(order):
        assert traces[lane][selected[lane]].alpha == exits[index % 2][1]

    def bank(field):
        banks = []
        for records, _, _ in cases:
            values = [record[field] for record in records]
            banks.append(np.stack(values + [values[-1]] * (capacity - len(values))))
        return np.stack(banks)[order]

    group = (count + 127) // 128
    got = run(_newton_commit_point.build(model, group), (selected, bank(0), bank(1)), level, tmp_path / 'pair')
    got['active'] = run_active(model, selected, bank(2), level, tmp_path / 'active')
    rules = metrics.Tolerances.load()
    for reference, tier in ((1, 'kernel'), (2, 'float32')):
        for field, name in enumerate(('qacc', 'efc_force', 'active')):
            expected = np.concatenate([cases[index][reference][field] for index in order])
            bounds = (0, 0) if name == 'active' else rules.lookup('solve_newton@training', name, tier)
            result = metrics.check_array(name, got[name], expected, *bounds, np.float32, exact_int=name == 'active')
            assert result.ok, result.line()


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_per_row_records(level, tmp_path):
    from neuron_sim.solver.newton import newton_rejected_limit as limit
    model = loader.put_model(testing.model('arm'))
    kernel = limit.build(model, 2)
    capacity = max(2, model.opt.ls_iterations)
    rows = kernel.shapes[1][2] // capacity
    rng = np.random.default_rng(187)
    records = rng.integers(2, size=(129, capacity, rows), dtype=np.int32)
    selected = rng.permutation(np.arange(129) % capacity)
    got = run_active(model, selected, records, level, tmp_path)
    np.testing.assert_array_equal(got, records[np.arange(129), selected], strict=True)
