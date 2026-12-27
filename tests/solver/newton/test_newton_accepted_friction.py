"""newton_accepted_friction: the curvature of the accepted Newton step over friction-loss rows, quadratic and linear segments."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.linesearch.solver_linesearch import reference as search
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_ls_budget_exit_index import launch
from tests.solver.linesearch.test_solver_linesearch import kernel_candidates, scalar_problem


def witness(start, smooth, iterations, monkeypatch):
    model, data, ctx = scalar_problem([start], [smooth], np.float32, iterations=iterations + 2)
    prepare = search._prepare
    points = []

    def recording(*args):
        evaluate, gauss = prepare(*args)

        def recorded(alpha):
            point = evaluate(alpha)
            points.append(point)
            return point

        return recorded, gauss

    with monkeypatch.context() as patch:
        patch.setattr(search, '_prepare', recording)
        _, selected, _ = search.linesearch_result(model, data, ctx)
    assert any(point.alpha.item() == selected.item() for point in points)
    if iterations:
        points = kernel_candidates(model, data, ctx)
    accepted = next(index for index, point in enumerate(points) if point.alpha.item() == selected.item())
    row, = np.flatnonzero(data.efc_active[0])
    jac = data.efc_J[:, row]
    weight, loss = data.efc_D[0, row], data.efc_frictionloss[0, row]
    residuals = [init_context(model, data, ctx.qacc + point.alpha * ctx.search).Jaref[0, row] for point in points]
    center = ctx.qacc + selected * ctx.search
    np.testing.assert_array_equal(center, [[smooth / 2 if smooth < 1 else smooth - 1]])
    quadratic = abs(residuals[accepted]) < loss / weight
    if start < -1:
        assert accepted != len(points) - 1 and quadratic == (smooth < 1)
        assert (abs(residuals[-1]) < loss / weight) != quadratic
    before, after = (init_context(model, data, center + shift) for shift in (-1/32, 1/32))
    for endpoint in (before, after):
        assert (abs(endpoint.Jaref[0, row]) < loss / weight) == quadratic
    response = (after.qfrc_constraint - before.qfrc_constraint).item()
    return ([point.cost.item() for point in points], [point.deriv_0.item() for point in points], residuals,
            accepted, jac, weight, loss, response, center.item())


def run_curvature(mjm, ports, level, folder):
    from neuron_sim.solver.newton import newton_accepted_friction as friction
    from tests.support import kernel_contract_checks as _testing

    count = len(ports[0])
    group = (count + 127) // 128
    kernel = friction.build(loader.put_model(mjm), group)
    lanes = np.arange(128 * group) % count
    args = tuple(np.asarray(port, dtype)[lanes].reshape(shape)
                 for port, shape, dtype in zip(ports, kernel.shapes, kernel.dtypes, strict=True))
    if level == 'nki':
        with _testing.simulator_only():
            result = kernel.simulate_batch(*args)
    else:
        result, _, _ = compile_program(kernel, args, folder)
    assert result.shape == (128, group, mjm.nv, mjm.nv) and result.dtype == np.float32
    return result.reshape(-1, mjm.nv, mjm.nv)[:count]


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count,problems', [(1, [(-8, -.5, 1)]), (7, [(-5, 5, 1)]),
                                             (129, [(-5, 5, 1), (0, .5, 0), (-8, -.5, 1)])],
                         ids=['linear-to-quadratic', 'quadratic-to-linear', 'mixed'])
def test_accepted_response(count, problems, level, monkeypatch, tmp_path):
    cases = [witness(*problem, monkeypatch) for problem in problems]
    batch = [cases[index % len(cases)] for index in range(count)]
    costs, slopes, residuals, expected, jac, weights, losses, response, centers = zip(*batch, strict=True)
    records = max(map(len, residuals))

    def pad(columns, tail=0.):
        return [list(column) + [tail] * (records - len(column)) for column in columns]

    indices = launch(pad(costs), pad(slopes), list(map(len, costs)), level, tmp_path / 'index')
    np.testing.assert_array_equal(indices, expected)
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option ls_iterations="{records}"/>
        <worldbody><body><joint type="slide" frictionloss="1"/><geom size=".1" mass="1"/></body></worldbody>
        </mujoco>''')
    ports = indices, pad(residuals, np.nan), jac, weights, losses
    predicted = -run_curvature(mjm, ports, level, tmp_path / 'curvature')[:, 0, 0] / 16
    np.testing.assert_array_equal(np.sign(predicted), np.sign(response))
    testing.assert_fields({'qfrc_constraint': predicted}, {'qfrc_constraint': response},
                          'solve_newton@training', dtype=np.float32)

    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    source.efc_D[:] = source.efc_R[:] = 1

    def force(center):
        mujoco.mj_constraintUpdate(mjm, source, np.array([center]), None)
        return source.qfrc_constraint.item()

    differences = [force(center + 1/32) - force(center - 1/32) for center in centers]
    testing.assert_fields({'qfrc_constraint': predicted}, {'qfrc_constraint': differences},
                          'solve_newton@training', dtype=np.float32)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_selected_threshold(level, tmp_path):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option ls_iterations="4"/><worldbody><body>
        <joint type="slide"/><joint type="hinge"/><geom size=".1"/></body></worldbody></mujoco>''')
    indices = [2, 3, 0, 1]
    ports = indices, [[-.25, -.5, .5, 1.]] * 4, [[2., -1.]] * 4, [4.] * 4, [2.] * 4
    actual = run_curvature(mjm, ports, level, tmp_path)
    expected = np.zeros_like(actual)
    expected[indices.index(0)] = [[16., -8.], [-8., 4.]]
    np.testing.assert_array_equal(actual, expected)
