# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
"""newton_accepted_curvature: the curvature of the accepted Newton step over mixed limit, friction and contact rows."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton.newton_friction_curvature.reference import friction_curvature
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.linesearch.solver_linesearch.reference import linesearch_result
from tests.solver.newton.test_newton_mixed_row_state import constraint_at
from tests.constraint.core.test_efc_jac import compile_program
from tests.constraint.core.test_newton_limit_curvature_reference import _curvature
from tests.solver.linesearch.test_newton_linesearch_budget import observe
from tests.solver.linesearch.test_solver_linesearch import kernel_candidates


def witness(target, monkeypatch):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option solver="Newton" gravity="0 0 0" ls_iterations="4"/>
      <default><geom size=".1" mass="1" contype="0" conaffinity="0"/></default>
      <worldbody><body><joint type="slide"/><geom/><body><geom/>
        <joint type="slide" range="-1 1" solimplimit=".5 .5 .001" solreflimit="-8 -1"
               frictionloss="24" solimpfriction=".75 .75 .001"/>
      </body></body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[1] = 1.125
    mujoco.mj_forward(mjm, source)
    optimum = np.array([0., target])
    _, _, force = constraint_at(mjm, source, optimum)
    jac = source.efc_J.reshape(2, mjm.nv)
    mujoco.mj_mulM(mjm, source, source.qfrc_applied, optimum)
    source.qfrc_applied[:] -= jac.T @ force
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source], model, np.float32)
    friction, limit = np.flatnonzero(data.efc_active[0])
    qacc = np.array([[0, 4]], np.float32)
    direction = np.array([[0, np.sign(target - 4)]], np.float32)
    ctx = replace(init_context(model, data, qacc), search=direction)
    trace, selected, _ = observe((model, data, ctx), monkeypatch)
    assert selected in [step for _, _, step in trace]
    steps = [point.alpha.item() for point in kernel_candidates(model, data, ctx)]
    index = steps.index(selected)
    assert index < len(steps) - 1
    points = [constraint_at(mjm, source, (qacc + step * direction)[0]) for step in steps]
    np.testing.assert_array_equal(np.flatnonzero(points[index][1] != points[-1][1]), [1 if target == -3 else 0])
    residuals = np.stack([point[0] for point in points])
    fields = (data.M[0], index, residuals[:, 1], residuals[:, 0], data.efc_active[0, limit], data.efc_D[0, limit],
              data.efc_J[0, limit], data.efc_D[0, friction], data.efc_J[0, friction],
              data.efc_frictionloss[0, friction])

    accepted, alpha, _ = linesearch_result(model, data, ctx)
    np.testing.assert_array_equal(alpha, [selected])
    np.testing.assert_array_equal(accepted.qacc[0], optimum)
    limit_only = accepted.active & (np.arange(data.efc_D.shape[1]) == limit)
    limit_block = _curvature(model, data.replace(M=np.zeros_like(data.M)), replace(accepted, active=limit_only))[0]
    friction_block = friction_curvature(data.efc_J[:, friction], data.efc_D[:, friction],
                                       data.efc_frictionloss[:, friction], accepted.Jaref[:, friction])[0]
    blocks = (limit_block, friction_block, mass_base(model, data)[0] + limit_block + friction_block)
    for axis in np.eye(mjm.nv, dtype=np.float32):
        _, before, low = constraint_at(mjm, source, optimum - axis / 2)
        _, after, high = constraint_at(mjm, source, optimum + axis / 2)
        np.testing.assert_array_equal(before, points[index][1])
        np.testing.assert_array_equal(after, before)
        friction_action, limit_action = (low - high)[:, None] * jac
        inertia = np.empty(mjm.nv)
        mujoco.mj_mulM(mjm, source, inertia, axis.astype(np.float64))
        actions = (limit_action, friction_action, inertia + limit_action + friction_action)
        compare([block @ axis for block in blocks], actions)
    return model, fields, blocks


def compare(actual, expected, *, kernel=False):
    from neuron_sim.solver.newton import newton_accepted_curvature as mixed
    from tests.support import kernel_contract_checks as _testing

    for name, value, ref in zip(mixed.BINDING.writes, actual, expected, strict=True):
        key, segment = ('qfrc_constraint', 'solve_newton@training') if name == 'friction_curvature' else (
            'qfrc_smooth', 'acceleration')
        try:
            if kernel:
                if name != 'hessian':
                    np.testing.assert_array_equal(value.any(axis=(-1, -2)), ref.any(axis=(-1, -2)))
                _testing.assert_kernel_fields(segment, '*', {key: value}, {key: ref})
            else:
                testing.assert_fields({key: value}, {key: ref}, segment, dtype=np.float32)
        except AssertionError as error:
            raise AssertionError(name) from error


def launch(level, kernel, args, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    if level == 'nki':
        with _testing.simulator_only():
            return kernel.simulate_batch(*args)
    actual, _, _ = compile_program(kernel, args, tmp_path)
    return actual


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count,target', [(1, -3), (7, 18), (129, -3)])
def test_adopted(level, count, target, monkeypatch, tmp_path):
    from neuron_sim.solver.newton import newton_accepted_curvature as mixed

    model, fields, blocks = witness(target, monkeypatch)
    _, other_fields, other_blocks = witness(18 if target == -3 else -3, monkeypatch)
    group = (count + 127) // 128
    kernel = mixed.build(model, group, records=len(fields[2]))
    lanes = (np.arange(128 * group) % count) % 2
    args = tuple(np.ascontiguousarray(np.stack(pair)[lanes], dtype).reshape(shape) for pair, dtype, shape in
                 zip(zip(fields, other_fields, strict=True), kernel.dtypes, kernel.shapes, strict=True))
    actual = launch(level, kernel, args, tmp_path)
    expected = [np.stack(pair)[lanes[:count]] for pair in zip(blocks, other_blocks, strict=True)]
    actual = [value.reshape(-1, model.nv, model.nv)[:count] for value in actual]
    compare(actual, expected, kernel=True)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('target', [-3, 18])
def test_same_records_different_decisions(level, target, monkeypatch, tmp_path):
    from neuron_sim.solver.newton import newton_accepted_curvature as mixed

    model, fields, _ = witness(target, monkeypatch)
    kernel = mixed.build(model, records=len(fields[2]))
    indices = np.arange(128) % len(fields[2])
    args = [np.tile(np.asarray(value, dtype), (128, 1)).reshape(shape) for value, shape, dtype in
            zip(fields, kernel.shapes, kernel.dtypes, strict=True)]
    args[1].ravel()[:] = indices
    actual = launch(level, kernel, args, tmp_path)
    _, _, limit_residual, friction_residual, present, limit_D, limit_J, friction_D, friction_J, loss = fields
    limit = ((limit_residual[indices] < 0) & present)[:, None, None] * limit_D * np.outer(limit_J, limit_J)
    friction = friction_curvature(friction_J, friction_D, loss, friction_residual[indices])
    mass = fields[0][[0, 1, 1, 2]].reshape(2, 2)
    compare([value[:, 0] for value in actual], (limit, friction, mass + limit + friction), kernel=True)
