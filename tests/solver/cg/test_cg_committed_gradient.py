"""cg_committed_gradient: the gradient and preconditioned gradient at the committed CG point, accepted acceleration and row force witnesses."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.cg.cg_committed_pregradient import cg_committed_pregradient
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.solver.cg.test_cg_commit_force import execute
from tests.solver.newton.test_newton_commit_point import run
from tests.solver.core.test_cg_zero_step_row_force import c_point


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('witness', ['acceleration', 'row_force'])
def test_committed_gradient(witness, count, level, tmp_path):
    from neuron_sim.solver.cg import cg_committed_gradient as gradient
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option solver="CG" gravity="0 0 0"/>
        <worldbody><body><joint type="slide" range="-1 1" frictionloss="1"/><geom size=".1" mass="2"/>
          <body><joint type="slide" frictionloss="2"/><geom size=".1" mass="2"/></body>
        </body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = [3, -1]
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [source] * count, model, np.float32)
    retained = np.tile(np.array([2, -3], np.float32), (count, 1))
    endpoint = [4, -5] if witness == 'acceleration' else [-1, 4]
    candidate = np.tile(np.array(endpoint, np.float32), (count, 1))
    accepted = np.arange(count) % 2 == int(witness == 'row_force')
    inactive = ~data.efc_active
    assert inactive.any()
    data.efc_J[inactive] = [7, -3]
    old_force = init_context(model, data, retained).efc_force
    new_force = init_context(model, data, candidate).efc_force
    old_force[inactive], new_force[inactive] = 13, -17
    numpy_ref = cg_committed_pregradient(model, data, retained, old_force, candidate, new_force, accepted)

    points = [c_point(mjm, source, model, endpoint) for endpoint in (retained[0], candidate[0])]
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    acc = np.concatenate([point.qacc for point in points])
    constraint = np.concatenate([point.qfrc_constraint for point in points])
    index = accepted.astype(int)
    want = acc[index] @ mass.T - source.qfrc_smooth - constraint[index]
    wrong_acc = acc[1 - index] @ mass.T - source.qfrc_smooth - constraint[index]
    wrong_force = acc[index] @ mass.T - source.qfrc_smooth - constraint[1 - index]
    assert np.all(np.any(wrong_acc != want, axis=1))
    if witness == 'acceleration':
        np.testing.assert_array_equal(wrong_force, want)
    else:
        assert np.all(np.any(wrong_force != want, axis=1))
        assert np.all(np.any(wrong_force != wrong_acc, axis=1))

    kernel = gradient.build(model, (count + 127) // 128)
    inputs = (accepted, retained, candidate, data.M, data.qfrc_smooth, data.qLD, data.qLDiagInv,
              old_force, new_force, data.efc_active, data.efc_J)
    got = run(kernel, inputs, level, tmp_path)
    np.testing.assert_array_equal(got['grad'], want.astype(np.float32), strict=True)
    solution = np.linalg.solve(mass, want.T).T.astype(np.float32)
    np.testing.assert_array_equal(got['Mgrad'], solution, strict=True)
    for name in ('grad', 'Mgrad'):
        np.testing.assert_array_equal(got[name], getattr(numpy_ref, name), strict=True)
    public = {name: getattr(numpy_ref, name) for name in ('qacc', 'efc_force', 'qfrc_constraint')}
    _testing.assert_kernel_fields('solve_cg@training', '*', got, public)
    testing.assert_fields(got, {'qacc': acc[index], 'qfrc_constraint': constraint[index]},
                          'solve_cg@training', dtype=np.float32)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                     pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('body', ['', '<body><joint type="slide"/><geom size=".1" mass="2"/></body>'],
                         ids=['empty', 'no_rows'])
def test_empty_layout(body, compiled, tmp_path):
    from neuron_sim.solver.cg import cg_committed_gradient as gradient

    mjm = mujoco.MjModel.from_xml_string(f'<mujoco><option gravity="0 0 0"/><worldbody>{body}</worldbody></mujoco>')
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = 1
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [source], model, np.float32)
    fields = {name: getattr(data, name) for name in ('M', 'qfrc_smooth', 'qLD', 'qLDiagInv', 'efc_active', 'efc_J',
                                                     'qacc', 'efc_force', 'qfrc_constraint')}
    fields.update(accepted=np.ones(1, np.float32), retained_qacc=np.zeros_like(data.qacc),
                  candidate_qacc=np.full_like(data.qacc, 3), retained_efc_force=data.efc_force,
                  candidate_efc_force=data.efc_force, grad=data.qacc, Mgrad=data.qacc)
    got = execute(gradient.build(model), fields, compiled, tmp_path, launch=bool(body))
    for name, value in [('qacc', 3), ('qfrc_constraint', 0), ('grad', 5), ('Mgrad', 2.5)]:
        np.testing.assert_array_equal(got[name], np.full_like(data.qacc, value), strict=True)


@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.solver.cg import cg_committed_gradient as gradient
    from tests.support import kernel_contract_checks as _testing

    segment = gradient.BINDING.segment
    for group in (1, 2, 4):
        assert _testing.check_capacity(segment, 'humanoid', group) > 0
    assert _testing.check_compiles(segment, 'humanoid') > 0
