"""postconstraint_current_force: loads on two kinematic trees reduced into this step's external and internal forces, against MuJoCo C."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.rigid.core.postconstraint_body_wrench import postconstraint_body_wrench
from neuron_sim.rigid.core.postconstraint_force_handoff import postconstraint_force_handoff
from neuron_sim.solver.postconstraint.postconstraint_force_scan.reference import postconstraint_force_scan
from tests.solver.postconstraint.test_postconstraint_two_roots import _TREE
from tests.support import compiled as compiler

LOADS = {'contact': ('left_tip', (1, -2, 0, 2, 1, 0)), 'equality': ('right_tip', (8, 3, -4, 1, 0, 2)),
         'tendon': ('left_tip', (-512, 64, 0, 0, -8, 4)), 'user': ('left', (256, -32, 0, 4, 0, 0))}


def _frame(scene, model, old, ports):
    states = []
    for lane in range(len(old)):
        state = mujoco.MjData(scene)
        state.qvel[:] = (lane % 3) * .5
        mujoco.mj_forward(scene, state)
        state.qacc[:] = .25
        for name, (body_name, _) in LOADS.items():
            body = scene.body(body_name).id
            torque, force = np.split(ports[name][lane, body], 2)
            arm = state.subtree_com[scene.body_rootid[body]] - state.xipos[body]
            state.xfrc_applied[body, :3] += force
            state.xfrc_applied[body, 3:] += torque + np.cross(arm, force)
        mujoco.mj_rnePostConstraint(scene, state)
        states.append(state)

    def batch(field):
        return np.stack([getattr(state, field) for state in states])

    data = loader.make_data(model, len(old), np.float32).replace(
        **{field: batch(field).astype(np.float32) for field in ('cinert', 'cvel', 'cacc')}, cfrc_ext=old)
    return data, {field: batch(field) for field in ('cfrc_ext', 'cfrc_int')}


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('change,nenv', [('baseline', 1), ('tendon', 129), ('user', 7), ('old', 7)])
def test_current_force(change, nenv, level, tmp_path, record_property):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import postconstraint_current_force as device
    from tests.support import kernel_contract_checks as _testing

    from tests.support.mujoco_reference.kernel_compare import metrics

    scene = mujoco.MjModel.from_xml_string(_TREE)
    model = loader.put_model(scene).cast(np.float32)
    kernel = device.build(model, (nenv + 127) // 128)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    lanes = np.arange(128 * kernel.G)
    lanes[nenv:] = 0
    bounds = metrics.Tolerances.load().for_model('*')
    old = np.full((nenv, model.nbody, 6), 37, np.float32)
    ports = {name: np.zeros_like(old) for name in LOADS}
    for name, (body_name, wrench) in LOADS.items():
        ports[name][:, scene.body(body_name).id] = ((-1) ** np.arange(nenv))[:, None] * wrench

    def evaluate(previous, label):
        data, reference = _frame(scene, model, previous, ports)
        numpy_ref = postconstraint_force_handoff(model, data, **ports)
        inputs = [ports[name] if name in ports else getattr(data, name) for name in kernel.reads]
        args = [array[lanes].reshape(shape) for array, shape in zip(inputs, kernel.shapes, strict=True)]
        if level == 'nki':
            with _testing.simulator_only():
                outputs = kernel.simulate_batch(*args)
        else:
            folder = tmp_path / label
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        actual = {}
        for field, output in zip(kernel.writes, outputs, strict=True):
            assert output.shape == (128, kernel.G, model.nbody, 6)
            actual[field] = output.reshape(-1, model.nbody, 6)[:nenv]
            expected = getattr(numpy_ref, field)
            for body in range(model.nbody):
                got = actual[field][:, body]
                _testing.assert_kernel_fields('rne_postconstraint', '*', {field: got}, {field: expected[:, body]})
                result = metrics.check_array(f'{field}[{body}]', got, reference[field][:, body],
                                             *bounds.lookup('rne_postconstraint', field, 'float32'), np.float32)
                assert result.ok and result.n == got.size, result.line()
            np.testing.assert_array_equal(actual[field][..., :2], reference[field][..., :2])
            for source, target in [('C', reference[field]), ('reference', expected)]:
                record_property(f'{label}_{field}_{source}', float(abs(actual[field] - target).max()))
        return actual, data

    baseline, _ = evaluate(old, 'loaded')
    if change == 'baseline':
        return
    if change == 'old':
        after, _ = evaluate(-old, 'changed_old')
        for field in kernel.writes:
            np.testing.assert_array_equal(after[field], baseline[field])
        return

    body = scene.body(LOADS[change][0]).id
    removed = ports[change].copy()
    ports[change].fill(0)
    after, data = evaluate(baseline['cfrc_ext'], 'unloaded')
    np.testing.assert_array_equal(after['cfrc_ext'] - baseline['cfrc_ext'], -removed)
    delta = np.zeros_like(old)
    ancestor = body
    while True:
        delta[:, ancestor] = removed[:, body]
        if ancestor == 0:
            break
        ancestor = model.body_parentid[ancestor]
    np.testing.assert_array_equal(after['cfrc_int'] - baseline['cfrc_int'], delta)
    stale_net = postconstraint_body_wrench(data.cinert, data.cvel, data.cacc, data.cfrc_ext)
    wrong = postconstraint_force_scan(model, stale_net)
    np.testing.assert_array_equal(after['cfrc_int'][:, body] - wrong[:, body], removed[:, body])
