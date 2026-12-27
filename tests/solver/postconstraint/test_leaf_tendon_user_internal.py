# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
"""leaf_tendon_user_internal: a tendon and a user force on a leaf body, with a translated parallel path and an untouched branch, reduced into internal forces."""

import copy
from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.loader import put_model
from neuron_sim.rigid.core.postconstraint_body_wrench import postconstraint_body_wrench
from neuron_sim.solver.postconstraint.postconstraint_force_scan.reference import postconstraint_force_scan
from neuron_sim.rigid.tendons.spatial_tendon_body_force import spatial_tendon_body_force
from tests.rigid.tendons.test_spatial_tendon_body_force import MOTOR, PAIR, model_for
from tests.support import compiled as compiler


@pytest.fixture(scope='module')
def frames():
    from neuron_sim.solver.postconstraint import leaf_tendon_user_internal as device

    scene = model_for(PAIR, MOTOR)
    leaf, guide = (scene.body(name).id for name in ('tip', 'guide'))
    scene.site('anchor').pos[:] = (-2, .25, .125)
    scene.site('tip').pos[:] = (0, .25, .125)
    state = mujoco.MjData(scene)
    state.ctrl[:] = 1024
    state.qvel[-1] = .5
    mujoco.mj_forward(scene, state)
    assert state.ncon == state.nefc == 0
    state.qacc[:] = 0
    state.qacc[0] = .25
    states = [copy.copy(state) for _ in range(6)]
    for snapshot, tendon, user in zip(states, (0, 1024, 0, 1024, 1024, 1024),
                                     (0, 0, 512, 512, -1023, -1023), strict=True):
        snapshot.actuator_force[:] = tendon
        snapshot.xfrc_applied[leaf, 0] = user
        if user:
            snapshot.xfrc_applied[leaf, 3] = 256
    for name in ('anchor', 'tip'):
        scene.site(name).pos[1] += 1
    mujoco.mj_kinematics(scene, states[-1])
    mujoco.mj_tendon(scene, states[-1])

    answers = testing.staged(scene, states, 'mj_rnePostConstraint')
    reference = np.stack([answer.cfrc_int for answer in answers])
    model = put_model(scene).cast(np.float32)
    fields = {}
    for name in device.BINDING.reads:
        source = 'actuator_force' if name == 'ten_frc' else name
        values = np.stack([getattr(item, source) for item in (answers if name == 'cacc' else states)])
        fields[name] = values.astype(np.float32) if values.dtype.kind == 'f' else values

    external = spatial_tendon_body_force(model, **{name: fields[name] for name in
                                         ('ten_wrapadr', 'ten_wrapnum', 'wrap_obj', 'wrap_xpos', 'ten_frc',
                                          'subtree_com')})
    force, torque = np.split(fields['xfrc_applied'][:, leaf], 2, axis=-1)
    arm = fields['xipos'][:, leaf] - fields['subtree_com'][:, model.body_rootid[leaf]]
    external[:, leaf, :3] += torque + np.cross(arm, force)
    external[:, leaf, 3:] += force
    net = postconstraint_body_wrench(fields['cinert'], fields['cvel'], fields['cacc'], external)
    return model, fields, postconstraint_force_scan(model, net), reference, [leaf, scene.body_parentid[leaf], 0], guide


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                     pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_leaf_internal(frames, nenv, compiled, tmp_path, record_property):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import leaf_tendon_user_internal as device
    from tests.support import kernel_contract_checks as _testing

    from tests.support.mujoco_reference.kernel_compare import metrics

    model, fields, numpy_ref, reference, path, guide = frames
    cases = (np.arange(nenv) + 4) % len(reference)
    group = (nenv + 127) // 128
    kernel = device.build(model, group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    lanes = cases[np.arange(128 * group) % nenv]
    args = [fields[name][lanes].reshape(shape) for name, shape in zip(kernel.reads, kernel.shapes, strict=True)]
    if compiled:
        neff, output = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            output = kernel.simulate_batch(*args)

    assert output.shape == (128, group, model.nbody, 6)
    actual = output.reshape(-1, model.nbody, 6)[:nenv]
    record_property('sbuf_peak', kernel.sbuf_peak)
    record_property('max_abs_reference', float(abs(actual - numpy_ref[cases]).max()))
    record_property('max_abs_mujoco', float(abs(actual - reference[cases]).max()))
    _testing.assert_kernel_fields('rne_postconstraint', '*', {'cfrc_int': actual}, {'cfrc_int': numpy_ref[cases]})
    bounds = metrics.Tolerances.load().for_model('*').lookup('rne_postconstraint', 'cfrc_int', 'float32')
    checked = metrics.check_array('cfrc_int', actual, reference[cases], *bounds, np.float32)
    assert checked.ok and checked.n == actual.size, checked.line()
    np.testing.assert_array_equal(actual[:, path, 3], reference[cases][:, path, 3])
    if nenv >= len(reference):
        near_cancel, moved, zero = actual[:3]
        np.testing.assert_array_equal(moved[path, 2] - near_cancel[path, 2], 1024)
        np.testing.assert_array_equal(moved[:, 3:], near_cancel[:, 3:])
        np.testing.assert_array_equal(actual[:, guide], np.broadcast_to(zero[guide], actual[:, guide].shape))
