# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
"""nonleaf_postconstraint_force: external forces removed from a middle or tip body of a chain, reduced into internal forces, against MuJoCo C."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.core.post_cacc_from_motion import post_cacc_from_motion
from tests.rigid.core.test_rne_post_external_sign import _replay
from tests.solver.postconstraint.test_postconstraint_internal_tree import _run


_CHAIN = """
<mujoco model="internal_body">
  <option gravity="0 0 -8"/>
  <default><geom type="sphere" size=".125" mass="1" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="parent"><joint/><geom/>
      <body name="middle" pos="0 0 .25"><joint/><geom/>
        <body name="tip" pos="0 0 .5"><joint/><geom/></body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("removed", ["middle", "tip"])
@pytest.mark.parametrize("nenv", [1, 2])
def test_remove_body_torque(dtype, removed, nenv):
    mjm = mujoco.MjModel.from_xml_string(_CHAIN)
    model = loader.put_model(mjm).cast(dtype)
    parent, middle, tip = (mjm.body(name).id for name in ("parent", "middle", "tip"))
    removed_id = mjm.body(removed).id
    path = [0, parent, middle] if removed == "middle" else [0, parent, middle, tip]
    loaded, unloaded = [], []
    expected_delta = np.zeros((nenv, mjm.nbody, 6))
    for env in range(nenv):
        base = mujoco.MjData(mjm)
        base.qpos[:] = (.25, -.5, .125)
        base.qvel[:] = np.array([.5, -.25, .125]) * (1 - env)
        mujoco.mj_fwdPosition(mjm, base)
        mujoco.mj_fwdVelocity(mjm, base)
        assert base.ncon == base.nefc == 0
        base.qacc[:] = (-.5, .25, .75)
        base.xfrc_applied[middle, 3:] = (4, -2, 0)
        base.xfrc_applied[tip, 3:] = (-1, 5, 0)
        base.xfrc_applied[:] *= (-1) ** env
        changed = copy.copy(base)
        changed.xfrc_applied[removed_id] = 0
        loaded.append(base)
        unloaded.append(changed)
        expected_delta[env, path, :3] = base.xfrc_applied[removed_id, 3:]

    def compare(actual, expected):
        testing.assert_fields({"cfrc_int": actual}, {"cfrc_int": expected},
                              "rne_postconstraint", "internal_body", dtype)
        np.testing.assert_array_equal(actual[..., :2], expected[..., :2])

    def evaluate(sources):
        actual = _replay(model, loader.put_data(mjm, sources, model, dtype))["cfrc_int"]
        outputs = testing.staged(mjm, sources, "mj_rnePostConstraint")
        compare(actual, np.stack([out.cfrc_int for out in outputs]))
        return actual

    compare(evaluate(unloaded) - evaluate(loaded), expected_delta)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                     pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('removed,nenv', [(('middle',), 1), (('tip',), 7), (('middle', 'tip'), 129)],
                         ids=['middle', 'tip', 'both'])
def test_nonleaf_force(removed, nenv, compiled, tmp_path, record_property):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import nonleaf_postconstraint_force as device
    from tests.support import kernel_contract_checks as _testing

    from tests.support.mujoco_reference.kernel_compare import metrics

    scene = mujoco.MjModel.from_xml_string(_CHAIN)
    model = loader.put_model(scene).cast(np.float32)
    middle, tip = (scene.body(name).id for name in ('middle', 'tip'))
    loaded, unloaded = [], []
    delta = np.zeros((nenv, scene.nbody, 6), np.float32)
    for env in range(nenv):
        base = mujoco.MjData(scene)
        base.qpos[:] = (.25, -.5, .125)
        base.qvel[:] = np.array([.5, -.25, .125]) * (1 - env % 2)
        mujoco.mj_fwdPosition(scene, base)
        mujoco.mj_fwdVelocity(scene, base)
        assert base.ncon == base.nefc == 0
        base.qacc[:] = (-.5, .25, .75)
        base.xfrc_applied[middle, 3:] = (4, -2, 0)
        base.xfrc_applied[tip, 3:] = (-1, 5, 0)
        base.xfrc_applied[:] *= (-1) ** env * (1 + env / 128)
        changed = copy.copy(base)
        for name in removed:
            body = scene.body(name).id
            changed.xfrc_applied[body] = 0
            torque = base.xfrc_applied[body, 3:]
            while body:
                delta[env, body, :3] += torque
                body = scene.body_parentid[body]
            delta[env, 0, :3] += torque
        loaded.append(base)
        unloaded.append(changed)

    kernel = device.build(model, (nenv + 127) // 128)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    bounds = metrics.Tolerances.load().for_model('internal_body').lookup('rne_postconstraint', 'cfrc_int', 'float32')

    def evaluate(states, label):
        data = loader.put_data(scene, states, model, np.float32)
        cacc = post_cacc_from_motion(model, data.cdof, data.cdof_dot, data.qvel, data.qacc)
        inputs = [cacc if name == 'cacc' else getattr(data, name) for name in kernel.reads]
        actual = _run(kernel, inputs, compiled, tmp_path / label)
        numpy_ref = _replay(model, data)['cfrc_int']
        reference = np.stack([out.cfrc_int for out in testing.staged(scene, states, 'mj_rnePostConstraint')])
        _testing.assert_kernel_fields('rne_postconstraint', 'internal_body', {'cfrc_int': actual}, {'cfrc_int': numpy_ref})
        checked = metrics.check_array('cfrc_int', actual, reference, *bounds, np.float32)
        assert checked.ok and checked.n == actual.size, checked.line()
        np.testing.assert_array_equal(actual[..., :2], reference[..., :2])
        record_property(label + '_max_abs_reference', float(abs(actual - numpy_ref).max()))
        record_property(label + '_max_abs_C', float(abs(actual - reference).max()))
        return actual

    baseline = evaluate(loaded, 'loaded')
    difference = evaluate(unloaded, 'unloaded') - baseline
    testing.assert_fields({'cfrc_int': difference}, {'cfrc_int': delta}, 'rne_postconstraint',
                          'internal_body', np.float32)
    np.testing.assert_array_equal(difference[..., :2], delta[..., :2])
