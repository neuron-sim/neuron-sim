"""postconstraint_combined_internal: contact and equality forces on a shared leaf body, reduced into internal forces, against MuJoCo C."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_contact import slot_of_contact
from neuron_sim.runtime.loader import put_data, put_model
from tests.support.fixtures import assert_fields
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.solver.postconstraint.equality_body_force import equality_body_force
from neuron_sim.rigid.core.postconstraint_body_wrench import postconstraint_body_wrench
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench
from neuron_sim.solver.postconstraint.postconstraint_force_scan.reference import postconstraint_force_scan
from tests.solver.postconstraint.test_postconstraint_internal_tree import _run


def _fixture(nenv, cone):
    scene = mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="{cone}" gravity="0 0 -8"/>
      <default><geom contype="0" conaffinity="0" mass="1"/></default>
      <worldbody><geom name="floor" type="plane" size="2 2 .125"/>
        <body name="parent" pos="-.5 0 .1875"><freejoint/><geom size=".125"/>
          <body name="shared" pos=".5 0 0"><joint/><geom name="ball" size=".25"/></body>
        </body><body name="peer" pos="1 0 1"><freejoint/><geom size=".125"/></body>
      </worldbody><contact><pair geom1="floor" geom2="ball" condim="3"/></contact>
      <equality><connect body1="shared" body2="peer" anchor=".25 .125 0"/></equality></mujoco>''')
    model = put_model(scene).cast(np.float32)
    base = mujoco.MjData(scene)
    base.qvel[0] = .5
    mujoco.mj_forward(scene, base)
    base.qacc[:] = 0
    base.qacc[1] = .25
    base.efc_force[:] = 0
    mujoco.mj_rnePostConstraint(scene, base)
    shared, parent = scene.body('shared').id, scene.body('parent').id
    assert scene.eq_obj1id[0] == shared == scene.geom('ball').bodyid.item()
    assert scene.body_parentid[shared] == parent != 0
    assert base.ncon == 1 and base.contact[0].efc_address == base.ne == 3
    slot, = slot_of_contact(scene, base, model)
    contact_rows = np.array((256, 4, -2) if cone == 'elliptic' else (65, 63, 66, 62))
    equality_rows = np.array((32, -16, -255.875))
    states = []
    for lane in range(nenv):
        state = copy.copy(base)
        mode = lane % 4 if nenv > 1 else 3
        scale = 1 + lane // 4
        if mode & 1:
            state.efc_force[base.ne:] = scale * contact_rows
        if mode & 2:
            state.efc_force[:base.ne] = scale * equality_rows
        states.append(state)
    data = put_data(scene, states, model, np.float32)
    local = np.zeros((*data.contact_cand.shape, 6), dtype=np.float32)
    for lane, state in enumerate(states):
        decoded = np.zeros(6)
        mujoco.mj_contactForce(scene, state, 0, decoded)
        local[lane, slot] = decoded
        mujoco.mj_rnePostConstraint(scene, state)
    return (model, data, local, np.stack([state.cfrc_int for state in states]),
            np.stack([state.cfrc_ext[shared, 3:] for state in states]), shared, parent)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                     pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,cone', [(1, 'elliptic'), (7, 'pyramidal'), (129, 'elliptic')])
def test_combined_internal(nenv, cone, compiled, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import postconstraint_combined_internal as device
    from tests.support import kernel_contract_checks as _testing

    from tests.support.mujoco_reference.kernel_compare import metrics

    model, data, local, reference, shared_force, shared, parent = _fixture(nenv, cone)
    contact = postconstraint_contact_wrench(model, data, contact_force(model, data))
    equality = equality_body_force(model, data.efc_force, data.xpos, data.xquat, data.subtree_com)
    numpy_ref = postconstraint_force_scan(model, postconstraint_body_wrench(data.cinert, data.cvel, data.cacc,
                                                                     contact + equality))
    kernel = device.build(model, (nenv + 127) // 128)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    inputs = [(local if name == 'local_force' else getattr(data, name)).astype(dtype, copy=False)
              for name, dtype in zip(kernel.reads, kernel.dtypes, strict=True)]
    actual = _run(kernel, inputs, compiled, tmp_path / 'compiled')
    got = {'cfrc_int': actual}
    _testing.assert_kernel_fields('rne_postconstraint', '*', got, {'cfrc_int': numpy_ref})
    assert_fields(got, {'cfrc_int': reference}, 'rne_postconstraint', dtype=np.float32)
    bounds = metrics.Tolerances.load().for_model('*').lookup('rne_postconstraint', 'cfrc_int', 'float32')
    check = metrics.check_array('cfrc_int', actual, reference, *bounds, np.float32)
    assert check.ok and check.n == reference.size, check.line()
    if nenv >= 4:
        np.testing.assert_array_equal(shared_force[:4, 2], [0, 256, -255.875, .125])
        assert np.any(np.cross(shared_force[1], shared_force[2]))
        for body in (shared, parent):
            np.testing.assert_array_equal(actual[:, body, 3:] - actual[0, body, 3:], -shared_force)
