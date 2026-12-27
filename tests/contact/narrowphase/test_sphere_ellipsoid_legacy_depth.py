"""sphere_ellipsoid_legacy_depth: the legacy sphere-ellipsoid penetration depth along the short axis, written into the candidate slot."""

from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.launcher import run_segment
from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase import sphere_ellipsoid_libccd as legacy
from tests.constraint.core.test_efc_jac import compile_program

SEGMENT = 'narrowphase_sphere_ellipsoid'
RULE = SEGMENT + '@mpr'
CASES = [((.60, 0, 0), 0), ((.54, 0, 0), 0), ((0, 0, .31), 0), ((0, 0, .26), 0),
         ((.38, -.19, .13), 0), ((0, -.42, 0), .02)]


def _sample(case, dtype):
    center = np.asarray(case[0], dtype=dtype)
    margin = dtype(case[1])
    radius = dtype(.125)
    axes = np.array([.5, .32, .2], dtype)
    sizes = ' '.join(str(float(axis)) for axis in axes)
    model = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option ccd_iterations="35" ccd_tolerance="1e-6"><flag nativeccd="disable" multiccd="enable"/></option>
      <worldbody><geom name="sphere" type="sphere" size="{float(radius)}"/>
        <body><freejoint/><geom name="ellipsoid" type="ellipsoid" size="{sizes}"/></body></worldbody>
      <contact><pair geom1="sphere" geom2="ellipsoid" margin="{float(margin)}" gap="0"/></contact>
    </mujoco>''')
    state = mujoco.MjData(model)
    state.qpos[:3] = center
    mujoco.mj_kinematics(model, state)
    mujoco.mj_collision(model, state)
    assert state.ncon == 1 and state.contact[0].dist < 0

    converted = loader.put_model(model)
    data = loader.make_data(converted, 1, dtype)
    data.geom_xpos[0] = state.geom_xpos
    data.geom_xmat[0] = state.geom_xmat.reshape(2, 3, 3)
    portal = []
    original = legacy._witness

    def capture(*args):
        witness, midpoint = original(*args)
        portal.append(witness.reshape(3).copy())
        return witness, midpoint

    with patch.object(legacy, '_witness', capture):
        result = run_segment(converted, data, SEGMENT, device='reference')
    np.testing.assert_array_equal(result.pair_hit, [[1]])
    if np.count_nonzero(center) == 1:
        assert not portal
        toward = np.sign(center)
        half = margin * dtype(.5)
        witness = (radius + half) * toward - (center - (axes + half) * toward)
    else:
        witness, = portal
    return witness, margin, result.cand_dist.item(), state.contact[0].dist


@pytest.mark.parametrize('case', CASES)
def test_double_reference(case):
    _, _, numpy_ref, native = _sample(case, np.float64)
    assert_fields({'cand_dist': numpy_ref}, {'cand_dist': native}, RULE, dtype=np.float64)


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)], ids=['nki', 'bir'])
def test_legacy_depth(count, level, tmp_path):
    from neuron_sim.contact.narrowphase import sphere_ellipsoid_legacy_depth as depth
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    samples = [_sample(case, np.float32) for case in CASES[:count]]
    witness, margin, numpy_ref, native = map(np.asarray, zip(*samples, strict=True))
    group = (count + 127) // 128
    lanes = np.arange(128 * group) % count % len(samples)
    args = tuple(np.ascontiguousarray(field[lanes], np.float32).reshape(128, group, 1, -1)
                 for field in (witness, margin))
    kernel = depth.build(G=group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    if level == 1:
        with _testing.simulator_only():
            output = kernel.simulate_batch(*args)
    else:
        output, _, _ = compile_program(kernel, args, tmp_path)
    assert output.shape == (128, group, 1, 1)
    distance = output.reshape(-1)[:count]
    assert np.all(distance < 0)
    baseline = numpy_ref[lanes[:count]].astype(np.float32)
    expected = native[lanes[:count]]
    got = {'cand_dist': distance}
    _testing.assert_kernel_fields(RULE, '*', got, {'cand_dist': baseline})
    assert_fields(got, {'cand_dist': expected}, RULE, dtype=np.float32)
