"""tendon_shortened_path: a spatial tendon path that loses its wrap points, sliced and turned into body forces, against MuJoCo C."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_model
from neuron_sim.rigid.tendons.spatial_tendon_body_force import spatial_tendon_body_force
from tests.rigid.tendons.test_current_path import _compile
from tests.support import fixtures as testing
from neuron_sim.rigid.tendons.tendon_path_slice.reference import tendon_path_slice
from tests.rigid.tendons.test_spatial_tendon_body_force import MOTOR, PAIR, forward, model_for


def _frame(model, height, dtype):
    source = mujoco.MjData(model)
    source.qpos[:] = dtype(height)
    mujoco.mj_forward(model, source)
    return source


def _records(source, tendon, dtype):
    start = source.ten_wrapadr[tendon]
    rows, slots = np.divmod(start + np.arange(source.ten_wrapnum[tendon]), 2)
    obj = source.wrap_obj[rows, slots]
    xpos = source.wrap_xpos[rows[:, None], 3 * slots[:, None] + np.arange(3)]
    return obj, xpos.astype(dtype)


def _check(path, reference, count, dtype):
    obj, xpos = path
    ref_obj, ref_xpos = reference
    assert xpos.dtype == ref_xpos.dtype == dtype
    bits = np.uint32 if dtype == np.float32 else np.uint64
    testing.assert_fields(
        {"ten_wrapnum": len(obj), "wrap_obj": obj, "wrap_xpos_bits": xpos.view(bits)},
        {"ten_wrapnum": count, "wrap_obj": ref_obj, "wrap_xpos_bits": ref_xpos.view(bits)},
        "tendon", dtype=dtype,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 3])
def test_wrap_to_direct(dtype, nenv):
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <geom name="guide" type="sphere" size=".5"/><site name="top" pos="0 1 0"/>
      <body><joint type="slide" axis="0 1 0"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
        <site name="left" pos="-1 0 0"/><site name="right" pos="1 0 0"/></body>
    </worldbody><tendon>
      <spatial><site site="top"/><site site="left"/><site site="right"/></spatial>
      <spatial name="cable"><site site="left"/><geom geom="guide"/><site site="right"/></spatial>
    </tendon></mujoco>""")
    tendon = model.tendon("cable").id
    old = [_frame(model, .499 - .1 * env, dtype) for env in range(nenv)]
    new = [_frame(model, .501 + .1 * env, dtype) for env in range(nenv)]
    old_adr, old_num, obj, xpos = (np.stack([getattr(frame, name) for frame in old])
                                   for name in ("ten_wrapadr", "ten_wrapnum", "wrap_obj", "wrap_xpos"))
    xpos = xpos.astype(dtype)
    new_adr = np.stack([frame.ten_wrapadr for frame in new])
    new_num = np.stack([frame.ten_wrapnum for frame in new])
    np.testing.assert_array_equal(new_adr[:, tendon], old_adr[:, tendon])

    for env in range(nenv):
        long_count, short_count = old_num[env, tendon], new_num[env, tendon]
        assert (long_count, short_count) == (4, 2)
        long_path = _records(old[env], tendon, dtype)
        short_path = _records(new[env], tendon, dtype)
        guide = model.geom("guide").id
        np.testing.assert_array_equal(long_path[0], [-1, guide, guide, -1])
        np.testing.assert_array_equal(short_path[0], [-1, -1])
        _check(tendon_path_slice(old_adr, old_num, obj, xpos, env, tendon), long_path, long_count, dtype)

        start = new_adr[env, tendon]
        active = slice(start, start + short_count)
        obj[env].reshape(-1)[active] = short_path[0]
        xpos[env].reshape(-1, 3)[active] = short_path[1]
        _check(tendon_path_slice(new_adr, new_num, obj, xpos, env, tendon), short_path, short_count, dtype)

        stale = tendon_path_slice(new_adr, old_num, obj, xpos, env, tendon)
        with pytest.raises(AssertionError, match="ten_wrapnum"):
            _check(stale, short_path, short_count, dtype)
        _check(tuple(field[short_count:] for field in stale), tuple(field[short_count:] for field in long_path),
               long_count - short_count, dtype)


def _frames():
    cable = '<spatial name="cable"><site site="anchor"/><geom geom="sphere"/><site site="tip"/></spatial>'
    model = model_for(PAIR + cable, MOTOR + '<motor tendon="cable"/>')
    long = forward(model, [-1, 4])
    short = copy.copy(long)
    short.qpos[0] = 3
    mujoco.mj_forward(model, short)
    tendon = model.tendon('cable').id
    start = short.ten_wrapadr[tendon]
    assert start == long.ten_wrapadr[tendon] and start > 0
    assert (long.ten_wrapnum[tendon], short.ten_wrapnum[tendon]) == (4, 2)
    tail = slice(start + 2, start + 4)
    obj, xpos = _records(long, tendon, np.float64)
    short.wrap_obj.reshape(-1)[tail] = obj[2:]
    short.wrap_xpos.reshape(-1, 3)[tail] = xpos[2:]
    dirty = copy.copy(short)
    dirty.wrap_obj.reshape(-1)[tail] = obj[:2]
    dirty.wrap_xpos.reshape(-1, 3)[tail] += [8, -4, 2]
    moved = copy.copy(dirty)
    moved.wrap_xpos.reshape(-1, 3)[start:start + 2] += [0, 0, 1]
    relocated = copy.copy(moved)
    end = relocated.wrap_obj.size
    relocated.ten_wrapadr[tendon] = end - 2
    for table in (relocated.wrap_obj.reshape(-1), relocated.wrap_xpos.reshape(-1, 3)):
        table[-2:] = table[start:start + 2]
        table[start:start + 2] = 0
    return model, (long, short, dirty, moved, relocated)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                     pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shortened_path(nenv, compiled, tmp_path):
    from neuron_sim.rigid.tendons import tendon_shortened_path as device
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    from tests.support.mujoco_reference.kernel_compare import metrics

    mjm, frames = _frames()
    model = put_model(mjm)
    group = (nenv + 127) // 128
    kernel = device.build(model, group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    ports = [np.stack([getattr(frame, 'actuator_force' if name == 'ten_frc' else name) for frame in frames])
             .astype(dtype) for name, dtype in zip(kernel.reads, kernel.dtypes, strict=True)]
    assert np.all(ports[4][:, 1] == 4)
    numpy_ref = spatial_tendon_body_force(model, *ports)
    reference = []
    for frame in frames:
        unloaded = copy.copy(frame)
        unloaded.actuator_force[:] = 0
        for state in (frame, unloaded):
            mujoco.mj_rnePostConstraint(mjm, state)
        reference.append(frame.cfrc_ext - unloaded.cfrc_ext)
    reference = np.stack(reference)
    floor, tol = metrics.Tolerances.load().for_model('*').lookup('rne_postconstraint', 'cfrc_ext', 'float32')
    outputs = []
    for step in range(len(frames)):
        ids = np.where(np.arange(128 * group) % 3 == 0, step, 0)
        args = [port[ids].reshape(shape) for port, shape in zip(ports, kernel.shapes, strict=True)]
        if not compiled:
            with _testing.simulator_only():
                out = kernel.simulate_batch(*args)
        elif step == 0:
            out, replay = _compile(kernel, args, tmp_path)
        else:
            out = replay(args)
        assert out.shape == (128, group, model.nbody, 6)
        actual = out.reshape(-1, model.nbody, 6)[:nenv].copy()
        expected = ids[:nenv]
        _testing.assert_kernel_fields('rne_postconstraint', '*', {'cfrc_ext': actual}, {'cfrc_ext': numpy_ref[expected]})
        comparison = metrics.check_array('cfrc_ext', actual, reference[expected], floor, tol, np.float32)
        assert comparison.ok, comparison.line()
        outputs.append(actual)
    wrapped, direct, dirty, moved, relocated = outputs
    guide, tip = mjm.body('guide').id, mjm.body('tip').id
    assert np.linalg.norm(wrapped[0, guide, 3:]) > 1
    np.testing.assert_array_equal(direct[0, guide], 0)
    assert np.linalg.norm(direct[0, tip, 3:]) > 1
    np.testing.assert_array_equal(direct, dirty)
    torque_change = moved[0, tip, :3] - dirty[0, tip, :3]
    assert np.linalg.norm(torque_change) > 1
    assert np.dot(torque_change, reference[3, tip, :3] - reference[2, tip, :3]) > 0
    np.testing.assert_array_equal(moved[1::3], wrapped[1::3])
    np.testing.assert_array_equal(relocated, moved)

    clipped = [port[1:2].copy() for port in ports]
    clipped[1].fill(1)
    args = [np.broadcast_to(port, (128 * group, *port.shape[1:])).reshape(shape).copy()
            for port, shape in zip(clipped, kernel.shapes, strict=True)]
    if compiled:
        result = replay(args)
    else:
        with _testing.simulator_only():
            result = kernel.simulate_batch(*args)
    expected = spatial_tendon_body_force(model, *clipped)
    _testing.assert_kernel_fields('rne_postconstraint', '*', {'cfrc_ext': result[0, :1]}, {'cfrc_ext': expected})
    np.testing.assert_array_equal(result, 0)
