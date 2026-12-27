# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
"""contact_maxforce_refresh: a maxforce contact sensor refreshed over two frames, one of them without the contact."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_data, put_model
from tests.support.fixtures import assert_fields
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.types import SensorType
from neuron_sim.sensors.core.sensor.reference import put
from neuron_sim.sensors.contact.sensor_contact_gather import gather
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.sensors.contact.sensor_contact_maxforce.reference import select
from tests.support import compiled as compiler

XML = '''
<mujoco><option cone="elliptic"/>
  <worldbody><geom name="floor" type="plane" size="3 3 .1"/>
    <body><joint name="height" type="slide"/><geom name="ball" size=".25"/></body>
    <body pos="1 0 .19"><joint type="slide"/><geom size=".25"/></body>
  </worldbody><sensor>
    <jointpos joint="height"/>
    <contact geom1="floor" geom2="ball" reduce="maxforce" data="force dist pos normal tangent"/>
    <jointvel joint="height"/>
  </sensor>
</mujoco>'''


def _write(model, data, sensors, counts):
    matched = match(sensors, data.contact_geom, data.contact_cand >= 0)
    np.testing.assert_array_equal(matched.sum(axis=-1)[:, 0], counts)
    wrench = contact_force(model, data)
    index, valid = select(matched, wrench)
    force, dist, pos, frame = gather(valid, index, wrench[..., :3], data.contact_dist,
                                     data.contact_pos, data.contact_frame)
    record = np.concatenate((force, dist[..., None], pos, frame[..., 0, :], frame[..., 1, :]), axis=-1)
    return put(data, sensors, record[:, 0]).sensordata


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('lost_env', [0, 1])
def test_reference_two_frames(dtype, lost_env):
    mjm = mujoco.MjModel.from_xml_string(XML)
    model = put_model(mjm)
    sensors = table(model, (SensorType.CONTACT,))
    states = [mujoco.MjData(mjm) for _ in range(2)]
    seed = np.arange(2 * mjm.nsensordata, dtype=dtype).reshape(2, -1) + 10
    actual = expected = seed
    for step in range(2):
        counts = []
        for env, state in enumerate(states):
            touching = not (step == 1 and env == lost_env)
            counts.append(int(touching))
            state.qpos[0] = dtype(.13 + .02 * (step + env) if touching else .4)
            mujoco.mj_forward(mjm, state)
            assert state.ncon == 1 + touching
            for con in state.contact:
                assert con.dim == 3 and con.efc_address >= 0
                scale = 1 + env + 2 * step + con.geom[1]
                state.efc_force[con.efc_address:con.efc_address + 3] = (
                    np.array([3.1, -.7, .2]) * scale).astype(dtype)
                con.dist = dtype(con.dist)
                con.pos[:] = con.pos.astype(dtype)
                con.frame[:] = con.frame.astype(dtype)
            state.sensordata[:] = expected[env]
            mujoco.mj_sensorAcc(mjm, state)
            if touching:
                assert state.sensordata[mjm.sensor_adr[1]] > 0

        data = put_data(mjm, states, model, dtype).replace(sensordata=actual)
        actual = _write(model, data, sensors, counts)
        expected = np.stack([state.sensordata for state in states])
        assert_fields({'sensordata': actual}, {'sensordata': expected}, 'sensor_acc', dtype=dtype)
        np.testing.assert_array_equal(actual[:, [0, -1]], seed[:, [0, -1]])


def _probe(group, width, layout, count):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.sensors.contact import contact_maxforce_refresh as refresh
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    target = cx.temp(width, 1)
    cx.fields['sensordata'] = target
    geom = cx.temp(count, 2, nl.int32)
    inputs = [cx.temp(count, size) for size in (1, 6, 1, 3, 9)]
    before = cx.live
    refresh.emit(cx, layout, geom, *inputs)
    assert cx.live == before and cx.instructions['DMA'] == 0 and cx.peak <= 212984
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(initial, geom, active, wrench, dist, pos, frame):
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, field in enumerate((initial, geom, active, wrench, dist, pos, frame)):
            nisa.dma_copy(dst=slots[num], src=field)
        refresh.execute_ops(slots, ops)
        out = nl.ndarray(shapes[0], dtypes[0], buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[0])
        return out

    return kernel, cx.peak


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                     pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,lost_parity', [(1, 0), (7, 1), (129, 0)])
def test_refresh(nenv, lost_parity, compiled, tmp_path):
    import nki
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string(XML)
    model = put_model(mjm)
    layout = table(model, (SensorType.CONTACT,))
    states = [mujoco.MjData(mjm) for _ in range(nenv)]
    width = mjm.nsensordata
    group = (nenv + 127) // 128
    lanes = np.arange(128 * group) % nenv
    seed = np.arange(nenv * width, dtype=np.float32).reshape(nenv, width) + 10
    actual, numpy_ref, oracle = seed.copy(), seed.copy(), seed.astype(np.float64)
    kernel = None
    for step in range(2):
        touching = (step == 0) | (np.arange(nenv) % 2 != lost_parity)
        for env, state in enumerate(states):
            state.qpos[0] = np.float32(.13 + .02 * (step + env % 2) if touching[env] else .4)
            mujoco.mj_forward(mjm, state)
            assert state.ncon == 1 + int(touching[env])
            for con in state.contact:
                assert con.dim == 3 and con.efc_address >= 0
                scale = 1 + env + 2 * step + con.geom[1]
                state.efc_force[con.efc_address:con.efc_address + 3] = (
                    np.array([3.1, -.7, .2]) * scale).astype(np.float32)
                con.dist = np.float32(con.dist)
                con.pos[:] = con.pos.astype(np.float32)
                con.frame[:] = con.frame.astype(np.float32)
            state.sensordata[:] = oracle[env]
            mujoco.mj_sensorAcc(mjm, state)
            if touching[env]:
                assert state.sensordata[layout.sensor_adr[0]] > 0

        oracle = np.stack([state.sensordata for state in states])
        data = put_data(mjm, states, model, np.float32).replace(sensordata=numpy_ref)
        numpy_ref = _write(model, data, layout, touching)
        count = data.contact_geom.shape[1]
        if kernel is None:
            kernel, _ = _probe(group, width, layout, count)
        fields = (actual[..., None], data.contact_geom, (data.contact_cand >= 0)[..., None].astype(np.float32),
                  contact_force(model, data), data.contact_dist[..., None], data.contact_pos,
                  data.contact_frame.reshape(nenv, count, 9))
        args = [field[lanes].reshape(128, group, *field.shape[1:]) for field in fields]
        if compiled:
            artifact = tmp_path / f'frame{step}'
            artifact.mkdir()
            neff, result = compiler.compile_trn2(kernel, *args, artifacts_dir=str(artifact), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        else:
            with _testing.simulator_only():
                result = nki.simulate(kernel)(*args)
        actual = result.reshape(-1, width)[:nenv]
        got = {'sensordata': actual}
        _testing.assert_kernel_fields('sensor_acc', '*', got, {'sensordata': numpy_ref})
        assert_fields(got, {'sensordata': oracle}, 'sensor_acc', dtype=np.float32)
        np.testing.assert_array_equal(actual[:, [0, -1]], seed[:, [0, -1]])
