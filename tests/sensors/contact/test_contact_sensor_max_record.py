# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
"""contact_sensor_max_record: the strongest-contact record of a maxforce sensor, ties and a frame without contacts."""

import copy
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_contact import slot_of_contact
from neuron_sim.runtime.loader import put_data, put_model
from tests.support.fixtures import assert_fields
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.sensors.contact.sensor_contact_gather import gather
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.sensors.contact.sensor_contact_maxforce.reference import select
from neuron_sim.types import SensorType
from neuron_sim.sensors.core.sensor.reference import put
from tests.support import compiled as compiler


XML = '''
<mujoco><option cone="elliptic"/>
  <worldbody><geom name="floor" type="plane" size="3 3 .1"/>
    <body pos="0 0 .12"><joint type="slide"/><geom size=".25"/></body>
    <body pos="1 0 .19"><joint type="slide"/><geom size=".25"/></body>
  </worldbody><sensor>
    <contact geom1="floor" reduce="maxforce" data="force dist pos normal tangent"/>
  </sensor>
</mujoco>'''


def _states(mjm, dtype, scale):
    base = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, base)
    assert base.ncon == 2 and base.contact.dist[0] < base.contact.dist[1]
    base.contact.dist[:] = base.contact.dist.astype(dtype)
    base.contact.pos[:] = base.contact.pos.astype(dtype)
    base.contact.frame[1] = np.roll(base.contact.frame[0].reshape(3, 3), 1, axis=0).ravel()
    states = []
    directions = np.array([[3, 4, 0], [4, 0, -3]])
    for magnitudes in ((1, scale), (scale, 1)):
        state = copy.copy(base)
        forces = (directions * np.array(magnitudes)[:, None]).astype(dtype)
        for con, force in zip(state.contact, forces, strict=True):
            assert con.dim == 3 and con.efc_address >= 0
            state.efc_force[con.efc_address:con.efc_address + 3] = force
        mujoco.mj_sensorAcc(mjm, state)
        states.append(state)
    return states


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scale', [2., 1. + 2**-28, 1.], ids=['swapped', 'rounding', 'tie'])
def test_joint_record(dtype, scale):
    mjm = mujoco.MjModel.from_xml_string(XML)
    model = put_model(mjm)
    states = _states(mjm, dtype, scale)
    data = put_data(mjm, states, model, dtype)
    data = data.replace(sensordata=np.full_like(data.sensordata, np.nan))
    sensors = table(model, (SensorType.CONTACT,))
    matched = match(sensors, data.contact_geom, data.contact_cand >= 0)
    np.testing.assert_array_equal(matched.sum(-1), [[2], [2]])
    wrench = contact_force(model, data)
    index, valid = select(matched, wrench)
    np.testing.assert_array_equal(valid, [[True], [True]])
    force, dist, pos, frame = gather(valid, index, wrench[..., :3], data.contact_dist,
                                     data.contact_pos, data.contact_frame)
    record = np.concatenate((force, dist[..., None], pos, frame[..., 0, :], frame[..., 1, :]), axis=-1)
    actual = put(data, sensors, record[:, 0]).sensordata

    for env, state in enumerate(states):
        slots = slot_of_contact(mjm, state, model)
        selected, = np.flatnonzero(slots == index[env, 0])
        expected = state.sensordata
        c_source, = np.flatnonzero(np.all(state.contact.pos == expected[4:7], axis=1))
        c_wrenches = np.empty((2, 6))
        for contact_id in range(2):
            mujoco.mj_contactForce(mjm, state, contact_id, c_wrenches[contact_id])
        scores = np.sum(c_wrenches[:, :3] ** 2, axis=1)
        tied = scores[0] == scores[1]
        assert tied == (dtype(scale) == 1)
        if not tied:
            assert c_source == 1 - env
        if dtype == np.float32 and tied:
            alternative = copy.copy(state)
            other = alternative.contact[1 - selected].efc_address
            alternative.efc_force[other:other + 3] = 0
            mujoco.mj_sensorAcc(mjm, alternative)
            expected = alternative.sensordata
        else:
            assert selected == c_source
        assert_fields({'sensordata': actual[env]}, {'sensordata': expected}, 'sensor_acc', dtype=dtype)


def _probe(group, sensors, count, width, address):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.sensors.contact import contact_sensor_max_record as joint
    from neuron_sim.contact.slots.sensor_contact_match import kernel as _sensor_contact_match
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    target = cx.temp(width, 1)
    cx.fields['sensordata'] = target
    geom = cx.temp(count, 2, nl.int32)
    active, wrench, dist, pos, frame = [cx.temp(count, size) for size in (1, 6, 1, 3, 9)]
    matched = _sensor_contact_match.emit(cx, sensors, geom, active)
    before = cx.live
    index, valid = joint.emit(cx, matched, wrench, dist, pos, frame, [address])
    assert cx.live == before + 8 * group and cx.instructions['DMA'] == 0
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = (target.slot, index.slot, valid.slot)

    @nki.jit
    def kernel(initial, geom, active, wrench, dist, pos, frame):
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, field in enumerate((initial, geom, active, wrench, dist, pos, frame)):
            nisa.dma_copy(dst=slots[num], src=field)
        joint.execute_ops(slots, ops, _sensor_contact_match.execute_ops)
        result = []
        for num in outputs:
            out = nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[num])
            result.append(out)
        return tuple(result)

    return kernel, cx.peak


@pytest.mark.parametrize('scale', [2., 1. + 2**-28, 1.], ids=['swapped', 'rounding', 'tie'])
def test_float64_source(scale):
    test_joint_record(np.float64, scale)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                     pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,address,width', [(1, 1, 15), (7, 2, 18), (129, 3, 22)])
def test_joint_write(nenv, address, width, compiled, tmp_path):
    import nki
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string(XML)
    model = put_model(mjm)
    sensors = table(model, (SensorType.CONTACT,))
    states = [state for scale in (2., 1. + 2**-28, 1.) for state in _states(mjm, np.float32, scale)]
    missing = mujoco.MjData(mjm)
    missing.qpos[:] = 2
    mujoco.mj_forward(mjm, missing)
    assert not missing.ncon
    states.append(missing)
    data = put_data(mjm, states, model, np.float32)
    wrench = contact_force(model, data)
    active = data.contact_cand >= 0
    matched = match(sensors, data.contact_geom, active)
    numpy_ref_index, numpy_ref_valid = select(matched, wrench)
    lanes = np.arange(nenv) % len(states)
    group = (nenv + 127) // 128
    initial = (1000 + np.arange(nenv * width, dtype=np.float32)).reshape(nenv, width)
    resident = [data.contact_geom, active[..., None].astype(np.float32), wrench, data.contact_dist[..., None],
                data.contact_pos, data.contact_frame.reshape(*active.shape, 9)]
    padded = np.arange(128 * group) % nenv
    args = [field[padded].reshape(128, group, *field.shape[1:])
            for field in (initial[..., None], *(value[lanes] for value in resident))]
    kernel, _ = _probe(group, sensors, active.shape[1], width, address)
    if compiled:
        neff, result = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            result = nki.simulate(kernel)(*args)
    actual, index, valid = [out.reshape(128 * group, -1)[:nenv] for out in result]
    np.testing.assert_array_equal(valid, numpy_ref_valid[lanes])
    numpy_ref = initial.copy()
    oracle = initial.astype(np.float64)
    for env, lane in enumerate(lanes):
        state = states[lane]
        expected = state.sensordata
        if state.ncon:
            selected, = np.flatnonzero(slot_of_contact(mjm, state, model) == index[env, 0])
            forces = np.empty((2, 6))
            for source in range(2):
                mujoco.mj_contactForce(mjm, state, source, forces[source])
            scores = np.sum(forces[:, :3] ** 2, axis=1)
            assert (scores[0] == scores[1]) == (lane >= 2)
            if scores[0] == scores[1]:
                alternative = copy.copy(state)
                other = alternative.contact[1 - selected].efc_address
                alternative.efc_force[other:other + 3] = 0
                mujoco.mj_sensorAcc(mjm, alternative)
                expected = alternative.sensordata
            else:
                assert selected == 1 - lane and index[env, 0] == numpy_ref_index[lane, 0]
        else:
            assert index[env, 0] == -1
        oracle[env, address:address + 13] = expected
    force, dist, pos, frame = gather(numpy_ref_valid[lanes], index, wrench[lanes, :, :3], data.contact_dist[lanes],
                                     data.contact_pos[lanes], data.contact_frame[lanes])
    numpy_ref[:, address:address + 13] = np.concatenate((force, dist[..., None], pos, frame[..., 0, :],
                                                     frame[..., 1, :]), axis=-1)[:, 0]
    got = {'sensordata': actual}
    _testing.assert_kernel_fields('sensor_acc', '*', got, {'sensordata': numpy_ref})
    assert_fields(got, {'sensordata': oracle}, 'sensor_acc', dtype=np.float32)
    guards = (np.arange(width) < address) | (np.arange(width) >= address + 13)
    np.testing.assert_array_equal(actual[:, guards], initial[:, guards])
