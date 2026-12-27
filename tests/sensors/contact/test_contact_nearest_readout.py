# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
"""contact_nearest_readout: two mindist contact sensors read from the same records, ties included."""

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
from neuron_sim.types import SensorType
from neuron_sim.sensors.contact.sensor_contact_mindist.reference import mindist
from tests.support import compiled as compiler


SOURCE_XML = '''
<mujoco><option cone="elliptic"/>
  <worldbody><geom name="floor" type="plane" size="3 3 .1"/>
    <body pos="0 0 .125"><joint type="slide"/><geom size=".25"/></body>
    <body pos="1 0 .1875"><joint type="slide"/><geom size=".25"/></body>
  </worldbody><sensor>
    <contact geom1="floor" reduce="mindist" data="force dist pos normal tangent"/>
  </sensor>
</mujoco>'''


def _state(mjm, dtype, distances):
    state = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, state)
    assert state.ncon == 2
    state.contact.dist[:] = distances.astype(dtype)
    state.contact.pos[:] = state.contact.pos.astype(dtype)
    state.contact.frame[1] = np.roll(state.contact.frame[0].reshape(3, 3), 1, axis=0).ravel()
    for contact, force in zip(state.contact, ((2.1, 1., -1.), (7.2, -2., 3.)), strict=True):
        assert contact.dim == 3 and contact.efc_address >= 0
        state.efc_force[contact.efc_address:contact.efc_address + 3] = np.asarray(force, dtype=dtype)
    mujoco.mj_sensorAcc(mjm, state)
    return state


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('gap', [.0625, 2**-32, 0.], ids=['distinct', 'rounded-tie', 'exact-tie'])
def test_min_distance_force_source(dtype, gap):
    mjm = mujoco.MjModel.from_xml_string(SOURCE_XML)
    model = put_model(mjm)
    distances = np.array([-.125, -.125 + gap])
    states = [_state(mjm, dtype, order) for order in (distances, distances[::-1])]
    data = put_data(mjm, states, model, dtype)
    sensors = table(model, (SensorType.CONTACT,))
    matched = match(sensors, data.contact_geom, data.contact_cand >= 0)
    np.testing.assert_array_equal(matched.sum(-1), [[2], [2]])
    valid, index = mindist(matched, data.contact_dist)
    np.testing.assert_array_equal(valid, [[True], [True]])
    force, dist, pos, frame = gather(valid, index, contact_force(model, data)[..., :3],
                                     data.contact_dist, data.contact_pos, data.contact_frame)
    actual = np.concatenate((force, dist[..., None], pos, frame[..., 0, :], frame[..., 1, :]), axis=-1)

    for env, state in enumerate(states):
        contacts = state.contact
        nearest = np.flatnonzero(contacts.dist == contacts.dist.min())
        if len(nearest) == 1:
            np.testing.assert_array_equal(nearest, [env])
        else:
            assert gap == 0 or (dtype == np.float32 and gap == 2**-32)
        slots = slot_of_contact(mjm, state, model)
        if dtype == np.float32 and len(nearest) > 1:
            source, = nearest[slots[nearest] == index[env, 0]]
        else:
            source, = nearest[np.all(contacts.pos[nearest] == state.sensordata[4:7], axis=1)]
            assert index[env, 0] == slots[source]
        wrench = np.empty(6)
        mujoco.mj_contactForce(mjm, state, source, wrench)
        contact = contacts[source]
        expected = np.r_[wrench[:3], contact.dist, contact.pos, contact.frame[:6]]
        assert_fields({'sensordata': actual[env, 0]}, {'sensordata': expected}, 'sensor_acc', dtype=dtype)


XML = '''
<mujoco><option cone="elliptic"/>
  <worldbody><geom name="floor" type="plane" size="3 3 .1"/>
    <body pos="0 0 .125"><joint type="slide"/><geom size=".25"/></body>
    <body pos="1 0 .1875"><joint type="slide"/><geom name="ball" size=".25"/></body>
  </worldbody><sensor>
    <user dim="2"/>
    <contact geom1="floor" reduce="mindist" data="force dist pos normal tangent"/>
    <user dim="2"/>
    <contact geom1="floor" geom2="ball" reduce="mindist" data="force dist pos normal tangent"/>
    <user dim="2"/>
  </sensor>
</mujoco>'''


def _probe(group, layout, count, width):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.contact import contact_nearest_readout as device

    cx = _conv.Context(group)
    sensors = len(layout.sensor_dim)
    target = cx.temp(width, 1)
    cx.fields['sensordata'] = target
    matched = cx.temp(sensors, count)
    fields = [cx.temp(count, size) for size in (6, 1, 3, 9)]
    before = cx.live
    valid, index = device.emit(cx, layout, matched, *fields)
    assert cx.live == before + 8 * group * sensors and cx.instructions['DMA'] == 0
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = (target.slot, valid.slot, index.slot)

    @nki.jit
    def kernel(initial, matched, wrench, dist, pos, frame):
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, field in enumerate((initial, matched, wrench, dist, pos, frame)):
            nisa.dma_copy(dst=slots[num], src=field)
        device.execute_ops(slots, ops)
        result = []
        for num in outputs:
            out = nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[num])
            result.append(out)
        return tuple(result)

    return kernel, cx.peak


@pytest.mark.parametrize('gap', [.0625, 2**-32, 0.], ids=['distinct', 'rounded-tie', 'exact-tie'])
def test_float64_source(gap):
    test_min_distance_force_source(np.float64, gap)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                     pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_nearest_readout(nenv, compiled, tmp_path):
    import nki
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string(XML)
    model = put_model(mjm)
    layout = table(model, (SensorType.CONTACT,))
    states = []
    for gap in (.0625, 2**-32, 0.):
        pair = np.array([-.125, -.125 + gap])
        states.extend(_state(mjm, np.float32, order) for order in (pair, pair[::-1]))
    missing = mujoco.MjData(mjm)
    missing.qpos[:] = 2
    mujoco.mj_forward(mjm, missing)
    assert missing.ncon == 0
    states.append(missing)
    data = put_data(mjm, states, model, np.float32)
    matched = match(layout, data.contact_geom, data.contact_cand >= 0)
    force = contact_force(model, data)
    frames = data.contact_frame.reshape(*data.contact_dist.shape, 9)
    lanes = np.arange(nenv) % len(states)
    width = mjm.nsensordata
    initial = (1000 + np.arange(nenv * width, dtype=np.float32)).reshape(nenv, width)
    group = (nenv + 127) // 128
    padded = np.minimum(np.arange(128 * group), nenv - 1)
    resident = [matched.astype(np.float32), force, data.contact_dist[..., None], data.contact_pos, frames]
    args = [field[padded].reshape(128, group, *field.shape[1:])
            for field in (initial[..., None], *(field[lanes] for field in resident))]
    kernel, _ = _probe(group, layout, matched.shape[-1], width)
    if compiled:
        neff, result = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            result = nki.simulate(kernel)(*args)
    actual, valid, index = [out.reshape(128 * group, -1)[:nenv] for out in result]
    np.testing.assert_array_equal(valid, matched[lanes].any(axis=-1))
    oracle = initial.astype(np.float64)
    for env, lane in enumerate(lanes):
        state = states[lane]
        expected = state.sensordata.copy()
        if state.ncon:
            slots = slot_of_contact(mjm, state, model)
            nearest = np.flatnonzero(state.contact.dist == state.contact.dist.min())
            np.testing.assert_array_equal(nearest, [lane] if lane < 2 else [0, 1])
            selected, = nearest[slots[nearest] == index[env, 0]]
            assert index[env, 1] == slots[1]
            if len(nearest) > 1:
                alternate = copy.copy(state)
                alternate.contact.dist[1 - selected] = 0
                mujoco.mj_sensorAcc(mjm, alternate)
                first = layout.address[:13]
                expected[first] = alternate.sensordata[first]
        else:
            np.testing.assert_array_equal(index[env], 0)
        oracle[env, layout.address] = expected[layout.address]
    numpy_ref = initial.copy()
    pieces = gather(valid.astype(bool), index, force[lanes, :, :3], data.contact_dist[lanes, :, None],
                    data.contact_pos[lanes], frames[lanes, :, :6])
    numpy_ref[:, layout.address] = np.concatenate(pieces, axis=-1).reshape(nenv, -1)
    got = {'sensordata': actual}
    assert_fields(got, {'sensordata': oracle}, 'sensor_acc', dtype=np.float32)
    _testing.assert_kernel_fields('sensor_acc', '*', got, {'sensordata': numpy_ref})
    guards = np.setdiff1d(np.arange(width), layout.address)
    np.testing.assert_array_equal(actual[:, guards], initial[:, guards])
