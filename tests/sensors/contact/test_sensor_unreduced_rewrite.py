"""sensor_unreduced_rewrite: two resident frames of a reduce="none" contact sensor against the host refresh."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import make_data, put_model
from neuron_sim.sensors.contact.contact_sensor_none_refresh import refresh
from tests.support import compiled
from tests.support.fixtures import assert_fields


def _two_frames(model, sensor, group, count):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.contact import sensor_unreduced_rewrite as device

    cx = _conv.Context(group)
    matched = cx.temp(1, count)
    for name, width in (('contact_dist', 1), ('contact_pos', 3), ('contact_frame', 9)):
        cx.fields[name] = cx.temp(count, width)
    flip = cx.temp(count, 1)
    target = cx.fields['sensordata'] = cx.temp(model.nsensordata, 1)
    resident = cx.live
    device.emit(cx, model, sensor, matched, flip=flip)
    assert cx.live == resident
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    target_slot = target.slot

    @nki.jit
    def kernel(initial, mask0, dist0, pos0, frame0, flip0, mask1, dist1, pos1, frame1, flip1):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[target_slot], src=initial)
        snapshots = []
        for inputs in ((mask0, dist0, pos0, frame0, flip0), (mask1, dist1, pos1, frame1, flip1)):
            for index, field in enumerate(inputs):
                nisa.dma_copy(dst=slots[index], src=field)
            device.execute_ops(slots, ops)
            snapshot = nl.ndarray(shapes[target_slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=snapshot, src=slots[target_slot])
            snapshots.append(snapshot)
        return tuple(snapshots)

    return kernel, cx


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv,channels,capacity', [(1, 'dist', 2), (7, 'pos normal', 3), (129, 'dist pos normal', 3)])
def test_two_frames(backend, nenv, channels, capacity, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    xml = f'''<mujoco><worldbody><geom name="floor" type="plane" size="1 1 .1"/>
      <body><joint name="lift" type="slide"/><geom size=".1"/></body></worldbody><sensor>
      <jointvel joint="lift"/><contact name="target" geom2="floor" reduce="none" num="{capacity}" data="{channels}"/>
      <jointvel joint="lift"/></sensor></mujoco>'''
    mjm = mujoco.MjModel.from_xml_string(xml)
    model = put_model(mjm)
    sensor = mjm.sensor('target').id
    start = int(model.sensor_adr[sensor])
    stop = start + int(model.sensor_dim[sensor])
    count, group = 5, (nenv + 127) // 128
    lanes = 128 * group
    envs = np.arange(lanes)
    kernel, cx = _two_frames(model, sensor, group, count)
    seed = (31 + np.arange(lanes * model.nsensordata, dtype=np.float32)).reshape(lanes, -1)
    data = make_data(model, lanes, np.float32).replace(sensordata=seed)
    args = [seed.reshape(128, group, -1, 1)]
    expected = []
    for step in range(2):
        mask = np.zeros((lanes, count), bool)
        mask[:, [0, 2, 4][:capacity]] = True
        if step:
            mask[envs % 3 != 1] = False
            mask[envs % 3 == 0, 3] = True
        tag = (10000 * step + 10 * envs[:, None] + np.arange(count) + 1).astype(np.float32)
        pos = tag[..., None] + np.arange(3, dtype=np.float32)
        frame = tag[..., None, None] + np.arange(9, dtype=np.float32).reshape(3, 3)
        flip = tag % 2 == 0
        data = refresh(model, data.replace(contact_dist=tag, contact_pos=pos, contact_frame=frame), sensor,
                       mask, flip=flip)
        expected.append(data.sensordata[:nenv])
        for field, shape in zip((mask, tag, pos, frame, flip), cx.shapes[:5], strict=True):
            args.append(field.astype(np.float32).reshape(shape))
    if backend == 'nki':
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    else:
        compiler = compiled.namespace()
        neff, outputs = compiler['compile_trn2'](kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    for output, reference in zip(outputs, expected, strict=True):
        actual = output.reshape(lanes, -1)[:nenv]
        assert_fields({'sensordata': actual}, {'sensordata': reference}, 'sensor_pos', dtype=np.float32)
        np.testing.assert_array_equal(actual[:, start:stop], reference[:, start:stop])
        np.testing.assert_array_equal(actual[:, :start], seed[:nenv, :start])
        np.testing.assert_array_equal(actual[:, stop:], seed[:nenv, stop:])
    records = actual[:, start:stop].reshape(nenv, capacity, -1)
    np.testing.assert_array_equal(records[::3, 1:], 0)
    np.testing.assert_array_equal(records[2::3], 0)
