"""contact_sensor_sparse_force: contact sensor forces read from the sparse constraint force rows, both cones, both geom orders."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.sensors.contact.contact_sensor_record_slots.reference import record_slots
from neuron_sim.sensors.contact.sensor_contact_gather import gather
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.types import SensorType
from tests.contact.core.test_contact_force import XML, _snapshots
from tests.constraint.core.test_efc_jac import compile_program


def _probe(group, fields, **sensor):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.sensors.contact import contact_sensor_sparse_force as device
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    tiles = [cx.temp(*field.shape[1:], nl.int32 if field.dtype == np.int32 else nl.float32) for field in fields]
    cx.fields['sensordata'] = tiles[0]
    initial = cx.live
    device.emit(cx, *tiles[1:], **sensor)
    assert cx.live == initial and cx.instructions['DMA'] == 0
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(initial_data, matches, intervals, properties, force):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, arg in enumerate((initial_data, matches, intervals, properties, force)):
            nisa.dma_copy(dst=slots[index], src=arg)
        device.execute_ops(slots, ops)
        result = nl.ndarray(shapes[0], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[0])
        return result

    return kernel, cx.peak


def _fixture(cone, capacity, reverse):
    xml = XML.format(cone=cone).replace('<body pos="-1', '<body name="left" pos="-1')
    xml = xml.replace('<sensor>', '<sensor><framepos objtype="body" objname="left"/>')
    xml = xml.replace('<body pos="1', '<body name="right" pos="1')
    xml = xml.replace('</sensor>', '<framepos objtype="body" objname="right"/></sensor>')
    xml = xml.replace('num="3"', f'num="{capacity}"').replace('geom1="floor"', f'geom{2 if reverse else 1}="floor"')
    mjm = mujoco.MjModel.from_xml_string(xml)
    states = _snapshots(mjm, np.float32)
    model = put_model(mjm)
    data = put_data(mjm, states, model, np.float32)
    address = int(mjm.sensor_adr[1])
    target = slice(address, address + 3 * capacity)
    oracle = np.stack([state.sensordata for state in states])
    occupied = data.contact_cand >= 0
    np.testing.assert_array_equal(occupied, [[True, False, True]] * 2)
    matched = match(table(model, (SensorType.CONTACT,)), data.contact_geom, occupied)[:, 0]
    ids = np.broadcast_to(np.arange(matched.shape[1]), matched.shape)
    source, valid = record_slots(ids, matched, capacity)
    slot_force = contact_force(model, data)[..., :3].copy()
    flip = data.contact_geom[..., 0 if reverse else 1] == mjm.geom('floor').id
    slot_force[..., 2] *= np.where(flip, -1, 1)
    readings, = gather(valid, source, slot_force)
    numpy_ref = data.sensordata.copy()
    numpy_ref[:, target] = readings.reshape(2, -1)

    dims = make_contact_layout(model).contact_dim
    starts = make_constraint_layout(model).contact_efc_address
    widths = np.where((dims > 1) & (cone == 'pyramidal'), 2 * (dims - 1), dims)
    ends = starts + data.efc_active[:, starts] * widths
    intervals = np.stack((np.broadcast_to(starts, ends.shape), ends), axis=-1).astype(np.int32)
    np.testing.assert_array_equal(np.flatnonzero(data.efc_force[0] != data.efc_force[1]),
                                  np.arange(starts[2], starts[2] + widths[2]))
    if capacity > 1:
        np.testing.assert_array_equal(source[:, 1], 2)
        assert not np.array_equal(readings[0, 0], readings[0, 1])
        assert not np.array_equal(slot_force[0, 1], readings[0, 1])
    props = np.concatenate((data.contact_friction[..., :2], flip[..., None]), axis=-1).astype(np.float32)
    initial = numpy_ref.copy()
    initial[:, target] = np.nan
    fields = initial[..., None], matched[:, None].astype(np.float32), intervals, props, data.efc_force[..., None]
    return fields, numpy_ref, oracle, dict(capacity=capacity, width=int(widths.max()), address=address,
                                      pyramidal=cone == 'pyramidal')


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                     pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('cone,capacity,reverse,nenv', [('elliptic', 3, False, 7), ('pyramidal', 3, False, 7),
                                                        ('pyramidal', 1, True, 1), ('elliptic', 3, True, 129)])
def test_sparse_force(cone, capacity, reverse, nenv, compiled, tmp_path):
    import nki
    from tests.support import kernel_contract_checks as _testing

    from tests.support.mujoco_reference.kernel_compare import metrics

    fields, numpy_ref, oracle, sensor = _fixture(cone, capacity, reverse)
    group = (nenv + 127) // 128
    kernel, _ = _probe(group, fields, **sensor)
    lanes = (np.arange(nenv) + np.arange(nenv) // 128) % 2
    padded = np.pad(lanes, (0, 128 * group - nenv))
    args = [field[padded].reshape(128, group, *field.shape[1:]) for field in fields]
    if compiled:
        result, _, _ = compile_program(SimpleNamespace(function=kernel), args, tmp_path)
    else:
        with _testing.simulator_only():
            result = nki.simulate(kernel)(*args)
    assert result.shape == (128, group, numpy_ref.shape[1], 1)
    actual = result.reshape(-1, numpy_ref.shape[1])[:nenv]
    got = {'sensordata': actual}
    _testing.assert_kernel_fields('sensor_acc', '*', got, {'sensordata': numpy_ref[lanes]})
    bounds = metrics.Tolerances.load().for_model('*').lookup('sensor_acc', 'sensordata', 'float32')
    checked = metrics.check_array('sensordata', actual, oracle[lanes], *bounds, np.float32)
    assert checked.ok and checked.n == actual.size, checked.line()
    address = sensor['address']
    end = address + 3 * capacity
    guards = np.r_[0:address, end:numpy_ref.shape[1]]
    np.testing.assert_array_equal(actual[:, guards], fields[0][lanes][:, guards, 0])
    if capacity > 2:
        records = actual[:, address:end].reshape(nenv, capacity, 3)
        np.testing.assert_array_equal(records[:, 2:], 0)
        np.testing.assert_array_equal(np.any(records[0] != records[1], axis=-1), [False, True, False])
