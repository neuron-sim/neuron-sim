"""cylinder_fifth_slot: the fifth legacy cylinder-cylinder contact slot written from the candidate records, against MuJoCo C."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import compiled as compiler
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.narrowphase.narrowphase_cylinder_cylinder.reference import candidates
from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.narrowphase_cylinder_cylinder import reference as narrowphase_cylinder_cylinder


SEGMENT = 'narrowphase_cylinder_cylinder'
FIELDS = ('cand_dist', 'cand_pos', 'cand_frame')


def _slot_records(model, pose, count):
    mujoco.mj_collision(model, pose)
    contact = pose.contact
    assert pose.ncon == count
    np.testing.assert_array_equal(contact.geom, np.tile([0, 2], (count, 1)))
    assert np.all(contact.dist < contact.includemargin)
    left, right = np.triu_indices(count, 1)
    assert np.all(np.linalg.norm(contact.pos[left] - contact.pos[right], axis=1) >
                  .001 * min(model.geom_rbound[[0, 2]]))
    return dict(cand_dist=contact.dist.copy(), cand_pos=contact.pos.copy(),
                cand_frame=contact.frame.copy().reshape(count, 3, 3))


def _compare(actual, expected, dtype):
    assert_fields(actual, {'cand_dist': expected['cand_dist']}, SEGMENT + '@mpr', dtype=dtype)
    assert_fields(actual, {name: expected[name] for name in ('cand_pos', 'cand_frame')}, SEGMENT, dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('height', 'shift', 'trials'), [
    (.64, (0, 0, 0), (0, 1, 2, 3, 4)), (.55, (0, 0, 0), (0, 3, 4)), (.55, (0, 1, 1), (0, 3, 4)),
], ids=['five', 'three', 'three-translated'])
def test_offset_cap_slots(dtype, height, shift, trials):
    source = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option><flag nativeccd="disable" multiccd="enable"/></option>
      <worldbody><geom type="cylinder" size=".2 .3"/><geom type="cylinder" size=".2 .3" pos="4 0 0"/>
        <body pos=".02 .03 {height}"><freejoint/><geom type="cylinder" size=".17 .36"/></body>
      </worldbody></mujoco>''')
    pose = mujoco.MjData(source)
    mujoco.mj_kinematics(source, pose)
    source.geom_size[:] = source.geom_size.astype(dtype)
    source.geom_rbound[:] = np.linalg.norm(source.geom_size[:, :2], axis=1)
    source.opt.ccd_tolerance = dtype(source.opt.ccd_tolerance)
    pose.geom_xpos[:] = (pose.geom_xpos + shift).astype(dtype)
    pose.geom_xmat[:] = pose.geom_xmat.astype(dtype)
    expected = _slot_records(source, pose, len(trials))

    model = loader.put_model(source)
    layout = make_contact_layout(model)
    (_, start, width), = layout.candidates[0, 2, 3]
    (_, neighbor, guard_width), = layout.candidates[1, 2, 3]
    assert width == guard_width == 5 and start + width == neighbor
    data = loader.make_data(model, 1, dtype)
    data.geom_xpos[:] = pose.geom_xpos
    data.geom_xmat[:] = pose.geom_xmat.reshape(-1, 3, 3)
    data.pair_hit[:] = True
    guard = slice(neighbor, neighbor + guard_width)
    data.cand_dist[:] = CONTACT_INACTIVE_DIST
    for name in FIELDS:
        getattr(data, name)[:, start:neighbor] = -17
    before = {name: getattr(data, name)[0, guard].copy() for name in FIELDS}
    result = narrowphase_cylinder_cylinder.candidates(model, data)
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(result, name)[0, guard], before[name], err_msg=name)

    valid = result.cand_dist[0, start:neighbor] < 0
    assert_fields({'valid': valid}, {'valid': np.isin(np.arange(width), trials)}, SEGMENT, dtype=dtype)
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(result, name)[0, start:neighbor][~valid],
                                      CONTACT_INACTIVE_DIST if name == 'cand_dist' else 0, err_msg=name)
    actual = {name: getattr(result, name)[0, start:neighbor][valid] for name in FIELDS}
    if dtype == np.float32 and len(trials) == 3:
        source.geom_size[[0, 2]] = source.geom_size[[2, 0]]
        source.geom_rbound[[0, 2]] = source.geom_rbound[[2, 0]]
        pose.geom_xpos[[0, 2]] = pose.geom_xpos[[2, 0]]
        alternate = _slot_records(source, pose, len(trials))
        alternate['cand_frame'][:, ::2] *= -1
        normals = actual['cand_frame'][:, 0]
        expected = min((expected, alternate), key=lambda group: np.linalg.norm(normals - group['cand_frame'][:, 0]))
    _compare(actual, expected, dtype)


def _records(source, pose, trials):
    mujoco.mj_collision(source, pose)
    assert pose.ncon == len(trials)
    contact = pose.contact
    np.testing.assert_array_equal(contact.geom, np.tile([1, 3], (len(trials), 1)))
    assert np.all(contact.dist < contact.includemargin)
    return dict(cand_dist=contact.dist.copy(), cand_pos=contact.pos.copy(),
                cand_frame=contact.frame.copy().reshape(-1, 3, 3))


def _case(height, dtype):
    source = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option><flag nativeccd="disable" multiccd="enable"/></option><worldbody>
      <geom type="cylinder" size=".2 .3" pos="-4 0 0"/><geom type="cylinder" size=".2 .3"/>
      <geom type="cylinder" size=".2 .3" pos="4 0 0"/><body pos=".02 .03 {height}"><freejoint/>
      <geom type="cylinder" size=".17 .36"/></body></worldbody></mujoco>''')
    pose = mujoco.MjData(source)
    mujoco.mj_kinematics(source, pose)
    source.geom_size[:] = source.geom_size.astype(dtype)
    source.geom_rbound[:] = np.linalg.norm(source.geom_size[:, :2], axis=1)
    source.opt.ccd_tolerance = dtype(source.opt.ccd_tolerance)
    pose.geom_xpos[:] = pose.geom_xpos.astype(dtype)
    pose.geom_xmat[:] = pose.geom_xmat.astype(dtype)
    model = loader.put_model(source)
    layout = make_contact_layout(model)
    (_, left, left_width), = layout.candidates[0, 3, 3]
    (pair, start, width), = layout.candidates[1, 3, 3]
    (_, right, _), = layout.candidates[2, 3, 3]
    assert 0 < start == left + left_width and start + width == right and width == 5
    data = loader.make_data(model, 1, dtype)
    data.geom_xpos[:] = pose.geom_xpos
    data.geom_xmat[:] = pose.geom_xmat.reshape(-1, 3, 3)
    data.pair_hit[:, pair] = True
    result = candidates(model, data)
    fields = {name: getattr(result, name)[0, start:right] for name in FIELDS}
    trials = [0, 1, 2, 3, 4] if height == .64 else [0, 3, 4]
    mask = np.isin(np.arange(width), trials)
    testing.assert_fields({'valid': fields['cand_dist'] < 0}, {'valid': mask}, SEGMENT, dtype=dtype)
    groups = [_records(source, pose, trials)]
    if dtype == np.float32 and len(trials) == 3:
        for array in (source.geom_size, source.geom_rbound, pose.geom_xpos):
            array[[1, 3]] = array[[3, 1]]
        alternate = _records(source, pose, trials)
        alternate['cand_frame'][:, ::2] *= -1
        groups.append(alternate)
    reference = min(groups, key=lambda group: np.linalg.norm(fields['cand_frame'][mask, 0] - group['cand_frame'][:, 0]))
    _compare({name: field[mask] for name, field in fields.items()}, reference, dtype)
    return layout.ncand, (start, width), mask, fields, reference


def _probe(group, capacity, interval):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.narrowphase.cylinder_fifth_slot import emit

    cx = _conv.Context(group)
    tables = [cx.temp(capacity, cols) for cols in (1, 3, 9)]
    records = [cx.temp(interval[1], cols) for cols in (1, 1, 3, 9)]
    emit(cx, *tables, interval, *records)
    assert cx.peak <= _conv.CAPACITY
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(cand_dist, cand_pos, cand_frame, valid, dist, pos, frame):
        tiles = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for idx, field in enumerate((cand_dist, cand_pos, cand_frame, valid, dist, pos, frame)):
            nisa.dma_copy(dst=tiles[idx], src=field)
        _conv.execute_ops(tiles, ops)
        outputs = []
        for idx in range(3):
            out = nl.ndarray(shapes[idx], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[idx])
            outputs.append(out)
        return tuple(outputs)

    return kernel, cx.peak


@pytest.mark.parametrize('height', [.64, .55])
def test_float64_order(height):
    _case(height, np.float64)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                     pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('retire', [False, True], ids=['write', 'retire'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_fifth_slot(nenv, retire, compiled, tmp_path):
    import nki
    from tests.support import kernel_contract_checks as _testing

    cases = [_case(height, np.float32) for height in (.64, .55)]
    capacity, interval = cases[0][:2]
    assert cases[1][:2] == (capacity, interval)
    start, width = interval
    group = (nenv + 127) // 128
    lane = np.arange(128 * group) % nenv
    ids = (lane + lane // 128) % 2
    mask = np.stack([case[2] for case in cases])[ids]
    if retire:
        mask[:, -1] = False
    records = [np.stack([case[3][name] for case in cases])[ids] for name in FIELDS]
    tables = [-1 - np.arange(len(lane) * capacity * cols, dtype=np.float32).reshape(len(lane), capacity, cols)
              for cols in (1, 3, 9)]
    args = [field.reshape(128, group, field.shape[1], -1) for field in (*tables, mask.astype(np.float32), *records)]
    kernel, _ = _probe(group, capacity, interval)
    if compiled:
        neff, outputs = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size
    else:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    actual = {}
    for name, output, before, record in zip(FIELDS, outputs, tables, records, strict=True):
        rows = output.reshape(before.shape)
        outside = np.r_[0:start, start + width:capacity]
        np.testing.assert_array_equal(rows[:, outside], before[:, outside])
        local = rows[:, start:start + width].reshape(record.shape)
        np.testing.assert_array_equal(local[mask], record[mask])
        np.testing.assert_array_equal(local[~mask], CONTACT_INACTIVE_DIST if name == 'cand_dist' else 0.)
        actual[name] = local
    testing.assert_fields({'valid': actual['cand_dist'] < 0}, {'valid': mask}, SEGMENT, dtype=np.float32)
    for case_id in np.unique(ids):
        lanes = ids == case_id
        keep = mask[lanes][0]
        ref = cases[case_id][4]
        _compare({name: field[lanes][:, keep] for name, field in actual.items()},
                 {name: np.repeat(field[keep[cases[case_id][2]]][None], lanes.sum(), axis=0)
                  for name, field in ref.items()}, np.float32)
