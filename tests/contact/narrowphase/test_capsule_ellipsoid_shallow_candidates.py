"""capsule_ellipsoid_shallow_candidates: the shallow capsule-ellipsoid branch written into its resident candidate slot."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.runtime.loader import make_data, put_model
from tests.support import compiled as compiler
from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.narrowphase_capsule_ellipsoid import reference as formal
from tests.contact.narrowphase.test_capsule_ellipsoid_shallow_reference import FIELDS, MODEL, SEGMENT
from neuron_sim.runtime.launcher import run_segment


PAIR_MODEL = """<mujoco><default><geom contype="0" conaffinity="0"/></default><worldbody>
  <geom name="plane" type="plane" size="1 1 .1" pos="0 0 -2"/>
  <body><freejoint/><geom name="left" type="ellipsoid" size=".15 .10 .06"/></body>
  <body><freejoint/><geom name="cap" type="capsule" size=".08 .32"/></body>
  <body><freejoint/><geom name="right" type="ellipsoid" size=".15 .10 .06"/></body>
</worldbody><contact><pair geom1="plane" geom2="cap"/><pair geom1="left" geom2="cap"/>
  <pair geom1="cap" geom2="right" margin=".025"/></contact></mujoco>"""

IDENTITY = (1, 0, 0, 0)
CASES = {
    'middle': ((.207, .009, .11), IDENTITY, IDENTITY, True),
    'upper': ((.05, .01, .435), IDENTITY, IDENTITY, True),
    'lower': ((.04, .015, -.424), IDENTITY, IDENTITY, True),
    'rotated': ((.14, .01, .23), (.96, .21, .15, -.09), (.83, .1, -.4, .25), True),
    'deep': ((.085, .046, .07), IDENTITY, (.96, .21, .15, -.09), True),
    'separated': ((.41, .02, .11), IDENTITY, IDENTITY, False),
    'frame_boundary': ((.1 * np.sqrt(3), .1 - 1e-8, 0), IDENTITY, IDENTITY, True),
}


def boundary_record(actual, record):
    normal = record['cand_frame'][0]
    assert abs(normal[1] - .5) <= 16 * np.finfo(np.float32).eps * .5
    alternatives = []
    for axis in np.eye(3)[1:]:
        tangent = axis - normal * (normal @ axis)
        tangent /= np.linalg.norm(tangent)
        frame = np.stack((normal, tangent, np.cross(normal, tangent)))
        alternatives.append(dict(record, cand_frame=frame))
    return min(alternatives, key=lambda row: np.linalg.norm(row['cand_frame'] - actual['cand_frame']))


def compare(names, dtype):
    ref = mujoco.MjModel.from_xml_string(PAIR_MODEL)
    cap, left, right = (ref.geom(name).id for name in ('cap', 'left', 'right'))
    if 'frame_boundary' in names:
        ref.geom_size[left] = .15
    ref.geom_size[:] = ref.geom_size.astype(dtype)
    ref.pair_margin[:] = ref.pair_margin.astype(dtype)
    model = put_model(ref)
    layout = make_contact_layout(model)
    family = next(group for group in layout.families if group.name == 'capsule_ellipsoid')
    slots = np.arange(layout.ncand)[family.slots]
    slot_of = dict(zip(map(tuple, layout.pair_geom[family.pairs]), slots, strict=True))
    data = make_data(model, len(names), dtype)
    expected = []
    for env, name in enumerate(names):
        offset, cap_quat, left_quat, left_valid = CASES[name]
        state = mujoco.MjData(ref)
        center = np.array((.02, -.014, .031))
        state.qpos[7:10] = center
        state.qpos[10:14] = cap_quat / np.linalg.norm(cap_quat)
        state.qpos[:3] = center + offset
        state.qpos[3:7] = left_quat / np.linalg.norm(left_quat)
        right_valid = name not in ('rotated', 'separated')
        state.qpos[14:17] = center + ([-.245, 0, .11] if right_valid else [-1, 0, 0])
        mujoco.mj_kinematics(ref, state)
        state.geom_xpos[:] = state.geom_xpos.astype(dtype)
        state.geom_xmat[:] = state.geom_xmat.astype(dtype)
        data.geom_xpos[env] = state.geom_xpos
        data.geom_xmat[env] = state.geom_xmat.reshape(-1, 3, 3)
        mujoco.mj_collision(ref, state)
        records = {slot_of[tuple(row.geom)]: dict(cand_dist=row.dist, cand_pos=row.pos.copy(),
                   cand_frame=row.frame.reshape(3, 3).copy()) for row in state.contact}
        assert state.ncon == len(records) == int(left_valid) + int(right_valid)
        assert (slot_of[cap, left] in records) == left_valid
        assert (slot_of[cap, right] in records) == right_valid
        expected.append(records)

    for field in FIELDS:
        values = getattr(data, field)
        values[:] = np.arange(values.size).reshape(values.shape) + 17
    before = {field: getattr(data, field).copy() for field in FIELDS}
    result = run_segment(model, data, SEGMENT, device='reference')
    foreign = np.setdiff1d(np.arange(layout.ncand), slots)
    assert foreign.size
    for field in FIELDS:
        np.testing.assert_array_equal(getattr(result, field)[:, foreign], before[field][:, foreign])
        np.testing.assert_array_equal(getattr(data, field), before[field])
    np.testing.assert_array_equal(result.ncon, 0)
    np.testing.assert_array_equal(result.contact_cand, -1)
    for env, records in enumerate(expected):
        valid = result.cand_dist[env, slots] != CONTACT_INACTIVE_DIST
        np.testing.assert_array_equal(valid, [slot in records for slot in slots])
        assert np.count_nonzero(valid) == len(records)
        for slot in slots:
            actual = {field: getattr(result, field)[env, slot] for field in FIELDS}
            if slot in records:
                record = records[slot]
                if dtype == np.float32 and names[env] == 'frame_boundary' and slot == slot_of[cap, left]:
                    record = boundary_record(actual, record)
                assert_fields(actual, record, SEGMENT, dtype=dtype)
            else:
                np.testing.assert_array_equal(actual['cand_pos'], 0)
                np.testing.assert_array_equal(actual['cand_frame'], 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('name', CASES)
def test_pair(name, dtype):
    compare([name], dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_mixed(dtype):
    compare(['lower', 'rotated', 'separated', 'upper', 'middle', 'deep', 'separated'], dtype)


def _scene(count, tied, dtype):
    xml = MODEL
    if count > 128:
        xml = xml.replace('<geom name="ell"', '<geom name="other" type="ellipsoid" size=".15 .1 .06" pos="3 1 2"/>'
                          '<geom name="ell"').replace('<contact>', '<contact><pair geom1="cap" geom2="other"/>')
    ref = mujoco.MjModel.from_xml_string(xml)
    cap, ell = (ref.geom(name).id for name in ('cap', 'ell'))
    if tied:
        ref.geom_size[ell] = .15
        ref.geom_quat[ell] = (1, 0, 0, 0)
    ref.geom_size[:] = ref.geom_size.astype(dtype)
    model = put_model(ref)
    layout = make_contact_layout(model)
    ((_, slot, width),) = layout.candidates[(*sorted((cap, ell)), 3)]
    assert width == 1 and 0 < slot < layout.ncand - 1
    if count > 128:
        assert slot > next(f.slots.start for f in layout.families if f.name == 'capsule_ellipsoid')
    data = make_data(model, count, dtype)
    records = []
    for env in range(count):
        state = mujoco.MjData(ref)
        hit = env % 4 != 1
        offsets = ((.196, .103, .073), (.5, .103, .073), (.19, .103, .35), (.19, .103, -.35))
        state.qpos[:3] = -np.array(CASES['frame_boundary'][0]) if tied else offsets[env % 4]
        mujoco.mj_kinematics(ref, state)
        angle = (env % 7) * .14
        cosine, sine = np.cos(angle), np.sin(angle)
        rotation = np.array(((1, 0, 0), (0, cosine, -sine), (0, sine, cosine)))
        data.geom_xpos[env] = state.geom_xpos @ rotation.T + env / 128
        data.geom_xmat[env] = rotation @ state.geom_xmat.reshape(-1, 3, 3)
        state.geom_xpos[:] = data.geom_xpos[env]
        state.geom_xmat[:] = data.geom_xmat[env].reshape(-1, 9)
        mujoco.mj_collision(ref, state)
        assert state.ncon == int(hit)
        if hit:
            row = state.contact[0]
            assert tuple(row.geom) == (cap, ell) and row.dist < 0
            records.append(dict(cand_dist=row.dist, cand_pos=row.pos.copy(), cand_frame=row.frame.reshape(3, 3).copy()))
        else:
            records.append(dict(cand_dist=CONTACT_INACTIVE_DIST, cand_pos=np.zeros(3), cand_frame=np.zeros((3, 3))))
    for field in FIELDS:
        values = getattr(data, field)
        values[:] = -17 - np.arange(values.size).reshape(values.shape)
    return model, data, slot, records


def _compare(actual, records, tied, dtype):
    if tied and dtype == np.float32:
        records = [boundary_record({name: value[env] for name, value in actual.items()}, row)
                   for env, row in enumerate(records)]
    expected = {field: np.asarray([row[field] for row in records]) for field in FIELDS}
    valid = expected['cand_dist'] < 0
    assert_fields({'valid': actual['cand_dist'] < 0}, {'valid': valid}, SEGMENT, dtype=dtype)
    assert_fields(actual, expected, SEGMENT, dtype=dtype)
    for field in FIELDS:
        np.testing.assert_array_equal(actual[field][~valid], expected[field][~valid].astype(dtype))
    return [float(np.max(abs(actual[name] - expected[name]))) for name in FIELDS]


@pytest.mark.parametrize('count,tied', [(1, False), (7, False), (129, False), (1, True)])
def test_reference_shallow(count, tied):
    model, data, slot, records = _scene(count, tied, np.float64)
    numpy_ref = formal.run(model, data)
    _compare({name: getattr(numpy_ref, name)[:, slot] for name in FIELDS}, records, tied, np.float64)


@pytest.mark.parametrize('count,tied', [(1, False), (7, False), (129, False), (1, True)])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('bir', marks=pytest.mark.compiled)])
def test_shallow(level, count, tied, tmp_path):
    dtype = np.float32
    model, data, slot, records = _scene(count, tied, dtype)
    numpy_ref = formal.run(model, data)
    reference = {name: getattr(numpy_ref, name)[:, slot] for name in FIELDS}
    _compare(reference, records, tied, dtype)
    from neuron_sim.contact.narrowphase import capsule_ellipsoid_shallow_candidates as branch
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    kernel = branch.build(model, slice(slot, slot + 1), G=(count + 127) // 128)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    args, = kernel.batches(data)
    if level == 'nki':
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    actual = {}
    others = np.arange(data.cand_dist.shape[1]) != slot
    for name, output in zip(FIELDS, outputs, strict=True):
        before = getattr(data, name)
        rows = output.reshape(-1, *before.shape[1:])[:count]
        np.testing.assert_array_equal(rows[:, others], before[:, others])
        actual[name] = rows[:, slot]
    if tied:
        frames = [boundary_record({'cand_frame': frame}, {'cand_frame': other})['cand_frame']
                  for frame, other in zip(actual['cand_frame'], reference['cand_frame'], strict=True)]
        reference['cand_frame'] = np.stack(frames).astype(dtype)
    _testing.assert_kernel_fields(SEGMENT, '*', actual, reference)


@pytest.mark.simulator
def test_replace_previous_pose():
    from neuron_sim.contact.narrowphase import capsule_ellipsoid_shallow_candidates as branch
    from tests.support import kernel_contract_checks as _testing

    model, data, slot, records = _scene(7, False, np.float32)
    kernel = branch.build(model, slice(slot, slot + 1))
    order = np.roll(np.arange(data.nenv), 1)
    with _testing.simulator_only():
        previous = kernel.simulate(data)
        moved = previous.replace(geom_xpos=data.geom_xpos[order], geom_xmat=data.geom_xmat[order])
        result = kernel.simulate(moved)
    _compare({name: getattr(result, name)[:, slot] for name in FIELDS}, [records[index] for index in order],
             False, np.float32)
    others = np.arange(data.cand_dist.shape[1]) != slot
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(result, name)[:, others], getattr(data, name)[:, others])
