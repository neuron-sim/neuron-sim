"""capsule_cylinder_query_positions: the four ordered perturbed-pose query hits and positions handed to contact selection."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.legacy_query_position import legacy_query_position
from neuron_sim.contact.narrowphase.legacy_capsule_cylinder_perturb_pose import legacy_capsule_cylinder_perturb_pose
from neuron_sim.contact.narrowphase.capsule_cylinder_contacts import capsule_cylinder_contacts
from tests.constraint.core.test_efc_jac import compile_program


def _query(model, cap, cyl, poses):
    cap_pos, cap_mat, cyl_pos, cyl_mat = poses
    return capsule_cylinder_contacts(
        cap_pos, cap_mat, model.geom_size[cap], cyl_pos, cyl_mat, model.geom_size[cyl],
        disableflags=model.opt.disableflags, ccd_tolerance=model.opt.ccd_tolerance,
        ccd_iterations=model.opt.ccd_iterations)


def _check(actual, expected, dtype):
    assert_fields({'contact_pos': actual}, {'contact_pos': expected}, 'narrowphase_capsule_cylinder', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('slot', [None, 0, 1], ids=['zero', 'negative', 'positive'])
def test_query_position(dtype, slot, record_property):
    model = mujoco.MjModel.from_xml_string('''<mujoco>
      <option><flag nativeccd="disable" multiccd="disable"/></option>
      <worldbody><geom name="cyl" type="cylinder" size=".3125 4"/>
        <body pos=".375 0 .25"><freejoint/><geom name="cap" type="capsule" size=".125 3"/></body>
      </worldbody><contact><pair geom1="cap" geom2="cyl"/></contact></mujoco>''')
    model.opt.ccd_tolerance = dtype(model.opt.ccd_tolerance)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    cap, cyl = model.geom('cap').id, model.geom('cyl').id
    poses = tuple(array[[geom]].astype(dtype) for geom in (cap, cyl)
                  for array in (data.geom_xpos, data.geom_xmat.reshape(-1, 3, 3)))
    cap_mat = poses[1]
    hit, _, primary, frame = _query(model, cap, cyl, poses)
    assert hit[0, 0]
    pivot = primary[:, 0]
    if slot is not None:
        moved = legacy_capsule_cylinder_perturb_pose(*poses, pivot, frame[:, 0, 0])
        poses = tuple(array[:, slot] for array in moved)

    for geom, pos, mat in ((cap, *poses[:2]), (cyl, *poses[2:])):
        data.geom_xpos[geom] = pos[0]
        data.geom_xmat[geom] = mat.ravel()
    mujoco.mj_collision(model, data)
    np.testing.assert_array_equal(data.contact[0].geom, (cap, cyl))
    expected = data.contact[0].pos[None].copy()

    hit, _, pos, _ = _query(model, cap, cyl, poses)
    assert hit[0, 0]
    query = pos[:, 0].copy()
    direct = legacy_query_position(pos[:, 0])
    undo = cap_mat @ poses[1].swapaxes(-1, -2)
    inverse = pivot + (undo @ (query - pivot)[..., None])[..., 0]
    for name, value in [('query', query), ('direct', direct), ('inverse', inverse), ('c', expected)]:
        record_property(name, value.tolist())
    np.testing.assert_array_equal(direct, query)
    _check(direct, expected, dtype)
    if slot is not None:
        with pytest.raises(AssertionError, match='contact_pos:'):
            _check(inverse, expected, dtype)
    else:
        _check(inverse, expected, dtype)


def _matrix(quat):
    quat = np.array(quat, dtype=np.float64)
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, quat / np.linalg.norm(quat))
    return mat.reshape(3, 3)


_CASES = (
    ((.32, -.43, .17), (4, 1, -2, 3), (-.16, .08, .45), (2, 3, 4, -1), (.05, -.21, .31), (2, 1, -2)),
    ((-.25, .56, -.33), (3, -2, 1, 4), (.18, .26, .19), (1, 4, -3, 2), (-.08, .39, .07), (1, -3, 2)),
)


def _inputs(case, dtype, tie):
    cap, capquat, cyl, cylquat, point, normal = _CASES[case]
    normal = np.array((.5, .5, np.sqrt(.5)) if tie else normal)
    fields = (cap, _matrix(capquat), cyl, _matrix(cylquat), point, normal / np.linalg.norm(normal))
    return tuple(np.asarray(value, dtype=dtype) for value in fields)


def _c_sequence(cap, capmat, cyl, cylmat, point, normal, seed):
    tangent = np.cross(np.cross(normal, seed), normal)
    mujoco.mju_normalize3(tangent)
    result = []
    for axis in (tangent, np.cross(normal, tangent)):
        for angle in (-.001, .001):
            quat, rot = np.empty(4), np.empty(9)
            mujoco.mju_axisAngle2Quat(quat, axis, angle)
            mujoco.mju_quat2Mat(rot, quat)
            rot = rot.reshape(3, 3)
            poses = []
            for pos, mat, rotation in ((cap, capmat, rot), (cyl, cylmat, rot.T.copy())):
                rel, rotated = point - pos, np.empty(3)
                newmat = np.empty((3, 3))
                mujoco.mju_mulMatVec(rotated, rotation, rel)
                mujoco.mju_mulMatMat(newmat, rotation, mat)
                poses.extend((pos - (rotated - rel), newmat))
            result.append(poses)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('cases', 'tie'), [((0,), False), ((1,), False), ((1, 0), False), ((0,), True)],
                         ids=['oblique-y', 'oblique-z', 'mixed', 'threshold'])
def test_query_poses(cases, tie, dtype):
    inputs = tuple(np.stack(field) for field in zip(*(_inputs(case, dtype, tie) for case in cases), strict=True))
    original = tuple(value.copy() for value in inputs)
    actual = legacy_capsule_cylinder_perturb_pose(*inputs)
    for value, snapshot in zip(inputs, original, strict=True):
        np.testing.assert_array_equal(value, snapshot)
    for value, pose in zip(actual, original[:4], strict=True):
        assert value.shape == (len(cases), 4, *pose.shape[1:]) and value.dtype == dtype

    for env in range(len(cases)):
        *poses, point, normal = (value[env].astype(np.float64) for value in original)
        mujoco.mju_normalize3(normal)
        use_y = abs(normal[1]) < .5
        seeds = [np.eye(3)[1 if use_y else 2]]
        if dtype == np.float32 and np.float32(abs(normal[1])) == .5:
            seeds.append(np.eye(3)[2 if use_y else 1])
        sequences = [_c_sequence(*poses, point, normal, seed) for seed in seeds]
        expected = min(sequences, key=lambda seq: np.linalg.norm(actual[1][env] - [pose[1] for pose in seq]))
        for query, pose in enumerate(expected):
            for side in (0, 2):
                got = dict(geom_xpos=actual[side][env, query], geom_xmat=actual[side + 1][env, query])
                want = dict(geom_xpos=pose[side], geom_xmat=pose[side + 1])
                assert_fields(got, want, 'kinematics', dtype=dtype)

SEGMENT = 'narrowphase_capsule_cylinder'
ORDERS = ((0, 1, 2, 3), (2, 4, 0, 2), (3, 0, 4, 1))


def _program(group):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.narrowphase.capsule_cylinder_query_positions import emit

    cx = _conv.Context(group)
    outputs = emit(cx, cx.temp(4, 1, nl.int32), cx.temp(4, 3))
    dests = tuple(tile.slot for tile in outputs)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(valid, pos):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, arg in enumerate((valid, pos)):
            nisa.dma_copy(dst=slots[index], src=arg)
        _conv.execute_ops(slots, ops)
        result = []
        for dest in dests:
            out = nl.ndarray(shapes[dest], dtypes[dest], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[dest])
            result.append(out)
        return tuple(result)

    return kernel, cx.peak


def _queries(dtype, oblique):
    model = mujoco.MjModel.from_xml_string('''<mujoco><option><flag multiccd="disable" nativeccd="disable"/></option>
        <worldbody><geom name="cyl" type="cylinder" size=".3125 4"/><body><freejoint/>
        <geom name="cap" type="capsule" size=".125 3"/></body></worldbody>
        <contact><pair geom1="cap" geom2="cyl"/></contact></mujoco>''')
    model.opt.ccd_tolerance = dtype(model.opt.ccd_tolerance)
    data = mujoco.MjData(model)
    cap, cyl = model.geom('cap').id, model.geom('cyl').id
    theta = np.pi / 6 if oblique else 0
    cap_pos = (.375 * np.cos(theta), .375 * np.sin(theta), .25)
    poses = tuple(np.asarray(value, dtype=dtype) for value in (cap_pos, np.eye(3), np.zeros(3), np.eye(3)))

    def c_contact(cap_x, cap_mat, cyl_x, cyl_mat):
        for geom, loc, mat in ((cap, cap_x, cap_mat), (cyl, cyl_x, cyl_mat)):
            data.geom_xpos[geom], data.geom_xmat[geom] = loc, mat.ravel()
        mujoco.mj_collision(model, data)
        assert data.ncon <= 1
        if data.ncon:
            np.testing.assert_array_equal(data.contact[0].geom, (cap, cyl))
            return data.contact[0].pos.copy(), data.contact[0].frame[:3].copy()
        return None, None

    point, normal = c_contact(*poses)
    mujoco.mju_normalize3(normal)
    seed = 1 if abs(normal[1]) < .5 else 2
    tied = dtype == np.float32 and abs(abs(normal[1]) - .5) <= 16 * np.finfo(dtype).eps * .5
    assert tied == (dtype == np.float32 and oblique)
    banks = []
    for axis in ((seed, 3 - seed) if tied else (seed,)):
        moved = _c_sequence(*(pose.astype('d') for pose in poses), point, normal, np.eye(3)[axis])
        moved.append(((8, 0, 0), np.eye(3), np.zeros(3), np.eye(3)))
        batch = tuple(np.array(field, dtype=dtype) for field in zip(*moved, strict=True))
        valid, _, pos, _ = _query(model, cap, cyl, batch)
        expected = [c_contact(*pose)[0] for pose in zip(*batch, strict=True)]
        mask = np.array([entry is not None for entry in expected])
        np.testing.assert_array_equal(mask, [True, True, True, True, False])
        np.testing.assert_array_equal(valid[:, 0], mask)
        banks.append((valid[:, 0], pos[:, 0], mask, np.array([np.zeros(3) if p is None else p for p in expected])))
    return banks


def _batch(count, dtype):
    banks = [_queries(dtype, oblique) for oblique in (False, True)]
    valid, pos, references = [], [], []
    for lane in range(count):
        options = banks[lane % 2]
        chosen = options[(lane // 2) % len(options)]
        order = list(ORDERS[lane % len(ORDERS)])
        valid.append(chosen[0][order])
        pos.append(chosen[1][order])
        references.append([(entry[2][order], entry[3][order]) for entry in options])
    return np.stack(valid), np.stack(pos), references


def _check_c(valid, pos, references):
    for mask, points, options in zip(valid, pos, references, strict=True):
        mask = mask.astype(bool)
        errors = []
        for expected_mask, expected in options:
            np.testing.assert_array_equal(mask, expected_mask)
            try:
                assert_fields({'cand_pos': points[mask]}, {'cand_pos': expected[mask]}, SEGMENT, dtype=points.dtype)
            except AssertionError as error:
                errors.append(str(error))
            else:
                break
        else:
            pytest.fail(f'no legal ordered C result: {errors}')


def test_double_reference():
    valid, pos, refs = _batch(7, np.float64)
    result = pos.copy()
    result[valid] = legacy_query_position(pos[valid])
    _check_c(valid, result, refs)


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
def test_query_positions(level, count, tmp_path, record_property):
    import nki
    from tests.support import kernel_contract_checks as _testing

    valid, pos, refs = _batch(count, np.float32)
    group = (count + 127) // 128
    kernel, peak = _program(group)
    lanes = np.arange(128 * group) % count

    def run(points, directory):
        args = (valid[lanes].reshape(128, group, 4, 1).astype('i'), points[lanes].reshape(128, group, 4, 3))
        if level == 'nki':
            with _testing.simulator_only():
                output = nki.simulate(kernel)(*args)
        else:
            directory.mkdir()
            output, _, stats = compile_program(SimpleNamespace(function=kernel), args, directory)
            record_property('opcodes', str(stats))
        bits, xyz = output
        assert bits.dtype == np.int32 and bits.shape == args[0].shape
        assert xyz.dtype == np.float32 and xyz.shape == args[1].shape
        return bits.reshape(-1, 4)[:count], xyz.reshape(-1, 4, 3)[:count]

    bits, xyz = run(pos, tmp_path / 'base')
    np.testing.assert_array_equal(bits, valid)
    direct = legacy_query_position(pos[valid])
    np.testing.assert_array_equal(xyz[valid], direct)
    _testing.assert_kernel_fields(SEGMENT, '*', {'cand_pos': xyz[valid]}, {'cand_pos': direct})
    _check_c(bits, xyz, refs)
    record_property('peak_bytes_per_partition', peak)
    if count == 7:
        changed = pos.copy()
        changed[1, 2] += [1.5, -.75, 2]
        new_bits, new_xyz = run(changed, tmp_path / 'changed')
        np.testing.assert_array_equal(new_bits, bits)
        np.testing.assert_array_equal(new_xyz[1, 2], changed[1, 2])
        unchanged = valid.copy()
        unchanged[1, 2] = False
        np.testing.assert_array_equal(new_xyz[unchanged], xyz[unchanged])
