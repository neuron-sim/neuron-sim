"""split_incident_face: the incident face split into its clipped convex-convex contact points, ties and mesh faces."""

from functools import cache
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex.static import tables
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex import reference as numpy_ref
from tests.contact.convex_ccd.test_convex_face_four import HEIGHT, _mesh
from tests.constraint.core.test_efc_jac import compile_program
from tests.contact.convex_ccd.test_split_face import SEGMENT, TIE, _pose, _scene


def _poses():
    rng = np.random.default_rng(52)
    return ([(angle, 0., 0.) for angle in np.linspace(-.4, .4, 21)] +
            [(0., gap, 0.) for gap in np.linspace(-.003, .003, 21)] +
            list(zip(rng.uniform(-.4, .4, 8), rng.uniform(-.003, .003, 8), rng.uniform(-.005, .005, 8), strict=True)))


def _match_points(actual, expected):
    assert actual.shape == expected.shape
    order = np.linalg.norm(actual[:, None] - expected, axis=-1).argmin(axis=1)
    np.testing.assert_array_equal(np.sort(order), np.arange(len(actual)))
    return order


def _check(actual, expected, dtype, kernel=False):
    if kernel:
        from tests.support import kernel_contract_checks as _testing

        _testing.assert_kernel_fields(SEGMENT, 'convex', actual,
                                      {key: val.astype(dtype) for key, val in expected.items()})
    testing.assert_fields(actual, expected, SEGMENT, 'convex', dtype)


def _check_group(subject, contour, pos, dist, direction, groups, dtype, kernel=False):
    errors = []
    for face, ring, centers, depths, normal in groups:
        if len(subject) != len(face):
            continue
        try:
            _check({'contact_pos': subject}, {'contact_pos': face}, dtype, kernel)
            order = _match_points(contour, ring)
            np.testing.assert_array_equal((order - np.roll(order, 1)) % len(ring), 1)
            _check({'contact_pos': contour}, {'contact_pos': ring[order]}, dtype, kernel)
            contacts = _match_points(pos, centers)
            _check({'contact_pos': pos, 'contact_dist': dist, 'contact_frame': direction},
                   {'contact_pos': centers[contacts], 'contact_dist': depths[contacts], 'contact_frame': normal},
                   dtype, kernel)
            return np.array([abs(contour - ring[order]).max(), abs(pos - centers[contacts]).max(),
                             abs(dist - depths[contacts]).max(), abs(direction - normal).max()])
        except AssertionError as error:
            errors.append(str(error))
    raise AssertionError(f'not one complete face and contact set: {errors}')


@cache
def _case(pose, dtype, divided, lateral=0.):
    from tests.support.mujoco_reference import gjk32

    angle, gap, slide = pose
    if divided:
        mjm, state = _scene()
        _pose(state)
        normal = np.array([1, 0, (1 + np.sqrt(5)) / 2])
        normal /= np.linalg.norm(normal)
        state.qpos[:3] += gap * normal + [0, slide, 0] + lateral * np.cross(normal, [0, 1, 0])
    else:
        mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><asset>{_mesh('base', 1.25)}{_mesh('tip', .625)}</asset>
          <worldbody><geom type="mesh" mesh="base"/><body><freejoint/><geom type="mesh" mesh="tip"/>
          </body></worldbody></mujoco>''')
        state = mujoco.MjData(mjm)
        state.qpos[:3] = (1.3, .27, 1.875 * HEIGHT - .125)
    mujoco.mj_kinematics(mjm, state)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, np.r_[np.cos(angle / 2), np.sin(angle / 2) * np.array([1, 2, 3]) / np.sqrt(14)])
    rotation = rotation.reshape(3, 3)
    xpos = (state.geom_xpos @ rotation.T).astype(dtype)
    xmat = (rotation @ state.geom_xmat.reshape(2, 3, 3)).astype(dtype)
    state.geom_xpos[:] = xpos
    state.geom_xmat[:] = xmat.reshape(2, 9)
    mjm.mesh_polynormal[:] = mjm.mesh_polynormal.astype(dtype)
    mujoco.mj_collision(mjm, state)
    assert state.ncon == 4
    arith = gjk32.Ar(float)
    with patch.object(gjk32, 'polygonClip', wraps=gjk32.polygonClip) as clip:
        replay = gjk32.pair_contacts(arith, mjm, state, 0, 1, 0, {})
    clip.assert_called_once()
    _, _, ref, _, selected, _, axis, _, _ = clip.call_args.args
    actual = np.array([point for _, point, _ in replay])
    order = _match_points(actual, state.contact.pos)
    _check({'contact_pos': actual}, {'contact_pos': state.contact.pos[order]}, np.float64)

    moving = gjk32.geom_obj(arith, mjm, state, 1, 0, {})
    normals = np.asarray(moving.mesh.polynormal) @ xmat[1].astype(float).T
    scores = normals @ axis
    groups = []
    matched_c = False
    for index in np.flatnonzero(scores - scores.min() <= TIE * abs(scores.min())):
        face = np.array(gjk32.meshFace(arith, moving, index))
        chosen = np.array_equal(face, selected)
        if dtype == np.float64 and not chosen:
            continue
        with patch.object(gjk32, 'witnessOnFace', wraps=gjk32.witnessOnFace) as witness:
            gjk32.polygonClip(arith, len(face) + len(ref), ref, len(ref), face, len(face), axis, normals[index], 0.)
        ring = np.array([call.args[0] for call in witness.call_args_list])
        records = gjk32.polygonClip(arith, 4, ref, len(ref), face, len(face), axis, normals[index], 0.)
        centers = np.array([np.mean((first, second), axis=0) for first, second, _ in records])
        depths = np.array([depth for _, _, depth in records])
        assert len(records) == state.ncon
        if chosen:
            matched_c = True
            order = _match_points(centers, state.contact.pos)
            _check({'contact_pos': centers, 'contact_dist': depths},
                   {'contact_pos': state.contact.pos[order], 'contact_dist': state.contact.dist[order]}, np.float64)
        groups.append((face, ring, centers, depths, state.contact.frame.copy()))
    assert matched_c
    assert len(groups) == (2 if divided and dtype == np.float32 else 1)
    model = loader.put_model(mjm).cast(dtype)
    ((_, _, _, left, right, _, native, _),) = tables(model)
    poses = [(xpos[geom:geom+1], xmat[geom:geom+1]) for geom in (0, 1)]
    hit, _, ids = numpy_ref._penetrating_features(left, right, *poses, numpy_ref._support_search(model, 0),
                                            numpy_ref._support_search(model, 1), model.opt.ccd_iterations)
    assert hit.item()
    data = loader.make_data(model, 1, dtype).replace(geom_xpos=xpos[None], geom_xmat=xmat[None])
    with (patch.object(numpy_ref, '_polygon_clip', wraps=numpy_ref._polygon_clip) as capture,
          patch.object(numpy_ref, '_reduce', wraps=numpy_ref._reduce) as reduce):
        result = numpy_ref.run(model, data)
    capture.assert_called_once()
    reference, subject, ref_mask, arity, ref_axis = capture.call_args.args
    reference = reference[ref_mask]
    _check({'contact_pos': reference}, {'contact_pos': np.array(ref)}, dtype)
    polygon, valid, _, _ = reduce.call_args.args
    live = result.contact_cand[0] >= 0
    assert result.ncon.item() == live.sum() == state.ncon
    baseline = (subject[0, 0, :arity.item()], polygon[valid], result.contact_pos[0, live],
                result.contact_dist[0, live], result.contact_frame[0, live].reshape(-1, 9))
    _check_group(*baseline, groups, dtype)
    fields = (right.vert.T, native.normal.T, xpos[1, :, None], xmat[1].reshape(1, 9), ids.reshape(1, 3),
              reference.T, ref_axis.reshape(3, 1))
    return model, fields, groups, baseline


@pytest.mark.parametrize('pose', _poses())
def test_double(pose):
    _case(pose, np.float64, True)


def test_unsplit_double():
    _case((0., 0., 0.), np.float64, False)


def test_other_fragment_double():
    _case((0., 0., 0.), np.float64, True, lateral=-.30)


@pytest.mark.simulator
def test_mixed_contacts():
    _, _, groups, _ = _case((0., 0., 0.), np.float32, True)
    first, second = groups
    centers = first[2].copy()
    separation = np.linalg.norm(second[2][:, None] - centers, axis=-1).min(axis=1)
    centers[0] = second[2][separation.argmax()]
    mixed = (*first[:2], centers, *first[3:])
    with pytest.raises(AssertionError, match='not one complete face'):
        _check_group(*(field.astype(np.float32) for field in mixed), groups, np.float32, True)


@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)], ids=['nki', 'bir'])
@pytest.mark.parametrize('divided,size', [(False, 1), (True, 51), (True, 129)])
def test_fused(level, divided, size, tmp_path):
    from neuron_sim.contact.convex_ccd import split_incident_face as split
    from tests.support import kernel_contract_checks as _testing

    cases = [_case(pose, np.float32, divided) for pose in (_poses() if divided else [(0., 0., 0.)])]
    if divided:
        cases.append(_case((0., 0., 0.), np.float32, True, lateral=-.30))
    group = (size + 127) // 128
    lanes = np.arange(128 * group) % size % len(cases)
    args = []
    for fields in zip(*(case[1] for case in cases), strict=True):
        values = np.stack(fields).astype(np.float32)[lanes]
        args.append(values.reshape(128, group, *values.shape[1:]))
    kernel = split.build(cases[0][0], group)
    if level == 1:
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        outputs, _, _ = compile_program(kernel, args, tmp_path)
    results = []
    arities = set()
    for lane, case_index in enumerate(lanes[:size]):
        subject, arity, ring, count, valid, depths, centers, frames = (
            value.reshape(-1, *value.shape[2:])[lane].T for value in outputs)
        model, fields, groups, baseline = cases[case_index]
        face = subject[:int(arity.item())]
        np.testing.assert_array_equal(valid, 1)
        actual = (face, ring[:int(count.item())], centers, depths[:, 0], frames)
        results.append(_check_group(*actual, groups, np.float32, True))
        if len(face) == len(baseline[0]):
            _check_group(*actual, [baseline], np.float32, True)
        ((_, _, _, _, _, _, native, _),) = tables(model)
        indices = [index for index, corners in enumerate(native.face) if np.isin(fields[4], corners).all()
                   and native.count[index] == len(face)]
        assert any(_match_face(face, native.face[index, :len(face)], fields) for index in indices)
        arities.add(len(face))
    if divided:
        assert arities == {3, 4}, 'both fragments must be selected in the same invocation'


def _match_face(face, corners, fields):
    expected = (fields[3].reshape(3, 3) @ fields[0][:, corners] + fields[2]).T
    try:
        _check({'contact_pos': face}, {'contact_pos': expected}, np.float32, True)
        return True
    except AssertionError:
        return False
