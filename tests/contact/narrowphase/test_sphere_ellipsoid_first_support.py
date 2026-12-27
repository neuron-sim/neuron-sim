"""sphere_ellipsoid_first_support: the first legacy support point of a sphere against an ellipsoid short axis, written into the candidate slot."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.contact.narrowphase.cylinder_cylinder_contacts import _dot, _mv
from neuron_sim.contact.narrowphase.sphere_ellipsoid_libccd import sphere_ellipsoid_libccd
from neuron_sim.runtime import loader
from neuron_sim.runtime.launcher import run_segment
from tests.support.fixtures import assert_fields
from neuron_sim.contact.core.contact_compact.reference import compact
from tests.contact.narrowphase.test_sphere_ellipsoid_libccd import _scene
from tests.support import compiled as compiler


SEGMENT = 'narrowphase_sphere_ellipsoid'
SHALLOW = np.float32(0.32499998807907104)
SHORT_AXIS = 0.20000000298023224
CASES = {
    'shallow': (SHALLOW, 1),
    'just_outside': (np.nextafter(SHALLOW, np.float32(np.inf)), 0),
    'penetrating': (0.29, 1),
    'separated': (0.40, 0),
    'coincident': (0., 1),
}


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', [*CASES, 'mixed'])
def test_short_axis(case, dtype):
    rows = list(CASES.values()) if case == 'mixed' else [CASES[case]]
    _compare(rows, dtype)


def test_strict_zero_boundary():
    touch = 0.125 + SHORT_AXIS
    limit = touch - np.finfo(np.float64).eps
    _compare([(touch, 0), (np.nextafter(limit, touch), 0), (limit, 1)], np.float64)


def _compare(rows, dtype):
    mjm = _scene()
    mjm.opt.ccd_iterations = 35
    mjm.opt.ccd_tolerance = dtype(mjm.opt.ccd_tolerance)
    mjm.geom_size[1, 2] = SHORT_AXIS
    mjm.geom_size[:] = mjm.geom_size.astype(dtype)
    model = loader.put_model(mjm)
    data = loader.make_data(model, len(rows), dtype)
    data.geom_xpos.fill(0)
    data.geom_xpos[:, 1, 2] = [distance for distance, _ in rows]
    data.geom_xmat[:] = np.eye(3)
    result = run_segment(model, data, SEGMENT, device='reference')
    packed = compact(model.cast(dtype), result)

    mjd = mujoco.MjData(mjm)
    mujoco.mj_kinematics(mjm, mjd)
    for row, (distance, count) in enumerate(rows):
        mjd.geom_xpos[:] = data.geom_xpos[row]
        mjd.geom_xmat[:] = data.geom_xmat[row].reshape(2, 9)
        mujoco.mj_collision(mjm, mjd)
        assert mjd.ncon == count
        assert result.pair_hit[row, 0] == mjd.ncon
        assert packed.ncon[row] == mjd.ncon
        if mjd.ncon:
            contact = mjd.contact[0]
            assert packed.contact_cand[row, 0] == 0
            np.testing.assert_array_equal(packed.contact_geom[row, 0], contact.geom)
            want = dict(contact_dist=contact.dist, contact_pos=contact.pos, contact_frame=contact.frame.reshape(3, 3))
            got = {name: getattr(packed, name)[row, 0] for name in want}
            if dtype == np.float32 and distance == 0 and got['contact_frame'][0, 0] * contact.frame[0] < 0:
                half_turn = np.array([-1., 1., -1.])
                want['contact_pos'] = contact.pos * half_turn
                want['contact_frame'] = want['contact_frame'] * half_turn
            assert_fields(got, want, SEGMENT + '@mpr', dtype=dtype)


def _reference_bits(pos, mat, size, margin):
    """The initial support in the NumPy reference's arithmetic, without portal traversal."""
    eps = np.finfo(float).eps.item()
    origin = pos[:, 0] - pos[:, 1]
    origin[(np.abs(origin) < eps).all(axis=-1)] = [10 * eps, 0, 0]
    direction = _math.normalize(-origin)
    local1 = _mv(mat[:, 0].swapaxes(-1, -2), direction)
    local2 = _mv(mat[:, 1].swapaxes(-1, -2), -direction)
    half = margin[:, None] * .5
    first = pos[:, 0] + _mv(mat[:, 0], size[:, 0, :1] * local1 + half * local1)
    second = pos[:, 1] + _mv(mat[:, 1], size[:, 1] * _math.normalize(local2 * size[:, 1]) + half * local2)
    vertex = first - second
    cross = np.cross(origin, vertex)
    possible = _dot(vertex, direction) >= eps
    return possible, possible & (_dot(cross, cross) < eps)


def _cases(dtype, count, reverse):
    outside = np.nextafter(SHALLOW, np.float32(np.inf))
    offsets = [(0, 0, SHALLOW), (0, 0, outside), (.38, -.19, .13), (0, 0, 0),
               (.625, 0, 0), (.34, 0, 0), (0, 0, -.40), (.35, 0, .35),
               (2.**-29, 0, 0), (2.**-29, 0, 0)]
    rows = np.arange(count) % len(offsets)
    if reverse:
        rows = rows[::-1]
    model = _scene()
    model.opt.ccd_iterations = 35
    model.opt.ccd_tolerance = dtype(model.opt.ccd_tolerance)
    model.geom_size[1, 2] = SHORT_AXIS
    model.geom_size[:] = model.geom_size.astype(dtype)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)

    pos = np.zeros((count, 2, 3), dtype)
    pos[:, 1] = np.array(offsets, dtype)[rows]
    mat = np.tile(np.eye(3, dtype=dtype), (count, 2, 1, 1))
    mat[rows == 5, 1] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    size = np.tile(model.geom_size.astype(dtype), (count, 1, 1))
    for case, depth in ((8, 2.**-52), (9, 2.**-53)):
        pos[rows == case, 0, 0] = depth - 2.**-29
        size[rows == case, 0, 0] = 2.**-29
        size[rows == case, 1] = [2.**-29, 1.5 * 2.**-29, 2.**-28]
    margin = np.where(rows == 5, .025, 0).astype(dtype)
    hits = np.empty(count, np.int32)
    for env, case in enumerate(rows):
        model.geom_size[:] = size[env]
        data.geom_xpos[:] = pos[env]
        data.geom_xmat[:] = mat[env].reshape(2, 9)
        model.pair_margin[:] = margin[env]
        mujoco.mj_collision(model, data)
        hits[env] = data.ncon
        if case == 0:
            assert data.ncon == 1 and data.contact[0].dist < 0
        elif case == 1:
            assert data.ncon == 0
    numpy_ref_hit, *_ = sphere_ellipsoid_libccd(pos[:, 0], mat[:, 0], size[:, 0], pos[:, 1], mat[:, 1], size[:, 1],
                                           margin=margin, ccd_tolerance=model.opt.ccd_tolerance)
    np.testing.assert_array_equal(numpy_ref_hit, hits)
    np.testing.assert_array_equal(hits, np.isin(rows, [0, 2, 3, 5, 8]))
    inputs = (pos, mat, size, margin)
    possible, segment = _reference_bits(*inputs)
    np.testing.assert_array_equal(possible, hits | (rows == 7))
    np.testing.assert_array_equal(segment, hits * (rows != 2))
    return inputs, (possible, segment)


@pytest.mark.parametrize('reverse', [False, True])
def test_double_reference(reverse):
    _cases(np.float64, 10, reverse)


@pytest.mark.parametrize('count,reverse', [(1, False), (7, False), (7, True), (129, False), (129, True)])
@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2-bir'])
def test_first_support(count, reverse, compiled, tmp_path):
    from neuron_sim.contact.narrowphase import sphere_ellipsoid_first_support as first_support
    from tests.support import kernel_contract_checks as _testing

    inputs, expected = _cases(np.float32, count, reverse)
    group = (count + 127) // 128
    kernel = first_support.build(G=group)
    lanes = np.arange(128 * group)
    lanes[lanes >= count] = 0
    args = [field[lanes].reshape(shape) for field, shape in zip(inputs, kernel.shapes, strict=True)]
    if compiled:
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    for result, want in zip(outputs, expected, strict=True):
        assert result.dtype == np.int32 and result.shape == (128, group, 1, 1)
        np.testing.assert_array_equal(result.ravel(), want[lanes])
