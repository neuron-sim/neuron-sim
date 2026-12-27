"""ellipsoid_witness_geometry: the ellipsoid pair witness distance, position and frame written into the candidate slots."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import compiled as compiler
from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.ellipsoid_pair_witness_fields import ellipsoid_pair_witness_fields
from dataclasses import replace
from neuron_sim.types import Option
from tests.contact.narrowphase.test_ellipsoid_ellipsoid_contacts import _model, _reference, _rotation
from tests.api.test_ellipsoid_ellipsoid_shallow_reference import _support_offset


SEGMENT = 'narrowphase_ellipsoid_ellipsoid'


def _sample(case, dtype):
    sizes = np.array([[.18, .09, .07], [.08, .14, .06]])
    rotations = np.stack((_rotation([1, 2, 3], .35, np.float64), _rotation([2, -1, 3], .58, np.float64)))
    direction = np.array([1., .2, -.1])
    direction /= np.linalg.norm(direction)
    first = _support_offset(sizes[0], rotations[0], direction)
    second = _support_offset(sizes[1], rotations[1], -direction)
    centers = np.stack((np.zeros(3), first - second - 1.5e-6 * direction))
    if case == 'translated':
        centers += [.125, -.0625, .03125]
    elif case == 'rotated':
        turn = _rotation([-1, 3, 2], .74, np.float64)
        centers, rotations = centers @ turn.T, turn @ rotations
    centers, rotations = centers.astype(dtype), rotations.astype(dtype)
    opt = replace(Option(), ccd_tolerance=float(dtype(Option().ccd_tolerance)))
    model = _model(sizes.astype(dtype), opt)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    data.geom_xpos[:] = centers
    data.geom_xmat[:] = rotations.reshape(2, 9)
    endpoints = np.empty(6)
    assert mujoco.mj_geomDistance(model, data, 0, 1, 0., endpoints) < 0
    x1, x2 = endpoints.reshape(2, 3)
    normal = x1 - x2
    normal /= np.linalg.norm(normal)
    record = _reference(model, centers, rotations, 1)
    return (x1.astype(dtype), x2.astype(dtype), normal.astype(dtype)), {
        field: record[field] for field in ('contact_dist', 'contact_pos')}


def _fields(x1, x2, normal):
    dist, pos = ellipsoid_pair_witness_fields(x1, x2, normal)
    return dict(contact_dist=dist, contact_pos=pos)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', ['original', 'translated', 'rotated'])
def test_contact_record(case, dtype):
    inputs, want = _sample(case, dtype)
    got = _fields(*inputs)
    assert got['contact_dist'] < 0
    assert_fields(got, want, SEGMENT, dtype=dtype)
    if case != 'original':
        (old_x1, _, _), _ = _sample('original', dtype)
        mixed = _fields(old_x1, *inputs[1:])
        with pytest.raises(AssertionError, match='contact_pos:'):
            assert_fields(mixed, {'contact_pos': want['contact_pos']}, SEGMENT, dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_project_on_supplied_normal(dtype):
    x1 = np.zeros((3, 3), dtype=dtype)
    x2 = np.broadcast_to(np.array([-.125, .25, .5], dtype=dtype), x1.shape)
    got = _fields(x1, x2, np.eye(3, dtype=dtype))
    np.testing.assert_array_equal(got['contact_dist'], [-.125, .25, .5])
    np.testing.assert_array_equal(got['contact_pos'], .5 * x2)

FIELDS = ('contact_dist', 'contact_pos')


def _batch(count, dtype):
    (first, second, direction), record = _sample('original', dtype)
    env = np.arange(count, dtype=dtype)[:, None]
    origin = env * np.array([1, -2, 3], dtype=dtype) / 4096
    shift = np.array([.125, -.0625, .03125], dtype=dtype)
    offset = (1 + env % 5) * direction / 16384
    base1, base2 = first + origin, second + origin
    x1 = np.stack((base1, base1 + shift, base1 + offset, base1 + offset), axis=1)
    x2 = np.stack((base2, base2 + shift, base2 - offset, base2 - offset), axis=1)
    normal = np.broadcast_to(direction, x1.shape).copy()
    normal[:, 3] = [0, 1, 0]
    dist, pos = np.empty(x1.shape[:-1]), np.empty(x1.shape)
    delta = np.empty(3)
    for index in np.ndindex(dist.shape):
        left, right, axis = (field[index].astype(np.float64) for field in (x1, x2, normal))
        mujoco.mju_sub3(delta, right, left)
        dist[index] = mujoco.mju_dot3(delta, axis)
        mujoco.mju_add3(pos[index], left, right)
        mujoco.mju_scl3(pos[index], pos[index], .5)
    return (x1, x2, normal), dict(contact_dist=dist, contact_pos=pos), record


def _probe(group, rows):
    from neuron_sim.contact.narrowphase import ellipsoid_witness_geometry as device
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    inputs = [cx.temp(rows, 3) for _ in range(3)]
    indices = tuple(tile.slot for tile in device.emit(cx, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(x1, x2, normal):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((x1, x2, normal)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        outputs = []
        for index in indices:
            field = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[index])
            outputs.append(field)
        return tuple(outputs)

    return kernel, cx.peak


def _check_witness(got, reference, original, inputs, dtype):
    assert_fields(got, reference, SEGMENT, dtype=dtype)
    assert_fields({key: got[key][0, 0] for key in FIELDS}, original, SEGMENT, dtype=dtype)
    dist, pos = (got[key] for key in FIELDS)
    assert np.all(dist[:, :3] < 0) and np.all(dist[:, 2] < dist[:, 0])
    assert_fields(dict(contact_dist=dist[:, 1], contact_pos=pos[:, 2]),
                  dict(contact_dist=dist[:, 0], contact_pos=pos[:, 0]), SEGMENT, dtype=dtype)
    np.testing.assert_array_equal(dist[:, 3], inputs[1][:, 3, 1] - inputs[0][:, 3, 1])
    left, right = inputs[0][:, 2, 0], inputs[1][:, 2, 0]
    assert np.all((np.minimum(left, right) < pos[:, 2, 0]) & (pos[:, 2, 0] < np.maximum(left, right)))


@pytest.mark.parametrize('count', [1, 7, 129])
def test_reference_witness_geometry(count):
    inputs, reference, original = _batch(count, np.float64)
    got = dict(zip(FIELDS, ellipsoid_pair_witness_fields(*inputs), strict=True))
    _check_witness(got, reference, original, inputs, np.float64)


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('bir', marks=pytest.mark.compiled)])
def test_witness_geometry(count, level, tmp_path):
    import nki
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    dtype = np.float32
    inputs, reference, original = _batch(count, dtype)
    numpy_ref = dict(zip(FIELDS, ellipsoid_pair_witness_fields(*inputs), strict=True))
    group = (count + 127) // 128
    rows = inputs[0].shape[1]
    kernel, peak = _probe(group, rows)
    assert peak <= _conv.CAPACITY
    lanes = np.arange(128 * group) % count
    args = [field[lanes].reshape(128, group, rows, 3) for field in inputs]
    if level == 'nki':
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    else:
        neff, outputs = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    dist, pos = outputs
    assert dist.shape == (128, group, rows, 1) and pos.shape == (128, group, rows, 3)
    got = dict(contact_dist=dist.reshape(-1, rows)[:count], contact_pos=pos.reshape(-1, rows, 3)[:count])
    _testing.assert_kernel_fields(SEGMENT, '*', got, numpy_ref)
    _check_witness(got, reference, original, inputs, dtype)
