"""Independent corner and physical-distance grid enumeration for the convected domain.

The kernel cases compare every physical output of convected-domain PIC at both NKI levels.
"""

from itertools import count, product
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.mpm.domain.mpm_convected_domain import reference as domain
from neuron_sim.mpm.core.mpm_deformation_update.reference import mpm_deformation_update
from neuron_sim.mpm.domain.mpm_convected_domain import reference as numpy_ref

REFERENCE_ORIGIN = (-1, 0.5, -2)
REFERENCE_SPACING = (0.5, 1, 2)
REFERENCE_SHAPE = (7, 6, 5)


def _particles(dtype, environments=1, particles=1):
    mass = np.ones((environments, particles), dtype)
    position = np.full((*mass.shape, 3), [0.5, 3, 2], dtype)
    velocity = np.full_like(position, [1.25, -0.5, 2])
    lengths = np.full_like(position, [0.375, 0.25, 0.75])
    deformation = np.broadcast_to(np.eye(3, dtype=dtype), (*mass.shape, 3, 3)).copy()
    return position, mass, velocity, mass > 0, lengths, deformation


def _enumerate(center, half_axes, deformation, locations, spacing):
    axes = half_axes if half_axes.ndim == 2 else np.diag(half_axes)
    corners = []
    present = np.zeros(len(locations), bool)
    raw = np.zeros(len(locations))
    derivative = np.zeros_like(locations)
    for signs in product((-1, 1), repeat=3):
        offset = sum(sign * column for sign, column in zip(signs, axes.T, strict=True))
        point = center + deformation @ offset
        corners.append(point)
        distance = (point - locations) / spacing
        present |= ((distance >= -1.5) & (distance < 1.5)).all(axis=1)
        radius = abs(distance)
        tail = np.maximum(1.5 - radius, 0)
        value = np.where(radius < 0.5, 0.75 - radius**2, tail**2 / 2)
        slope = np.where(radius < 0.5, -2 * distance, -np.sign(distance) * tail) / spacing
        raw += value.prod(axis=1) / 8
        for axis in range(3):
            derivative[:, axis] += slope[:, axis] * np.delete(value, axis, axis=1).prod(axis=1) / 8
    total = raw.sum()
    if total:
        derivative = (total * derivative - np.outer(raw, derivative.sum(axis=0))) / total**2
        raw /= total
    return corners, np.flatnonzero(present), total, raw, derivative


def _reference(position, mass, velocity, valid, half_axes, deformation, origin, spacing, shape, dt):
    locations = np.array(list(np.ndindex(shape)), float).reshape(-1, 3) * spacing + origin
    corners = np.zeros((*mass.shape, 8, 3))
    active = np.zeros_like(valid)
    index = np.full((*mass.shape, 216), -1, np.int32)
    total = np.zeros_like(mass, dtype=float)
    weight = np.zeros(index.shape)
    gradient = np.zeros((*index.shape, 3))
    dense = np.zeros((*mass.shape, len(locations)))
    for key in np.ndindex(mass.shape):
        fields = (position, mass, velocity, half_axes, deformation)
        if not valid[key] or not all(np.isfinite(field[key]).all() for field in fields):
            continue
        center, amount, _, reference, matrix = (field[key].astype(float) for field in fields)
        good = np.all(reference > 0) if reference.ndim == 1 else np.linalg.det(reference) > 0
        if not good or amount <= 0 or np.linalg.det(matrix) <= 0:
            continue
        active[key] = True
        corners[key], nodes, total[key], dense[key], slopes = _enumerate(center, reference, matrix, locations, spacing)
        index[key][:len(nodes)] = nodes
        weight[key][:len(nodes)] = dense[key][nodes]
        gradient[key][:len(nodes)] = slopes[nodes]
    updated = total > 0
    deposits = dense * np.where(updated, mass, 0)[..., None]
    grid = deposits.sum(axis=1)
    momentum = deposits.swapaxes(1, 2) @ np.where(updated[..., None], velocity, 0)
    speed = np.zeros_like(momentum)
    speed[grid > 0] = momentum[grid > 0] / grid[grid > 0, None]
    sampled = np.where(updated[..., None], dense @ speed, velocity)
    advanced = position.astype(float)
    advanced[updated] += (np.broadcast_to(dt, (len(mass),))[:, None, None] * sampled)[updated]
    return (corners, active, index, index >= 0, total, weight, gradient, updated,
            grid, momentum, speed, sampled, advanced)


def _check(*fields, origin=REFERENCE_ORIGIN, spacing=REFERENCE_SPACING, shape=REFERENCE_SHAPE, dt=0.125):
    args = (*fields, origin, spacing, shape, dt)
    expected = _reference(*args)
    dtype = fields[0].dtype
    with np.errstate(invalid='raise', divide='raise', over='raise'):
        result = domain.run(*args)
    peak = 0.0

    def compare(actual, reference, name):
        nonlocal peak
        assert actual.shape == reference.shape and actual.dtype == dtype, name
        assert_array_equal(np.isnan(actual), np.isnan(reference))
        finite = np.isfinite(reference)
        assert_array_equal(actual[~finite], reference[~finite])
        error = abs(actual[finite].astype(float) - reference[finite])
        ratio = error / ((abs(reference[finite]) + 1) * 16 * np.finfo(dtype).eps)
        peak = max(peak, ratio.max(initial=0))
        assert np.all(ratio <= 1), (name, peak)

    for name, actual, reference in zip(result._fields, result, expected, strict=True):
        if reference.dtype.kind == 'f':
            compare(actual, reference, name)
        else:
            assert_array_equal(actual, reference, strict=True, err_msg=name)
    position, mass, velocity = fields[:3]
    committed = result.updated
    for old, new in ((position, result.particle_position), (velocity, result.particle_velocity_new)):
        assert old[~committed].tobytes() == new[~committed].tobytes()
    effective = np.where(committed, mass, 0).astype(float)
    compare(result.grid_mass.sum(axis=1), effective.sum(axis=1), 'mass')
    initial = (effective[..., None] * np.where(committed[..., None], velocity, 0)).sum(axis=1)
    compare(result.grid_momentum.sum(axis=1), initial, 'grid momentum')
    final = np.where(committed[..., None], result.particle_velocity_new, 0)
    compare((effective.astype(dtype)[..., None] * final).sum(axis=1), initial, 'particle momentum')
    compare(result.weight_gradient.sum(axis=2), np.zeros(position.shape), 'partition derivative')
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('matrix', [
    np.eye(3), [[0, -1, 0], [1, 0, 0], [0, 0, 1]], [[1, 0.5, -0.25], [0, 1, 0.5], [0, 0, 1]],
    np.diag([0.25, 0.5, 0.125]), np.diag([3, 6, 2]),
], ids=['identity', 'rotation', 'shear', 'compression', 'cross_cell'])
def test_reference_geometry(dtype, matrix):
    fields = _particles(dtype)
    fields[-1][:] = matrix
    result = _check(*fields)
    assert result.updated.all()
    assert len(np.unique(result.corners[0, 0], axis=0)) == 8
    assert_array_equal(result.weight_sum, [[1]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('center', [(-1, 3, 2), (2.25, 5.5, 2), (-1.5, 0, -2), (3.125, 2, 1), (6, 6, 6)])
def test_truncation(dtype, center):
    fields = _particles(dtype)
    fields[0][:] = center
    result = _check(*fields)
    assert result.weight_sum.item() < 1
    assert result.updated.item() == (center[0] < 3)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reference_shared_nodes(dtype):
    position, mass, velocity, valid, lengths, matrix = _particles(dtype, 7, 3)
    position[:, 1, :] += [0.25, -0.5, 1]
    position[:, 2, :] -= [1.25, 0, 0.5]
    velocity[:, 1:] = [[-0.25, 0.5, 0], [0.5, 1, -1]]
    mass[:] = [1, 2, 0.5]
    matrix[:, 1, 0, 1] = 0.5
    valid[::2, 2] = False
    result = _check(position, mass, velocity, valid, lengths, matrix, dt=np.arange(7, dtype=dtype) / 32)
    assert np.all(result.particle_velocity_new[:, 0, 0] < velocity[:, 0, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_constant_velocity_across_boundary(dtype):
    fields = _particles(dtype, 1, 3)
    fields[0][0, :, 0] = [-1.25, -0.5, 0.25]
    fields[1][:] = [2, 1, 4]
    fields[2][:] = [1, -2, 0.5]
    fields[4][:] = [0.25, 0.5, 1]
    result = _check(*fields)
    assert_array_equal(result.weight_sum, [[0.5, 1, 1]])
    assert_array_equal(result.particle_velocity_new, fields[2], strict=True)
    occupied = result.grid_velocity[result.grid_mass > 0]
    assert_array_equal(occupied, np.broadcast_to(fields[2][0, 0], occupied.shape), strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_uniform_quaternions(dtype):
    rng = np.random.default_rng(6801)
    fields = _particles(dtype, 129)
    quaternion = rng.normal(size=(129, 4))
    quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
    for env, (scalar, first, second, third) in enumerate(quaternion):
        skew = np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])
        fields[-1][env, 0] = np.eye(3) + 2 * (scalar * skew + skew @ skew)
    fields[0][:, 0, 0] = np.linspace(-1, 2, 129)
    fields[2][:, 0, 1] = np.arange(129) / 128
    fields[1][-1] = 2
    result = _check(*fields)
    assert result.updated.all()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_matrix_axes_and_translation(dtype):
    position, mass, velocity, valid, _, deformation = _particles(dtype)
    axes = np.array([[[[0.5, 0.125, 0], [0, 0.25, -0.125], [0, 0, 0.375]]]], dtype)
    deformation[..., 2, 0] = 0.5
    first = _check(position, mass, velocity, valid, axes, deformation, spacing=1)
    second = _check(first.particle_position, mass, velocity, valid, axes, deformation, spacing=1, dt=0)
    assert_array_equal(second.corners, first.corners + velocity[..., None, :] / 8)
    assert_array_equal(second.particle_position, first.particle_position)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_inactive_and_degenerate(dtype):
    fields = _particles(dtype, 1, 10)
    position, mass, velocity, valid, lengths, matrix = fields
    valid[0, 0] = False
    position[0, 0] = np.nan
    mass[0, 1:3] = [0, -1]
    velocity[0, 3] = np.nan
    lengths[0, 4:6, 2] = [0, -1]
    matrix[0, 6, 1] = matrix[0, 6, 0]
    matrix[0, 7, 1, 1] = -1
    matrix[0, 8] = np.inf
    velocity[0, 9] = 0
    result = _check(*fields)
    assert_array_equal(result.updated, [[False] * 9 + [True]])
    assert not result.grid_velocity.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('particles,shape', [(0, REFERENCE_SHAPE), (2, (1, 0, 2)), (1, (1, 1, 1))])
def test_empty_and_single_node(dtype, particles, shape):
    fields = _particles(dtype, 1, particles)
    fields[0][:] = REFERENCE_ORIGIN
    result = _check(*fields, shape=shape)
    assert result.updated.sum() == int(shape == (1, 1, 1))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_affine_gradient(dtype):
    fields = _particles(dtype)
    fields[-1][..., 1, 0] = 0.5
    result = _check(*fields)
    slope = np.array([[1, 2, 0], [0, -1, 0.5], [-0.25, 0, 0]], dtype)
    points = np.array(list(np.ndindex(REFERENCE_SHAPE))) * REFERENCE_SPACING + REFERENCE_ORIGIN
    grid = (points @ slope.T + 1).astype(dtype)[None]
    gradient, updated, *_ = mpm_deformation_update(
        grid, result.node_index, result.weight_gradient, fields[-1], 0.25, result.updated, result.neighbor_valid
    )
    assert_array_equal(gradient[0, 0], slope)
    assert_array_equal(updated, (np.eye(3) + slope / 4) @ fields[-1])


KERNEL_ORIGIN = np.array([-.5, 1., -2.], np.float32)
KERNEL_SPACING = np.array([.5, 1., 2.], np.float32)
KERNEL_SHAPE = (6, 5, 4)


def _scene(environments=1, particles=1, matrix=False, shape=KERNEL_SHAPE):
    from neuron_sim.mpm.domain.mpm_convected_domain import kernel as domain

    model = domain.Grid(particles, KERNEL_ORIGIN, KERNEL_SPACING, shape, matrix)
    mass = np.broadcast_to(np.linspace(.75, 2., particles, dtype=np.float32), (environments, particles)).copy()
    position = np.full((*mass.shape, 3), KERNEL_ORIGIN + [1.125, 2.125, 3.], np.float32)
    velocity = np.full_like(position, [1.25, -.5, 2.])
    velocity[:, 1::2] = [-.75, 1.5, -.25]
    reference = np.full_like(position, [.25, .375, .5])
    if matrix:
        reference = reference[..., None] * np.eye(3, dtype=np.float32)
        reference[..., 0, 1] = .125
    deformation = np.broadcast_to(np.eye(3, dtype=np.float32), (*position.shape, 3)).copy()
    step = np.linspace(.01, .2, environments, dtype=np.float32)
    return model, domain.pack(model, position, mass, velocity, mass > 0, reference, deformation, step)


def _compare(actual, expected):
    peak = 0.
    for name, value, ref in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == ref.shape, name
        if ref.dtype.kind != 'f':
            np.testing.assert_array_equal(value, ref, err_msg=name)
            continue
        assert value.dtype == ref.dtype == np.float32
        if name in ('particle_velocity_new', 'particle_position'):
            np.testing.assert_array_equal(value[~expected.updated].view(np.uint32),
                                          ref[~expected.updated].view(np.uint32), err_msg=name)
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(value[~finite], ref[~finite], err_msg=name)
        baseline = ref[finite].astype(np.float64)
        ratio = np.abs(value[finite] - baseline) / ((np.abs(baseline) + 1) * 16 * np.finfo(np.float32).eps)
        assert np.all(ratio <= 1), (name, ratio.max())
        peak = max(peak, ratio.max(initial=0.))


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, monkeypatch, tmp_path):
    from neuron_sim.mpm.domain.mpm_convected_domain import kernel as domain
    from neuron_sim.runtime.conv import CAPACITY

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2

    launches = count()

    def prepare(model, data):
        kernel = domain.build(model)
        assert 0 < kernel.sbuf_peak <= CAPACITY

        def frame():
            expected = numpy_ref.run(data.position, data.mass, data.velocity, data.valid, data.reference_half_axes,
                                     data.deformation_gradient, model.origin, model.spacing, model.grid_shape, data.dt)
            assert kernel.writes == expected._fields
            assert kernel.output_names == tuple(name for name in expected._fields if getattr(expected, name).size)
            chunks = {name: [] for name in kernel.output_names}
            for args in kernel.batches(data):
                if request.param == 'nki':
                    outputs = kernel.simulate_batch(*args)
                else:
                    folder = tmp_path / str(next(launches))
                    folder.mkdir()
                    neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
                    assert Path(neff).stat().st_size > 0
                for name, out in zip(kernel.output_names, outputs, strict=True):
                    ref = getattr(expected, name)
                    assert out.dtype == (np.float32 if ref.dtype.kind == 'f' else np.int32)
                    chunks[name].append(out.reshape(128, *ref.shape[1:]))
            actual = domain.Transfer(*(np.concatenate(chunks[name])[:data.nenv] if name in chunks
                                       else np.empty_like(getattr(expected, name)) for name in kernel.writes))
            _compare(actual, expected)
            return actual

        return frame

    return prepare


@pytest.mark.parametrize('matrix, transform', [
    (False, [[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
    (True, [[1, .5, -.25], [0, 1, .25], [0, 0, 1]]),
    (False, [[3, 0, 0], [0, 4, 0], [0, 0, 4]]),
], ids=['rotation', 'shear', 'cross-cell'])
def test_kernel_geometry(check, matrix, transform):
    model, data = _scene(7, matrix=matrix)
    data.deformation_gradient[:] = transform
    data.position[:, 0, 0] += np.linspace(-.25, .25, 7, dtype=np.float32)
    out = check(model, data)()
    assert out.updated.all()
    assert (out.neighbor_valid.sum(axis=-1) > 27).any()


def test_clipped(check):
    model, data = _scene(5)
    data.position[:, 0] = KERNEL_ORIGIN + KERNEL_SPACING * np.array([[0, 0, 0], [5, 4, 3], [-2, 1, 1], [7, 1, 1],
                                                                       [1, .5, 1]])
    out = check(model, data)()
    assert 0 < out.weight_sum[0, 0] < 1
    assert out.neighbor_valid[2].any() and not out.updated[2].any()
    assert not out.neighbor_valid[3].any()


def test_full_stencil(check):
    model, data = _scene(shape=(7, 7, 7))
    data.position[:] = KERNEL_ORIGIN + 3 * KERNEL_SPACING
    data.reference_half_axes[:] = 2 * KERNEL_SPACING
    out = check(model, data)()
    assert out.neighbor_valid.sum() == 216
    assert out.node_index.max() == 342
    assert (np.diff(out.node_index, axis=-1) > 0).all()


def test_degenerate(check):
    model, data = _scene(9, matrix=True)
    data.deformation_gradient[0, 0, 0, 0] = 0
    data.deformation_gradient[1, 0, 1, 1] = -1
    data.reference_half_axes[2, 0, 2, 2] = 0
    data.valid[3] = False
    data.mass[4] = -1
    data.deformation_gradient[5, 0, 0, 1] = np.nan
    data.reference_half_axes[6, 0, 0, 1] = np.inf
    data.velocity[7, 0, 2] = np.nan
    out = check(model, data)()
    assert out.domain_valid.sum() == 1
    assert not out.grid_mass[:-1].any()


def test_kernel_shared_nodes(check):
    model, data = _scene(129, 3)
    data.position[:, 1, 0] += np.linspace(-.5, .75, 129, dtype=np.float32)
    data.deformation_gradient[:, 2, 0, 1] = np.linspace(-1., 1., 129, dtype=np.float32)
    data.reference_half_axes[1::2, 0, 1] = -1
    data.valid[-1, 1] = False
    out = check(model, data)()
    assert not out.updated[-1, 1] and out.updated[0, 1]
    assert not np.array_equal(out.grid_mass[0], out.grid_mass[-1])


def test_new_frame(check):
    model, data = _scene(3, 2)
    data.valid[1, 1] = False
    frame = check(model, data)
    before = frame()
    data.deformation_gradient[:, 0, 0, 0] = 4
    data.position[:, 1, 1] += 1.5
    data.valid[:, 1] = [False, True, True]
    after = frame()
    assert set(before.node_index[0, 0]) - set(after.node_index[0, 0])
    assert not after.updated[0, 1] and after.updated[1, 1]
    assert (after.grid_mass[0][before.grid_mass[0] > 0] == 0).any()


@pytest.mark.parametrize('shape', [(0, 3, 2), (1, 1, 1)])
def test_small_grid(check, shape):
    model, data = _scene(shape=shape)
    data.position[:] = KERNEL_ORIGIN
    out = check(model, data)()
    assert out.neighbor_valid.sum() == shape[0]


def _light_scene():
    """Environment 0 holds a particle of 2**-118 kg: 26 of its 48 nodes get subnormal masses, 22 normal ones;
    environment 1 a particle of 0.75 kg."""
    model, data = _scene(2)
    data.mass[0] = 2.**-118
    return model, data


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``); the
    particle samples the held nodes alone. The inputs of :func:`_light_scene`, without the kernel's packing."""
    mass = np.float32([[2.**-118], [.75]])
    position = np.full((2, 1, 3), KERNEL_ORIGIN + [1.125, 2.125, 3.], np.float32)
    velocity = np.full_like(position, [1.25, -.5, 2.])
    half_axes = np.full_like(position, [.25, .375, .5])
    deformation = np.broadcast_to(np.eye(3, dtype=np.float32), (2, 1, 3, 3)).copy()
    out = numpy_ref.run(position, mass, velocity, mass > 0, half_axes, deformation, KERNEL_ORIGIN, KERNEL_SPACING,
                        KERNEL_SHAPE, np.float32([.01, .2]))
    subnormal = (out.grid_mass > 0) & (out.grid_mass <= np.finfo(np.float32).tiny)
    assert subnormal.sum() == 26 and not subnormal[1].any()
    assert_array_equal(out.grid_velocity[subnormal], 0)
    assert np.isfinite(out.particle_velocity_new).all()


def test_kernel_subnormal_node_mass(check):
    """The kernel empties the same nodes. Before the rule it multiplied their momenta by a reciprocal that
    overflows: infinite grid velocities sampled into the particle (2026-12-28)."""
    model, data = _light_scene()
    out = check(model, data)()
    subnormal = (out.grid_mass > 0) & (out.grid_mass <= np.finfo(np.float32).tiny)
    assert subnormal.sum() == 26
    assert_array_equal(out.grid_velocity[subnormal], 0)
    for field in (out.grid_velocity, out.particle_velocity_new, out.particle_position):
        assert np.isfinite(field).all()
