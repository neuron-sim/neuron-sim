"""Exact moving-plane examples and an independent scalar impulse balance for the MPM grid boundary.

The kernel cases compare complete physical launches to the reference and closed-form contact cases.
The compiled cases compile each physical launch for trn2 and check the lowered program's outputs.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_grid_boundary.reference import mpm_grid_boundary


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def scalar_reference(position, mass, momentum, point, normal, wall_velocity, distance, friction, enabled):
    result = momentum.copy()
    velocity = np.zeros_like(momentum)
    impulse = np.zeros_like(momentum)
    reaction = np.zeros_like(wall_velocity)
    for env, node in np.ndindex(mass.shape):
        weight = float(mass[env, node])
        if not weight > np.finfo(mass.dtype).tiny:  # empty: no mass or subnormal (mpm_grid_update.static.held)
            continue
        current = momentum[env, node].tolist()
        for plane in range(enabled.shape[1]):
            index = env, plane
            if not enabled[index]:
                continue
            direction = normal[index].tolist()
            length = math.hypot(*direction)
            axis = [component / length for component in direction]
            gap = sum((float(position[env, node, dim]) - float(point[index][dim])) * axis[dim] for dim in range(3))
            if gap > distance[index]:
                continue
            relative = [current[dim] - weight * float(wall_velocity[index][dim]) for dim in range(3)]
            projection = sum(relative[dim] * axis[dim] for dim in range(3))
            if projection >= 0:
                continue
            shear = [relative[dim] - projection * axis[dim] for dim in range(3)]
            magnitude = math.hypot(*shear)
            limit = -float(friction[index]) * projection
            for dim in range(3):
                drag = shear[dim] if magnitude <= limit else limit * shear[dim] / magnitude
                change = -projection * axis[dim] - drag
                current[dim] += change
                impulse[env, node, dim] += change
                reaction[env, plane, dim] -= change
        result[env, node] = current
        velocity[env, node] = [component / weight for component in current]
    return result, velocity, impulse, reaction


def reference_check(*inputs):
    original = tuple(field.copy() for field in inputs)
    expected = scalar_reference(*inputs)
    with np.errstate(divide='raise', invalid='raise'):
        actual = mpm_grid_boundary(*inputs)
    for field, before in zip(inputs, original, strict=True):
        np.testing.assert_array_equal(field, before, strict=True)
    for field, target in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(field, target, strict=True)
    updated, velocity, impulse, reaction = actual
    np.testing.assert_array_equal(updated - inputs[2], impulse)
    np.testing.assert_array_equal(impulse.sum(axis=1), -reaction.sum(axis=1))
    return velocity, reaction


@pytest.mark.parametrize(
    'initial,wall,mu,height,expected',
    [
        ([3, 4, -2], [0, 0, 0], 0, 0, [3, 4, 0]),
        ([0, 0, 0], [0, 0, 2], 0, 0, [0, 0, 2]),
        ([2, 1, -1], [0, 0, -2], 1, 0, [2, 1, -1]),
        ([2, 1, 1], [0, 0, 1], 4, 0, [2, 1, 1]),
        ([1, 0, -3], [2, 0, 1], 1, 0, [2, 0, 1]),
        ([4, 2, -4], [1, -2, 1], 0.5, 0, [2.5, 0, 1]),
        ([3, 4, -5], [0, 0, 0], 1, 0, [0, 0, 0]),
        ([0, 0, -1], [0, 0, 0], 1, 0.5, [0, 0, 0]),
        ([0, 0, -1], [0, 0, 0], 1, 0.75, [0, 0, -1]),
        ([0, 0, -1], [0, 0, 0], 1, -2, [0, 0, 0]),
    ],
    ids=['free', 'pushing', 'receding', 'grazing', 'stick', 'slide', 'limit', 'edge', 'outside', 'behind'],
)
def test_reference_moving_wall(dtype, initial, wall, mu, height, expected):
    position = np.array([[[1, 0, 2 + height]]], dtype=dtype)
    mass = np.array([[2]], dtype=dtype)
    momentum = mass[..., None] * np.array(initial, dtype=dtype)
    point = np.array([[[0, 0, 2]]], dtype=dtype)
    normal = np.array([[[0, 0, 4]]], dtype=dtype)
    velocity, _ = reference_check(position, mass, momentum, point, normal, np.array([[wall]], dtype=dtype),
                                  np.array([[0.5]], dtype=dtype), np.array([[mu]], dtype=dtype), np.array([[True]]))
    np.testing.assert_array_equal(velocity[0, 0], expected)


@pytest.mark.parametrize('reverse', [False, True])
def test_corner_order(dtype, reverse):
    normal = np.array([[[1, 0, 0], [0, 1, 0]]], dtype=dtype)
    if reverse:
        normal = normal[:, ::-1]
    planes = np.zeros_like(normal)
    _, reaction = reference_check(np.zeros((1, 1, 3), dtype=dtype), np.array([[2]], dtype=dtype),
                                  np.array([[[-4, -6, 0]]], dtype=dtype), planes, normal, planes,
                                  np.zeros((1, 2), dtype=dtype), np.full((1, 2), 0.5, dtype=dtype),
                                  np.array([[True, True]]))
    expected = [[-3, -6, 0], [-1, 0, 0]] if reverse else [[-4, -2, 0], [0, -4, 0]]
    np.testing.assert_array_equal(reaction[0], expected)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batch_empty_disabled_and_accumulation(dtype, nenv):
    mass = np.tile(np.array([1, 2, 0, 0.5], dtype=dtype), (nenv, 1))
    position = np.zeros((*mass.shape, 3), dtype=dtype)
    position[:, 3, 0] = 1
    momentum = np.tile(np.array([[-1, 0, 0], [-6, 0, 0], [-7, 0, 0], [-1, 0, 0]], dtype=dtype), (nenv, 1, 1))
    normal = np.tile(np.array([[1, 0, 0], [0, 0, 0]], dtype=dtype), (nenv, 1, 1))
    wall = np.zeros_like(normal)
    wall[:, 0, 0] = np.arange(nenv)
    enabled = np.zeros((nenv, 2), dtype=bool)
    enabled[::2, 0] = True
    distance = np.zeros((nenv, 2), dtype=dtype)
    distance[-1, 0] = 1
    reference_check(position, mass, momentum, np.zeros_like(normal), normal, wall, distance,
                    np.zeros_like(distance), enabled)


def test_shared_oblique_plane(dtype):
    momentum = np.array([[[-3, -4, 2]], [[3, 4, 2]]], dtype=dtype)
    point = np.zeros((1, 3), dtype=dtype)
    zero = np.zeros(1, dtype=dtype)
    updated, _, _, reaction = mpm_grid_boundary(
        np.zeros_like(momentum), np.ones((2, 1), dtype=dtype), momentum, point,
        np.array([[3, 4, 0]], dtype=dtype), point, zero, zero, np.array([True]),
    )
    np.testing.assert_array_equal(updated, [[[0, 0, 2]], [[3, 4, 2]]])
    np.testing.assert_array_equal(reaction, [[[-3, -4, 0]], [[0, 0, 0]]])


CASES = [
    ('free', (3, 4, -2), (0, 0, 0), 0, 0, (3, 4, 0)),
    ('push', (0, 0, 0), (0, 0, 2), 0, 0, (0, 0, 2)),
    ('recede', (2, 1, -1), (0, 0, -2), 1, 0, (2, 1, -1)),
    ('graze', (2, 1, 1), (0, 0, 1), 4, 0, (2, 1, 1)),
    ('stick', (1, 0, -3), (2, 0, 1), 1, 0, (2, 0, 1)),
    ('slide', (4, 2, -4), (1, -2, 1), .5, 0, (2.5, 0, 1)),
    ('limit', (3, 4, -5), (0, 0, 0), 1, 0, (0, 0, 0)),
    ('edge', (0, 0, -1), (0, 0, 0), 1, .5, (0, 0, 0)),
    ('outside', (0, 0, -1), (0, 0, 0), 1, .75, (0, 0, -1)),
    ('behind', (0, 0, -1), (0, 0, 0), 1, -2, (0, 0, 0)),
]


def grid(nenv, nodes, planes):
    def zeros(*tail):
        return np.zeros((nenv, *tail), np.float32)

    return SimpleNamespace(nenv=nenv, position=zeros(nodes, 3), mass=zeros(nodes), momentum=zeros(nodes, 3),
                           point=zeros(planes, 3), normal=zeros(planes, 3), wall_velocity=zeros(planes, 3),
                           distance=zeros(planes), friction=zeros(planes), enabled=np.ones((nenv, planes), bool))


def compare(name, actual, target, exact):
    assert actual.shape == target.shape and actual.dtype == target.dtype == np.float32
    finite = np.isfinite(target)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    np.testing.assert_array_equal(actual[~finite], target[~finite], strict=True)
    np.testing.assert_array_equal(actual[exact], target[exact], strict=True)
    difference = np.zeros_like(target, dtype=np.float64)
    difference[finite] = np.abs(actual[finite].astype(np.float64) - target[finite])
    ratio = difference / (1 + np.abs(np.where(finite, target, 0).astype(np.float64)))
    env, row, axis = np.unravel_index(ratio.argmax(), ratio.shape)
    summary = f'{name} ratio={ratio.max():.10g} env={env} row={row} axis={axis} max_abs={difference.max():.10g}'
    assert ratio.max() <= 16 * np.finfo(np.float32).eps, summary


def bad_environments(outputs):
    return np.logical_or.reduce([~np.isfinite(field).all(axis=(1, 2)) for field in outputs])


def kernel_check(kernel, data, launch, *, exact=True):
    from neuron_sim.runtime.conv import CAPACITY

    assert 0 < kernel.sbuf_peak <= CAPACITY and kernel.instructions['DMA'] == 13
    with np.errstate(invalid='ignore'):
        expected = mpm_grid_boundary(*(getattr(data, name) for name in kernel.reads))
    batches = []
    width = 128 * kernel.G
    for batch, args in enumerate(kernel.batches(data)):
        assert args[-1].dtype == np.int32
        start = batch * width
        flags = data.enabled[start:start + width]
        np.testing.assert_array_equal(args[-1].reshape(width, -1)[:len(flags)], flags.astype(np.int32), strict=True)
        batches.append(launch(kernel, args))
    assert len(batches) == (data.nenv + width - 1) // width
    actual = []
    for name, parts, target in zip(kernel.writes, zip(*batches, strict=True), expected, strict=True):
        assert all(part.shape == (128, kernel.G, *target.shape[1:]) for part in parts)
        packed = np.concatenate(parts).reshape(-1, *target.shape[1:])
        field = packed[:data.nenv]
        padding = packed[data.nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(field[0], padding.shape), strict=True)
        if name == 'reaction':
            inactive = ~data.enabled | np.all(target == 0, axis=-1)
        else:
            inactive = np.all(expected[2] == 0, axis=-1) | (data.mass == 0)
        compare(name, field, target, np.ones_like(inactive) if exact else inactive)
        actual.append(field)
    bad = bad_environments(expected)
    np.testing.assert_array_equal(bad_environments(actual), bad, strict=True)
    if exact and not bad.any():
        np.testing.assert_array_equal(actual[2].sum(axis=1), -actual[3].sum(axis=1), strict=True)
    return actual


def moving_wall(launch, case):
    from neuron_sim.mpm.domain.mpm_grid_boundary.kernel import build

    _, initial, wall, friction, height, expected = case
    data = grid(1, 1, 1)
    data.mass[:] = 2
    data.momentum[:] = 2 * np.array(initial)
    data.point[:] = [1, 0, 2]
    data.position[:] = [1, 0, 2 + height]
    data.normal[:] = [0, 0, 4]
    data.wall_velocity[:] = wall
    data.distance[:] = .5
    data.friction[:] = friction
    _, velocity, _, reaction = kernel_check(build(nnode=1, nplane=1), data, launch)
    np.testing.assert_array_equal(velocity[0, 0], expected)
    np.testing.assert_array_equal(reaction[0, 0], 2 * (np.array(initial) - expected))


def corner(launch, reverse):
    from neuron_sim.mpm.domain.mpm_grid_boundary.kernel import build

    data = grid(1, 1, 2)
    data.mass[:] = 2
    data.momentum[:] = [-4, -6, 0]
    normals = np.eye(3)[:2]
    data.normal[:] = normals[::-1] if reverse else normals
    data.friction[:] = .5
    reaction = kernel_check(build(nnode=1, nplane=2), data, launch)[3]
    expected = [[-3, -6, 0], [-1, 0, 0]] if reverse else [[-4, -2, 0], [0, -4, 0]]
    np.testing.assert_array_equal(reaction[0], expected)


def frames(launch, nenv, group=1):
    from neuron_sim.mpm.domain.mpm_grid_boundary.kernel import build

    kernel = build(nnode=8, nplane=2, G=group)
    data = grid(nenv, 8, 2)
    data.mass[:] = [1, 2, 0, .5, 1, 2, 4, 0]
    data.momentum[..., 0] = [-1, -6, -7, -1, 2, -2, -4, 5]
    data.momentum[:, 5, 1] = 2
    data.normal[:, 0, 0] = 2
    data.enabled[:, 1] = False
    data.enabled[1::2, 0] = False
    data.position[:, 3, 0] = 1
    data.wall_velocity[:, 0, 0] = np.arange(nenv) % 7
    data.distance[-1, 0] = 1
    before = kernel_check(kernel, data, launch)
    data.wall_velocity[-1, 0, 0] = 8
    data.friction[-1, 0] = 1
    after = kernel_check(kernel, data, launch)
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old[:-1], new[:-1], strict=True)
        assert np.any(old[-1] != new[-1])
    assert before[1][-1, 5, 1] == 1 and after[1][-1, 5, 1] == 0


def oblique(launch, nenv=129):
    from neuron_sim.mpm.domain.mpm_grid_boundary.kernel import build

    rng = np.random.default_rng(109)
    data = grid(nenv, 8, 2)
    data.mass[:] = rng.choice([0, .5, 1, 2], data.mass.shape)
    data.momentum[:] = rng.uniform(-1, 1, data.momentum.shape)
    data.position[:] = rng.uniform(-1, 1, data.position.shape)
    data.normal[:] = [[3, 4, 0], [-1, 2, 3]]
    data.wall_velocity[:] = rng.uniform(-.25, .25, data.normal.shape)
    data.friction[:] = rng.uniform(0, 1, data.friction.shape)
    data.enabled[::3, 1] = False
    kernel_check(build(nnode=8, nplane=2), data, launch, exact=False)


def nonfinite(launch):
    from neuron_sim.mpm.domain.mpm_grid_boundary.kernel import build

    data = grid(7, 2, 1)
    data.normal[:] = [1, 0, 0]
    data.mass[:, 0] = 1
    data.momentum[:, 0, 0] = -2
    data.momentum[2, 0, 0] = np.nan
    data.momentum[3, 0, 1] = 1
    data.friction[3] = np.nan
    data.momentum[4, 1, 1] = np.inf
    data.momentum[5, 1, 2] = -np.inf
    kernel_check(build(nnode=2, nplane=1), data, launch)


def subnormal(launch):
    """Subnormal node masses behind the plane (moving into it, at rest, the smallest subnormal) and one of exactly
    the smallest normal mass: empty (``mpm_grid_update.static.held``), velocity 0, no contact. Before the rule the
    kernel multiplied their momenta by a reciprocal that overflows: inf velocities, NaN (0 * inf) at rest, and NaN
    impulses and reactions in every such environment (2026-12-28)."""
    from neuron_sim.mpm.domain.mpm_grid_boundary.kernel import build

    data = grid(4, 3, 1)
    data.normal[:] = [0, 0, 1]
    data.mass[:] = [[1e-40, 1, 2], [3e-39, 1, 2], [2.**-149, 1, 2], [np.finfo(np.float32).tiny, 1, 2]]
    data.momentum[:, 0] = [[0, 2e-41, -1e-40], [0, 0, 0], [0, 0, -2.**-149], [0, 0, -np.finfo(np.float32).tiny]]
    data.momentum[:, 1:, 2] = [-1, 3]
    data.friction[:] = .5
    _, velocity, impulse, reaction = kernel_check(build(nnode=3, nplane=1), data, launch)
    for field in (velocity, impulse, reaction):
        assert np.isfinite(field).all()
    np.testing.assert_array_equal(velocity[:, 0], 0)
    np.testing.assert_array_equal(impulse[:, 0], 0)
    np.testing.assert_array_equal(reaction[:, 0], np.broadcast_to([0, 0, -1], (4, 3)))


def test_reference_subnormal_mass(dtype):
    """A node of mass at or below the smallest normal number of the dtype is empty: velocity 0, no contact."""
    tiny = np.finfo(dtype).tiny
    mass = np.array([[tiny / 2, tiny, 2 * tiny, 1]], dtype)
    momentum = np.zeros((1, 4, 3), dtype)
    momentum[0, :, 2] = -mass[0]
    zeros = np.zeros((1, 1, 3), dtype)
    inputs = (np.zeros((1, 4, 3), dtype), mass, momentum, zeros, np.array([[[0, 0, 1]]], dtype), zeros,
              np.zeros((1, 1), dtype), np.zeros((1, 1), dtype), np.ones((1, 1), bool))
    velocity, reaction = reference_check(*inputs)
    np.testing.assert_array_equal(velocity, 0)  # the first two empty, the others stopped by the plane
    np.testing.assert_array_equal(reaction[0, 0], [0, 0, -(dtype(2 * tiny) + dtype(1))])


def simulate(kernel, args):
    return kernel.simulate_batch(*args)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES, ids=[case[0] for case in CASES])
def test_kernel_moving_wall(case):
    moving_wall(simulate, case)


@pytest.mark.simulator
@pytest.mark.parametrize('reverse', [False, True])
def test_kernel_corner(reverse):
    corner(simulate, reverse)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 1), (129, 1), (257, 2)])
def test_kernel_frames(nenv, group):
    frames(simulate, nenv, group)


@pytest.mark.simulator
def test_kernel_oblique():
    oblique(simulate)


@pytest.mark.simulator
def test_kernel_nonfinite():
    nonfinite(simulate)


@pytest.mark.simulator
def test_static_capacity():
    from neuron_sim.mpm.domain.mpm_grid_boundary.kernel import build
    from neuron_sim.runtime.conv import CapacityError

    with pytest.raises(CapacityError):
        build(nnode=8, nplane=2, G=160)


@pytest.fixture
def compiled(tmp_path_factory, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2

    def launch(kernel, args):
        folder = tmp_path_factory.mktemp('boundary')
        path, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        size = Path(path).stat().st_size
        assert size > 0
        return outputs

    return launch


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES, ids=[case[0] for case in CASES])
def test_compiled_moving_wall(compiled, case):
    moving_wall(compiled, case)


@pytest.mark.compiled
@pytest.mark.parametrize('reverse', [False, True])
def test_compiled_corner(compiled, reverse):
    corner(compiled, reverse)


@pytest.mark.compiled
@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 1), (129, 1), (257, 2)])
def test_compiled_frames(compiled, nenv, group):
    frames(compiled, nenv, group)


@pytest.mark.compiled
def test_compiled_oblique(compiled):
    oblique(compiled)


@pytest.mark.compiled
def test_compiled_nonfinite(compiled):
    nonfinite(compiled)


@pytest.mark.simulator
def test_kernel_subnormal():
    subnormal(simulate)
