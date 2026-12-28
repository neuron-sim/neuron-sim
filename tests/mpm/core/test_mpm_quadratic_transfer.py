"""Exact dyadic fixtures and a full-grid, distance-based enumeration of the quadratic PIC transfer.

The kernel cases compare every stage of a moving quadratic stencil on both CPU verification levels.
"""

from math import copysign, prod
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.mpm.core.mpm_layout import Layout
from neuron_sim.mpm.core.mpm_quadratic_transfer.reference import Transfer, run

REFERENCE_ORIGIN = (-3, 2, -5)
REFERENCE_SHAPE = (7, 5, 6)


def _basis(distance):
    radius = abs(distance)
    if radius < 0.5:
        return 0.75 - radius**2, -2 * distance
    tail = 1.5 - radius
    return tail**2 / 2, -copysign(tail, distance)


def _enumerate(position, mass, velocity, valid, origin, spacing, shape, dt):
    scale = np.broadcast_to(np.asarray(spacing, dtype=float), (3,))
    index = np.full((*mass.shape, 27), -1, dtype=np.int32)
    weight = np.zeros(index.shape)
    gradient = np.zeros((*index.shape, 3))
    grid_mass = np.zeros((len(position), prod(shape)))
    momentum = np.zeros((*grid_mass.shape, 3))
    recovered = np.zeros(position.shape)
    for node, xyz in enumerate(np.ndindex(shape)):
        location = origin + scale * xyz
        for env, particle in np.ndindex(mass.shape):
            if not valid[env, particle] or mass[env, particle] <= 0:
                continue
            distance = (position[env, particle].astype(float) - location) / scale
            if not all(-1.5 <= value < 1.5 for value in distance):
                continue
            slot = 0
            for value in distance:
                slot = 3 * slot + (0 if value >= 0.5 else 1 if value >= -0.5 else 2)
            key = env, particle, slot
            index[key] = node
            factors, slopes = zip(*map(_basis, distance), strict=True)
            weight[key] = prod(factors)
            for axis in range(3):
                other = prod(factors[dim] for dim in range(3) if dim != axis)
                gradient[*key, axis] = slopes[axis] * other / scale[axis]
            amount = weight[key] * float(mass[env, particle])
            grid_mass[env, node] += amount
            momentum[env, node] += amount * velocity[env, particle].astype(float)
    speed = np.zeros_like(momentum)
    for env, node in np.ndindex(grid_mass.shape):
        if grid_mass[env, node]:
            speed[env, node] = momentum[env, node] / grid_mass[env, node]
    for env, particle, slot in np.ndindex(index.shape):
        node = index[env, particle, slot]
        if node >= 0:
            recovered[env, particle] += weight[env, particle, slot] * speed[env, node]
    advanced = position + np.broadcast_to(dt, (len(position),))[:, None, None] * recovered
    return index, index >= 0, weight, gradient, grid_mass, momentum, speed, recovered, advanced


def _check(*args):
    expected = _enumerate(*args)
    with np.errstate(divide='raise', invalid='raise'):
        result = run(*args)
    for name, actual, reference in zip(result._fields, result, expected, strict=True):
        dtype = args[0].dtype if reference.dtype.kind == 'f' else reference.dtype
        assert_array_equal(actual, reference.astype(dtype), strict=True, err_msg=name)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('spacing', [1, 0.25, (0.5, 2, 4)])
@pytest.mark.parametrize('coord', [(2, 2, 3), (1.5, 2.5, 3.5), (2.25, 1.75, 3.125)])
def test_partition_and_constant_recovery(dtype, spacing, coord):
    position = np.array([[np.array(coord) * spacing + REFERENCE_ORIGIN]], dtype=dtype)
    velocity = np.array([[[2, -4, 1]]], dtype=dtype)
    mass = np.array([[2]], dtype=dtype)
    result = _check(position, mass, velocity, mass > 0, REFERENCE_ORIGIN, spacing, REFERENCE_SHAPE, 0.125)
    assert_array_equal(result.weight.sum(axis=2), 1)
    assert_array_equal(result.weight_gradient.sum(axis=2), 0)
    assert_array_equal(result.grid_mass.sum(axis=1), mass[:, 0])
    assert_array_equal(result.grid_momentum.sum(axis=1), 2 * velocity[:, 0])
    assert_array_equal(result.particle_velocity_new, velocity)
    assert_array_equal(result.particle_position, position + 0.125 * velocity)
    layout = Layout(1, 1, REFERENCE_SHAPE, nneighbor=27, dtype=dtype)
    for name, field in result._asdict().items():
        if name != 'weight_gradient':
            layout.check(name, field)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('start,step', [(1.25, 0.75), (4.75, -0.75), (1.5, 0.5)])
def test_reference_cross_cells(dtype, start, step):
    position = np.array([[[start, 2, 2]]], dtype=dtype)
    velocity = np.array([[[step * 2, 0, 0]]], dtype=dtype)
    mass = np.ones((1, 1), dtype=dtype)
    initial = position.copy()
    for frame in range(1, 6):
        result = _check(position, mass, velocity, mass > 0, (0, 0, 0), 1, REFERENCE_SHAPE, 0.5)
        position, velocity = result.particle_position, result.particle_velocity_new
        assert_array_equal(position, initial + [frame * step, 0, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('coord', [(-0.25, 2, 2), (-1.25, 2, 2), (0, 0, 0), (6, 4, 5),
                                   (6.75, 3, 1), (2, -1.5, 1), (3, 2, 6.5)])
def test_reference_clipped_support(dtype, coord):
    position = np.array([[np.array(coord) + REFERENCE_ORIGIN]], dtype=dtype)
    mass = np.ones((1, 1), dtype=dtype)
    velocity = np.array([[[4, 2, -1]]], dtype=dtype)
    result = _check(position, mass, velocity, mass > 0, REFERENCE_ORIGIN, 1, REFERENCE_SHAPE, 0.25)
    assert result.weight.sum() < 1
    assert_array_equal(result.particle_velocity_new, velocity * result.weight.sum())


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_grid(dtype, nenv):
    shape = (5, 3, 3)
    position = np.tile(np.array([[1, 1, 1], [3, 1, 1]], dtype=dtype), (nenv, 1, 1))
    mass = np.tile(np.array([1, 3], dtype=dtype), (nenv, 1))
    velocity = np.tile(np.array([[4, -1, 2], [0, 3, -2]], dtype=dtype), (nenv, 1, 1))
    velocity[:, :, 0] += np.arange(nenv, dtype=dtype)[:, None]
    dt = np.arange(1, nenv + 1, dtype=dtype) / 8
    result = _check(position, mass, velocity, mass > 0, (0, 0, 0), 1, shape, dt)
    total = (mass[..., None] * velocity).sum(axis=1)
    assert_array_equal(result.grid_mass.sum(axis=1), 4)
    assert_array_equal(result.grid_momentum.sum(axis=1), total)
    assert_array_equal((mass[..., None] * result.particle_velocity_new).sum(axis=1), total)
    assert_array_equal(result.grid_velocity[:, 22], total / 4)
    assert_array_equal(result.particle_position, position + dt[:, None, None] * result.particle_velocity_new)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('shape,particles', [(REFERENCE_SHAPE, 0), (REFERENCE_SHAPE, 2), ((3, 0, 4), 1)])
def test_empty_grid(dtype, shape, particles):
    position = np.ones((1, particles, 3), dtype=dtype)
    velocity = np.zeros_like(position)
    mass = np.ones((1, particles), dtype=dtype)
    valid = mass > 0
    if particles == 2:
        mass[0, 0] = 0
        valid[0, 1] = False
        position[0, 1] = np.nan
        velocity.fill(np.nan)
    result = _check(position, mass, velocity, valid, (0, 0, 0), 1, shape, 1)
    assert_array_equal(result.grid_mass, 0)
    assert_array_equal(result.particle_position, position)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_masked_particle_on_occupied_nodes(dtype):
    position = np.ones((1, 3, 3), dtype=dtype)
    velocity = np.full_like(position, np.nan)
    velocity[0, 0] = [1, 2, -1]
    mass = np.array([[2, 0, 4]], dtype=dtype)
    valid = np.array([[True, True, False]])
    result = _check(position, mass, velocity, valid, (0, 0, 0), 1, REFERENCE_SHAPE, 1)
    assert_array_equal(result.particle_velocity_new[:, 1:], 0)
    assert_array_equal(result.particle_position[:, 1:], 1)


LIMIT = 16 * np.finfo(np.float32).eps
KERNEL_ORIGIN = (-2., 1., .5)
KERNEL_SHAPE = (6, 4, 3)


def _compare(name, actual, reference):
    if reference.dtype.kind != 'f':
        np.testing.assert_array_equal(actual, reference, strict=True, err_msg=name)
        return
    assert actual.dtype == reference.dtype == np.float32
    for classify in (np.isnan, np.isposinf, np.isneginf):
        np.testing.assert_array_equal(classify(actual), classify(reference), err_msg=name)
    finite = np.isfinite(reference)
    ratio = np.zeros(reference.shape, np.float64)
    target = reference[finite].astype(np.float64)
    ratio[finite] = np.abs(actual[finite] - target) / (np.abs(target) + 1.)
    maximum = ratio.max(initial=0.)
    if maximum:
        where = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        assert maximum <= LIMIT, (name, where, actual[where], reference[where], maximum)


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    if request.param == 'level1':
        return lambda kernel, args: kernel.simulate_batch(*args)

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2

    def compiled(kernel, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, result = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return result

    return compiled


def _by_node(result):
    nodes = result.grid_mass.shape[1]
    valid = result.neighbor_valid
    assert result.node_index.dtype == np.int32
    assert result.weight.dtype == result.weight_gradient.dtype == np.float32
    np.testing.assert_array_equal(result.node_index[~valid], -1)
    index = result.node_index[valid]
    assert ((index >= 0) & (index < nodes)).all()
    env, particle, _ = np.nonzero(valid)
    weight = np.zeros((*valid.shape[:2], nodes), np.float32)
    gradient = np.zeros((*weight.shape, 3), np.float32)
    np.add.at(weight, (env, particle, index), result.weight[valid])
    np.add.at(gradient, (env, particle, index), result.weight_gradient[valid])
    return weight, gradient


def _compare_half_cell(result, reference):
    weight, gradient = _by_node(result)
    expected_weight, expected_gradient = _by_node(reference)
    _compare('weight', weight, expected_weight)
    _compare('weight_gradient', gradient, expected_gradient)
    mass = reference.grid_mass
    loaded = mass > mass.max(axis=1, keepdims=True) * LIMIT
    assert np.isfinite(result.grid_velocity[~loaded]).all()
    _compare('grid_velocity', np.where(loaded[..., None], result.grid_velocity, 0.),
             np.where(loaded[..., None], reference.grid_velocity, 0.))


def _frame(launch, kernel, grid, position, mass, velocity, valid, dt, *, half_cell=False):
    from neuron_sim.runtime.conv import CAPACITY

    nenv = len(mass)
    inputs = SimpleNamespace(nenv=nenv, position=position, mass=mass, velocity=velocity, valid=valid,
                             dt=np.broadcast_to(np.float32(dt), (nenv,)))
    reference = run(position, mass, velocity, valid, grid.origin, grid.spacing, grid.grid_shape, dt)
    assert kernel.writes == reference._fields
    assert 0 < kernel.sbuf_peak <= CAPACITY
    batches = [dict(zip(kernel.output_names, launch(kernel, args), strict=True)) for args in kernel.batches(inputs)]
    width = 128 * kernel.G
    assert len(batches) == (nenv + width - 1) // width
    fields = {}
    for name, expected in reference._asdict().items():
        if not expected.size:
            assert name not in kernel.output_names
            fields[name] = np.empty_like(expected)
            continue
        physical = np.concatenate([batch[name] for batch in batches]).reshape(-1, *expected.shape[1:])
        assert len(physical) == width * len(batches)
        np.testing.assert_array_equal(physical[nenv:], np.broadcast_to(physical[0], physical[nenv:].shape), strict=True)
        actual = physical[:nenv]
        if name == 'neighbor_valid':
            mask = actual.astype(bool) if half_cell else expected
            np.testing.assert_array_equal(actual, mask.astype(np.int32), strict=True)
            actual = actual.astype(bool)
        if not half_cell or name not in ('node_index', 'neighbor_valid', 'weight', 'weight_gradient', 'grid_velocity'):
            _compare(name, actual, expected)
        fields[name] = actual
    result = Transfer(**fields)
    absent = ~result.neighbor_valid
    np.testing.assert_array_equal(result.weight[absent], 0.)
    np.testing.assert_array_equal(result.weight_gradient[absent], 0.)
    if half_cell:
        _compare_half_cell(result, reference)
    else:
        empty = reference.grid_mass == 0
        for field in (result.grid_mass, result.grid_momentum, result.grid_velocity):
            np.testing.assert_array_equal(field[empty], 0.)
    stationary = ~(reference.weight > 0).any(axis=-1)
    np.testing.assert_array_equal(result.particle_velocity_new[stationary], 0.)
    np.testing.assert_array_equal(result.particle_position[stationary], position[stationary])
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('start, step', [(1.25, .75), (3.75, -.75), (1.5, .5)])
def test_kernel_cross_cells(launch, start, step):
    from neuron_sim.mpm.core.mpm_quadratic_transfer.kernel import Grid, build

    grid = Grid(1, KERNEL_ORIGIN, 1., KERNEL_SHAPE)
    kernel = build(grid)
    position = np.array([[[start, 1.5, 1.]]], np.float32) + np.array(KERNEL_ORIGIN, np.float32)
    initial = position.copy()
    velocity = np.array([[[step * 2, 0, 0]]], np.float32)
    mass = np.ones((1, 1), np.float32)
    addresses = []
    for frame in range(1, 5):
        result = _frame(launch, kernel, grid, position, mass, velocity, mass > 0, .5)
        position, velocity = result.particle_position, result.particle_velocity_new
        np.testing.assert_array_equal(position, initial + [frame * step, 0, 0])
        addresses.append(result.node_index[0, 0, 0])
    assert len(set(addresses)) >= 2


@pytest.mark.simulator
@pytest.mark.parametrize('nenv, group', [(1, 1), (7, 2), (129, 1)])
def test_shared_nodes(launch, nenv, group):
    from neuron_sim.mpm.core.mpm_quadratic_transfer.kernel import Grid, build

    grid = Grid(3, KERNEL_ORIGIN, (.5, 2., .25), KERNEL_SHAPE)
    position = np.tile(np.array([[1, 1, 1], [2, 1, 1], [2, 1, 1]], np.float32), (nenv, 1, 1))
    position *= grid.spacing
    position += KERNEL_ORIGIN
    mass = np.tile(np.array([1, 3, 2], np.float32), (nenv, 1))
    velocity = np.tile(np.array([[2, -1, 0], [-1, 3, 1], [4, -2, 1]], np.float32), (nenv, 1, 1))
    velocity[:, 0, 0] += np.arange(nenv, dtype=np.float32) / 32
    dt = np.arange(nenv, dtype=np.float32) / 256
    result = _frame(launch, build(grid, G=group), grid, position, mass, velocity, mass > 0, dt)
    np.testing.assert_array_equal(result.grid_mass.sum(axis=1), 6.)
    np.testing.assert_array_equal(result.grid_momentum.sum(axis=1), (mass[..., None] * velocity).sum(axis=1))
    np.testing.assert_array_equal(result.particle_position[0], position[0])


@pytest.mark.simulator
@pytest.mark.parametrize('coord', [(-1.5, 1., 1.), (-.25, 2., 1.), (0., 0., 0.), (5.75, 3., 1.),
                                   (2., 4.5, 1.), (1., 1., 3.5)])
def test_kernel_clipped_support(launch, coord):
    from neuron_sim.mpm.core.mpm_quadratic_transfer.kernel import Grid, build

    grid = Grid(1, KERNEL_ORIGIN, .25, KERNEL_SHAPE)
    position = np.array([[coord]], np.float32) * grid.spacing + np.array(KERNEL_ORIGIN, np.float32)
    mass = np.ones((1, 1), np.float32)
    velocity = np.array([[[-2., 4., 1.]]], np.float32)
    result = _frame(launch, build(grid), grid, position, mass, velocity, mass > 0, .125)
    assert result.weight.sum() < 1
    np.testing.assert_array_equal(result.particle_velocity_new, velocity * result.weight.sum())


@pytest.mark.simulator
@pytest.mark.parametrize('shape', [KERNEL_SHAPE, (3, 0, 4)])
def test_inactive_and_empty(launch, shape):
    from neuron_sim.mpm.core.mpm_quadratic_transfer.kernel import Grid, build

    grid = Grid(4, (0., 0., 0.), 1., shape)
    position = np.ones((1, 4, 3), np.float32)
    position[0, 1] = [np.nan, np.inf, -np.inf]
    velocity = np.full_like(position, np.nan)
    velocity[0, 0] = [2., -1., 3.]
    mass = np.array([[2., 1., 0., -1.]], np.float32)
    valid = np.array([[True, False, True, True]])
    _frame(launch, build(grid), grid, position, mass, velocity, valid, .25)


@pytest.mark.simulator
def test_irregular_grid(launch):
    from neuron_sim.mpm.core.mpm_quadratic_transfer.kernel import Grid, build

    rng = np.random.default_rng(113)
    grid = Grid(4, KERNEL_ORIGIN, (.7, 1.25, .9), (7, 5, 4))
    position = rng.uniform(-1., [7., 5., 4.], size=(7, 4, 3)) * grid.spacing + KERNEL_ORIGIN
    velocity = rng.uniform(-1., 1., position.shape).astype(np.float32)
    mass = rng.uniform(.1, 2., (7, 4)).astype(np.float32)
    _frame(launch, build(grid), grid, position.astype(np.float32), mass, velocity, mass > 0, .1)


@pytest.mark.simulator
def test_half_cell_rounding(launch):
    from neuron_sim.mpm.core.mpm_quadratic_transfer.kernel import Grid, build

    grid = Grid(2, (0., 0., 0.), (.7, 1.1, .9), KERNEL_SHAPE)
    position = np.array([[[1.7499999, 1.65, 1.3499999], [1.75, 1.65, 1.35]]], np.float32)
    mass = np.ones((1, 2), np.float32)
    velocity = np.array([[[1., -1., 2.], [3., 1., 0.]]], np.float32)
    _frame(launch, build(grid), grid, position, mass, velocity, mass > 0, .125, half_cell=True)


@pytest.mark.simulator
def test_no_particles(launch):
    from neuron_sim.mpm.core.mpm_quadratic_transfer.kernel import Grid, build

    grid = Grid(0, KERNEL_ORIGIN, 1., KERNEL_SHAPE)
    position = np.empty((7, 0, 3), np.float32)
    mass = np.empty((7, 0), np.float32)
    _frame(launch, build(grid), grid, position, mass, position.copy(), mass > 0, .25)


@pytest.mark.simulator
def test_moving_tail(launch):
    from neuron_sim.mpm.core.mpm_quadratic_transfer.kernel import Grid, build

    grid = Grid(2, KERNEL_ORIGIN, 1., KERNEL_SHAPE)
    kernel = build(grid)
    position = np.tile(np.array([[1.25, 1., 1.], [2., 1., 1.]], np.float32), (129, 1, 1))
    position += KERNEL_ORIGIN
    mass = np.ones((129, 2), np.float32)
    velocity = np.zeros_like(position)
    velocity[:, :, 0] = [1., 2.]
    dt = np.arange(129, dtype=np.float32) / 256
    for _ in range(3):
        result = _frame(launch, kernel, grid, position, mass, velocity, mass > 0, dt)
        position, velocity = result.particle_position, result.particle_velocity_new
    assert result.node_index[-1, 0, 0] != result.node_index[0, 0, 0]


def _light_particle():
    """A particle of 2**-60 kg a 2**-12 fraction past a half-node on every axis: its far node (3, 3, 2) gets a
    quadratic weight 0.5 (2**-12)**2 per axis, 2**-75, and a subnormal mass of 2**-135 kg."""
    delta = 2.**-12
    position = (np.array([[[1.5 + delta, 1.5 + delta, .5 + delta]]]) + KERNEL_ORIGIN).astype(np.float32)
    mass = np.full((1, 1), 2.**-60, np.float32)
    velocity = np.array([[[-2., 4., 1.]]], np.float32)
    return position, mass, velocity


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``)."""
    position, mass, velocity = _light_particle()
    result = run(position, mass, velocity, mass > 0, KERNEL_ORIGIN, 1., KERNEL_SHAPE, .125)
    subnormal = (result.grid_mass > 0) & (result.grid_mass <= np.finfo(np.float32).tiny)
    assert subnormal.sum() == 1
    assert_array_equal(result.grid_velocity[subnormal], 0)
    assert np.isfinite(result.particle_velocity_new).all()


@pytest.mark.simulator
def test_kernel_subnormal_node_mass(launch):
    """The kernel empties the same node. Before the rule it multiplied its momentum by a reciprocal that overflows:
    an infinite grid velocity, sampled into the particle velocity and position (2026-12-28)."""
    from neuron_sim.mpm.core.mpm_quadratic_transfer.kernel import Grid, build

    grid = Grid(1, KERNEL_ORIGIN, 1., KERNEL_SHAPE)
    position, mass, velocity = _light_particle()
    result = _frame(launch, build(grid), grid, position, mass, velocity, mass > 0, .125)
    subnormal = (result.grid_mass > 0) & (result.grid_mass <= np.finfo(np.float32).tiny)
    assert subnormal.sum() == 1
    assert_array_equal(result.grid_velocity[subnormal], 0)
    for field in (result.grid_velocity, result.particle_velocity_new, result.particle_position):
        assert np.isfinite(field).all()
