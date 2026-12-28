"""Distance-based finite-grid reference, independent of stencil generation.

The kernel cases are two-level checks of the complete finite-grid PIC kernel against the reference.
"""

from itertools import count
from math import prod
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.mpm.domain.mpm_domain_transfer import reference as domain
from neuron_sim.mpm.domain.mpm_domain_transfer import reference as numpy_ref

SHAPE = (5, 4, 3)
ORIGIN = (-2, 3, -1)
SPACING = (0.5, 2, 1)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _basis(radius):
    return 0.75 - radius**2 if radius <= 0.5 else (1.5 - radius)**2 / 2


def _reference(position, mass, velocity, valid, origin, spacing, shape, dt):
    index = np.full((*mass.shape, 27), -1, np.int32)
    weights = np.zeros(index.shape)
    total = np.zeros(mass.shape)
    status = np.full(mass.shape, domain.INACTIVE, np.uint8)
    grid = np.zeros((len(mass), prod(shape)))
    momentum = np.zeros((*grid.shape, 3))
    speed = np.zeros_like(momentum)
    result = velocity.astype(float)
    advanced = position.astype(float)
    steps = np.broadcast_to(dt, (len(mass),))
    locations = np.array(list(np.ndindex(shape))).reshape(-1, 3) * np.asarray(spacing) + origin
    for key in np.ndindex(mass.shape):
        if not valid[key] or mass[key] <= 0:
            continue
        support = []
        for node, location in enumerate(locations):
            distance = (position[key] - location) / spacing
            if not all(-1.5 <= value < 1.5 for value in distance):
                continue
            slot = sum(stride * (0 if value >= 0.5 else 1 if value >= -0.5 else 2)
                       for stride, value in zip((9, 3, 1), distance, strict=True))
            index[*key, slot] = node
            raw = prod(_basis(abs(value)) for value in distance)
            total[key] += raw
            support.append((node, slot, raw))
        if not total[key]:
            status[key] = domain.ZERO_WEIGHT if support else domain.OUTSIDE
            continue
        status[key] = domain.INTERIOR if len(support) == 27 else domain.TRUNCATED
        for node, slot, raw in support:
            fraction = raw / total[key]
            weights[*key, slot] = fraction
            amount = fraction * float(mass[key])
            grid[key[0], node] += amount
            momentum[key[0], node] += amount * result[key]
    for key in np.ndindex(grid.shape):
        if grid[key] > 0:
            speed[key] = momentum[key] / grid[key]
    for key in np.ndindex(mass.shape):
        if total[key] > 0:
            result[key] = sum(coef * speed[key[0], node]
                              for node, coef in zip(index[key], weights[key], strict=True) if node >= 0)
            advanced[key] += steps[key[0]] * result[key]
    return index, index >= 0, total, weights, status, total > 0, grid, momentum, speed, result, advanced


def _check(*args):
    expected = _reference(*args)
    with np.errstate(divide='raise', invalid='raise', over='raise'):
        actual = domain.run(*args)
    peak = 0.0
    for name, field, ref in zip(actual._fields, actual, expected, strict=True):
        if args[0].dtype == np.float32 and ref.dtype.kind == 'f':
            assert field.dtype == np.float32 and field.shape == ref.shape
            ratio = np.abs(field - ref) / ((np.abs(ref) + 1) * 16 * np.finfo(np.float32).eps)
            assert np.all(ratio <= 1), name
            peak = max(peak, ratio.max(initial=0))
        else:
            assert_array_equal(field, ref, strict=True, err_msg=name)
    return actual


@pytest.mark.parametrize(('coord', 'state', 'slots'), [
    ((2, 1, 1), domain.INTERIOR, 27),
    ((0, 1, 1), domain.TRUNCATED, 18),
    ((4, 0, 1), domain.TRUNCATED, 12),
    ((0, 3, 2), domain.TRUNCATED, 8),
    ((-1.25, 1.25, 1), domain.TRUNCATED, 9),
    ((5.25, 4, 3), domain.TRUNCATED, 1),
    ((-1.5, 1, 1), domain.ZERO_WEIGHT, 9),
    ((5.5, 1, 1), domain.OUTSIDE, 0),
    ((-2, 1, 1), domain.OUTSIDE, 0),
    ((0.5, 1.5, 0.5), domain.INTERIOR, 27),
])
def test_reference_support(dtype, coord, state, slots):
    position = np.array([[np.array(coord) * SPACING + ORIGIN]], dtype)
    velocity = np.array([[[2, -1, 4]]], dtype)
    out = _check(position, np.array([[3]], dtype), velocity, np.array([[True]]), ORIGIN, SPACING, SHAPE, 0.25)
    assert out.status.item() == state
    nodes = out.node_index[out.neighbor_valid]
    assert len(nodes) == len(np.unique(nodes)) == slots
    if not out.updated.item():
        assert_array_equal(out.particle_velocity_new, velocity)
        assert_array_equal(out.particle_position, position)
        assert not out.grid_mass.any()


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reference_shared_nodes(dtype, nenv):
    coords = np.array([[0, 0, 0], [0.25, 0.5, -0.25], [1, 1, 1], [4, 3, 2], [-2, 0, 0], [-1.5, 0, 0]])
    position = np.tile(coords * SPACING + ORIGIN, (nenv, 1, 1)).astype(dtype)
    mass = np.tile([3, 2, 1, 5, 7, 11], (nenv, 1)).astype(dtype)
    mass[:, 0] += np.arange(nenv) % 5
    velocity = (np.arange(position.size).reshape(position.shape) % 9 - 4).astype(dtype)
    valid = np.ones_like(mass, bool)
    valid[1::2, 1] = False
    dt = (np.arange(nenv) % 4).astype(dtype) / 8
    inputs = position, mass, velocity, valid, ORIGIN, SPACING, SHAPE, dt
    for field in (position, mass, velocity, valid, dt):
        field.flags.writeable = False
    out = _check(*inputs)
    assert not np.shares_memory(out.particle_position, position)
    assert not np.shares_memory(out.particle_velocity_new, velocity)


def test_constant_field_and_conservation(dtype):
    position = np.array([[[-1, -1, -1], [-1, 1, -1], [1, 1, -1], [1, 1, 1], [7, 1, 1]]], dtype)
    mass = np.array([[1, 2, 4, 8, 16]], dtype)
    velocity = np.tile(np.array([2, -4, 8], dtype), (1, 5, 1))
    out = _check(position, mass, velocity, np.ones_like(mass, bool), (0, 0, 0), 1, SHAPE, 0.125)
    assert_array_equal(out.weight.sum(axis=-1), [[1, 1, 1, 1, 0]])
    assert_array_equal(out.updated, [[True, True, True, True, False]])
    assert out.grid_mass.sum() == 15
    assert_array_equal(out.grid_momentum.sum(axis=1), [[30, -60, 120]])
    assert_array_equal(out.particle_velocity_new, velocity)
    assert_array_equal(out.particle_position[:, :4], position[:, :4] + velocity[:, :4] / 8)


def test_discard_not_clamp(dtype):
    position = np.zeros((1, 1, 3), dtype)
    velocity = np.array([[[7, -7, 0]]], dtype)
    out = _check(position, np.array([[7]], dtype), velocity, np.array([[True]]), (0, 0, 0), 1, (2, 1, 1), 0.5)
    assert_array_equal(out.grid_mass, [[6, 1]])
    assert_array_equal(out.grid_momentum, [[[42, -42, 0], [7, -7, 0]]])
    assert_array_equal(out.particle_velocity_new, velocity)
    assert not np.array_equal(out.grid_mass, [[49 / 8, 7 / 8]])


def test_leave_and_reenter(dtype):
    position = np.array([[[1, 1, 1]]], dtype)
    velocity = np.array([[[6, 0, 0]]], dtype)
    mass, valid = np.ones((1, 1), dtype), np.array([[True]])
    first = _check(position, mass, velocity, valid, (0, 0, 0), 1, SHAPE, 1)
    off = _check(first.particle_position, mass, first.particle_velocity_new, valid, (0, 0, 0), 1, SHAPE, 1)
    assert off.status.item() == domain.OUTSIDE
    assert_array_equal(off.particle_position, first.particle_position)
    assert_array_equal(off.particle_velocity_new, velocity)
    returned = off.particle_position.copy()
    returned[..., 0] -= 4
    back = _check(returned, mass, off.particle_velocity_new, valid, (0, 0, 0), 1, SHAPE, 0.125)
    assert back.updated.item() and back.grid_mass.sum() == 1
    assert_array_equal(back.particle_position, [[[3.75, 1, 1]]])


def test_tiny_support_zero_sample_still_commits(dtype):
    position = np.full((1, 2, 3), -1.5 + 2**-10, dtype)
    velocity = np.array([[[1, 2, 3], [-1, -2, -3]]], dtype)
    mass = np.ones((1, 2), dtype)
    out = _check(position, mass, velocity, np.ones_like(mass, bool), (0, 0, 0), 1, SHAPE, 1)
    assert out.updated.all()
    assert_array_equal(out.particle_velocity_new, np.zeros_like(velocity))
    assert out.grid_mass[0, 0] == 2


@pytest.mark.parametrize('shape', [(0, 4, 2), (1, 1, 1), SHAPE])
def test_inactive_and_empty(dtype, shape):
    position = np.zeros((1, 4, 3), dtype)
    velocity = np.arange(12, dtype=dtype).reshape(position.shape)
    mass = np.array([[0, -1, 3, 2]], dtype)
    valid = np.array([[True, True, False, True]])
    out = _check(position, mass, velocity, valid, (0, 0, 0), 1, shape, 0.25)
    assert_array_equal(out.status[:, :3], np.full((1, 3), domain.INACTIVE))
    assert_array_equal(out.particle_velocity_new[:, :3], velocity[:, :3])
    assert_array_equal(out.particle_position[:, :3], position[:, :3])


KERNEL_ORIGIN = (-2., 3., -1.)
KERNEL_SPACING = (.5, 2., 1.)
KERNEL_SHAPE = (4, 3, 3)


def _inputs(coords, nenv):
    rng = np.random.default_rng(118 + nenv)
    mass = rng.uniform(.25, 3, (nenv, len(coords))).astype(np.float32)
    velocity = rng.uniform(-2, 2, (*mass.shape, 3)).astype(np.float32)
    position = np.broadcast_to(np.array(coords, np.float32).reshape(-1, 3), velocity.shape).copy()
    position *= KERNEL_SPACING
    position += KERNEL_ORIGIN
    dt = rng.uniform(.01, .2, nenv).astype(np.float32)
    return SimpleNamespace(nenv=nenv, position=position, mass=mass, velocity=velocity,
                           valid=np.ones_like(mass, bool), dt=dt)


def _compare(actual, expected):
    peak = 0.
    for name, value, ref in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == ref.shape, name
        if ref.dtype.kind != 'f':
            np.testing.assert_array_equal(value, ref, err_msg=name)
            continue
        assert value.dtype == ref.dtype == np.float32
        ratio = np.abs(value.astype(np.float64) - ref) / ((np.abs(ref.astype(np.float64)) + 1)
                                                         * 16 * np.finfo(np.float32).eps)
        assert np.all(ratio <= 1), (name, ratio.max())
        peak = max(peak, ratio.max(initial=0.))
        if name in ('particle_position', 'particle_velocity_new'):
            np.testing.assert_array_equal(value[~expected.updated].view(np.uint32),
                                          ref[~expected.updated].view(np.uint32))


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, tmp_path, monkeypatch):
    from neuron_sim.mpm.domain.mpm_domain_transfer import kernel as domain
    from neuron_sim.runtime.conv import CAPACITY

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2

    launches = count()

    def run(data, shape=KERNEL_SHAPE, spacing=KERNEL_SPACING):
        kernel = domain.build(domain.Grid(data.mass.shape[1], KERNEL_ORIGIN, spacing, shape))
        assert 0 < kernel.sbuf_peak <= CAPACITY
        assert kernel.reads == ('position', 'mass', 'velocity', 'valid', 'dt')

        def frame():
            expected = numpy_ref.run(data.position, data.mass, data.velocity, data.valid, KERNEL_ORIGIN, spacing, shape,
                                     data.dt)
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
                for name, result in zip(kernel.output_names, outputs, strict=True):
                    ref = getattr(expected, name)
                    assert result.dtype == (np.float32 if ref.dtype.kind == 'f' else np.int32)
                    chunks[name].append(result.reshape(128, *ref.shape[1:]))
            actual = domain.Transfer(*(np.concatenate(chunks[name])[:data.nenv] if name in chunks
                                       else np.empty_like(getattr(expected, name)) for name in kernel.writes))
            _compare(actual, expected)
            return actual

        return frame

    return run


@pytest.mark.parametrize(('coord', 'slots', 'status'), [
    ((1.25, 1, 1), 27, numpy_ref.INTERIOR), ((0, 1, 1), 18, numpy_ref.TRUNCATED),
    ((3, 0, 1), 12, numpy_ref.TRUNCATED), ((0, 2, 0), 8, numpy_ref.TRUNCATED),
    ((-1.5, 1, 1), 9, numpy_ref.ZERO_WEIGHT), ((4.5, 1, 1), 0, numpy_ref.OUTSIDE),
    ((.5, .5, 1.5), 18, numpy_ref.TRUNCATED), ((4.25, 3, 3), 1, numpy_ref.TRUNCATED),
    ((.5, .5, .5), 27, numpy_ref.INTERIOR), ((-1.25, 1.25, 1), 9, numpy_ref.TRUNCATED),
])
def test_kernel_support(check, coord, slots, status):
    data = _inputs([coord], 1)
    out = check(data)()
    assert out.status.item() == status
    assert out.neighbor_valid.sum() == slots
    if not out.updated.item():
        assert not out.grid_mass.any()


def test_reentry(check):
    data = _inputs([(-4, 0, 0), (1, 1, 1)], 7)
    frame = check(data)
    before = frame()
    assert not before.updated[:, 0].any()
    assert before.updated[:, 1].all()
    data.position[:, 0] = KERNEL_ORIGIN
    data.position[::2, 1, 0] = KERNEL_ORIGIN[0] + 4.5 * KERNEL_SPACING[0]
    after = frame()
    assert after.updated[:, 0].all()
    np.testing.assert_array_equal(after.updated[:, 1], np.arange(data.nenv) % 2)
    assert not after.neighbor_valid[::2, 1].any()
    np.testing.assert_array_equal(after.node_index[1::2, 1], before.node_index[1::2, 1])
    assert np.all(after.grid_mass[:, 0] > before.grid_mass[:, 0])


def test_kernel_shared_nodes(check):
    data = _inputs([(0, 0, 0), (0, 0, 0), (.2, .9, 1), (2, 1, 1)], 129)
    data.position[:, 2, 0] += np.linspace(-.25, 1.5, data.nenv, dtype=np.float32)
    data.position[-1, 3] = 100
    out = check(data)()
    assert not out.updated[-1, 3]
    np.testing.assert_array_equal(out.particle_velocity_new[:, 0], out.particle_velocity_new[:, 1])


def test_inactive(check):
    data = _inputs([(1, 0, 0)] * 4, 7)
    data.valid[:, 0] = False
    data.mass[:, 1:3] = [0, -1]
    data.velocity[:, 3] = 0
    out = check(data, (2, 2, 2), 1.)()
    assert not out.updated[:, :3].any()
    assert out.updated[:, 3].all()
    assert not out.grid_momentum.any()


def test_empty_axis(check):
    out = check(_inputs([(0, 0, 0)], 1), (1, 0, 2))()
    assert out.status.item() == numpy_ref.OUTSIDE
    assert out.grid_velocity.shape == (1, 0, 3)


def test_cancellation(check):
    data = _inputs([(1, 1, 1)] * 2, 7)
    data.mass[:] = 1
    data.velocity[:, 1] = -data.velocity[:, 0]
    out = check(data)()
    assert out.updated.all()
    assert not out.particle_velocity_new.any()
    np.testing.assert_array_equal(out.particle_position, data.position)


def test_single_node(check):
    data = _inputs([(0, 0, 0), (.75, .5, -.25)], 7)
    out = check(data, (1, 1, 1))()
    assert np.all(out.neighbor_valid.sum(axis=2) == 1)
    assert out.updated.all()


@pytest.mark.simulator
@pytest.mark.parametrize('particles', [0, 3])
def test_nki_array_interface(particles):
    from neuron_sim.mpm.domain.mpm_domain_transfer import kernel as domain

    data = _inputs([(0, 0, 0), (1, 1, 1), (-2, 0, 0)][:particles], 7)
    args = (data.position, data.mass, data.velocity, data.valid, KERNEL_ORIGIN, KERNEL_SPACING, KERNEL_SHAPE, .125)
    actual = domain.run(*args)
    expected = numpy_ref.run(*args)
    assert [field.dtype for field in actual] == [field.dtype for field in expected]
    _compare(actual, expected)


def _light_inputs():
    """A particle of 2**-100 kg a 2**-12 fraction past a half-node on x and past a node on y and z: 8 of its nodes
    get subnormal masses (environment 1 holds a particle of 1 kg at the same place, all normal)."""
    data = _inputs([(1.5 + 2.**-12, 1 + 2.**-12, 1 + 2.**-12)], 2)
    data.mass[0] = 2.**-100
    return data


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``)."""
    data = _light_inputs()
    out = numpy_ref.run(data.position, data.mass, data.velocity, data.valid, KERNEL_ORIGIN, KERNEL_SPACING,
                        KERNEL_SHAPE, data.dt)
    subnormal = (out.grid_mass > 0) & (out.grid_mass <= np.finfo(np.float32).tiny)
    assert subnormal.sum() == 8 and not subnormal[1].any()
    np.testing.assert_array_equal(out.grid_velocity[subnormal], 0)
    assert np.isfinite(out.particle_velocity_new).all()


def test_kernel_subnormal_node_mass(check):
    """The kernel empties the same nodes. Before the rule it multiplied their momenta by a reciprocal that
    overflows: infinite grid velocities sampled into the particle (2026-12-28)."""
    out = check(_light_inputs())()
    subnormal = (out.grid_mass > 0) & (out.grid_mass <= np.finfo(np.float32).tiny)
    assert subnormal.sum() == 8
    np.testing.assert_array_equal(out.grid_velocity[subnormal], 0)
    for field in (out.grid_velocity, out.particle_velocity_new, out.particle_position):
        assert np.isfinite(field).all()
