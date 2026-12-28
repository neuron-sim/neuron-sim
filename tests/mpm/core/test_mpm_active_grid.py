"""Independent key grouping and dense, persistent-grid replay of the active MPM grid.

The kernel cases run the same frame scenarios through NKI and the lowered trn2 program.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.mpm.core.mpm_active_grid import reference as mpm_active_grid
from neuron_sim.mpm.core.mpm_active_grid import reference as numpy_ref
from neuron_sim.mpm.domain.mpm_domain_transfer import reference as mpm_domain_transfer


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected, dtype):
    assert actual.dtype == dtype
    assert actual.shape == expected.shape
    if dtype == np.float64:
        assert_array_equal(actual, expected)
        return 0
    error = abs(actual.astype(np.float64) - expected)
    ratio = error / ((abs(expected) + 1) * (16 * np.finfo(np.float32).eps))
    assert np.all(ratio <= 1)
    assert_array_equal(actual[expected == 0], 0)
    return ratio.max(initial=0)


def _replay(frames):
    previous = None
    peak = 0
    for inputs, capacity in frames:
        mass, velocity, material, coord, weight, valid, inside = inputs
        result = mpm_active_grid.run(*inputs, capacity, previous)
        nenv = len(mass)
        if previous is None:
            old_keys = [[] for _ in range(nenv)]
            old_capacity = 0
            replay = np.zeros((nenv, 3, 7, 7, 7, 4))
        dense = np.zeros_like(replay)
        keys = np.zeros((nenv, capacity, 4), np.int64)
        index = np.full(weight.shape, -1)
        revoked = np.zeros((nenv, old_capacity), bool)
        counts = np.zeros(nenv, int)
        packed = np.zeros((nenv, capacity, 4))
        speed = np.zeros((nenv, capacity, 3))
        sampled = np.zeros(velocity.shape)
        for env in range(nenv):
            groups = {}
            for particle, slot in np.ndindex(weight.shape[1:]):
                point = env, particle
                entry = env, particle, slot
                if not (valid[point] and mass[point] > 0 and inside[entry] and weight[entry] > 0):
                    continue
                key = (int(material[point]), *map(int, coord[entry]))
                index[entry] = groups.setdefault(key, len(groups))
                address = (env, key[0], *(axis + 3 for axis in key[1:]))
                amount = float(mass[point]) * float(weight[entry])
                dense[address] += amount * np.array([1., *velocity[point]], dtype=np.float64)
            counts[env] = len(groups)
            for row, key in enumerate(old_keys[env]):
                revoked[env, row] = key not in groups
                if result.revoked[env, row]:
                    replay[env, key[0], key[1] + 3, key[2] + 3, key[3] + 3] = 0
            old_keys[env] = list(groups)
            for key, row in groups.items():
                keys[env, row] = key
                address = (env, key[0], *(axis + 3 for axis in key[1:]))
                packed[env, row] = dense[address]
                speed[env, row] = dense[address][1:] / dense[address][0]
                phase, left, middle, right = result.node_key[env, row]
                replay[env, phase, left + 3, middle + 3, right + 3] = (
                    result.grid_mass[env, row], *result.grid_momentum[env, row])
            for particle, slot in np.ndindex(weight.shape[1:]):
                entry = env, particle, slot
                if index[entry] >= 0:
                    address = (env, material[env, particle], *(coord[entry] + 3))
                    node = dense[address]
                    sampled[env, particle] += float(weight[entry]) * (node[1:] / node[0])
        assert_array_equal(result.node_key, keys)
        assert_array_equal(result.node_index, index)
        assert_array_equal(result.count, counts)
        assert_array_equal(result.revoked, revoked)
        for actual, expected in ((result.grid_mass, packed[..., 0]), (result.grid_momentum, packed[..., 1:]),
                                 (result.grid_velocity, speed), (result.particle_velocity_new, sampled),
                                 (replay.astype(mass.dtype), dense)):
            peak = max(peak, _check(actual, expected, mass.dtype))
        previous, old_capacity = result, capacity
    return previous


def _frame(dtype):
    mass = np.array([[2, 1, 3, 0, 4]], dtype)
    velocity = np.array([[[3, 1, -2], [-1, 2, 4], [8, -2, 1], [np.nan] * 3, [np.nan] * 3]], dtype)
    material = np.array([[1, 1, 0, 2, 2]], np.int32)
    coord = np.zeros((1, 5, 4, 3), np.int32)
    coord[:, :, 0] = [2, -1, 0]
    coord[:, :, 1] = [-1, -1, -1]
    coord[:, :, 2] = coord[:, :, 0]
    weight = np.tile(np.array([.25, .5, .25, 0], dtype), (1, 5, 1))
    valid = np.array([[True, True, True, True, False]])
    inside = np.ones(weight.shape, bool)
    inside[0, 1, 1] = False
    weight[0, 1, 1] = np.nan
    return mass, velocity, material, coord, weight, valid, inside


def test_duplicates_and_materials(dtype):
    result = _replay([(_frame(dtype), 4)])
    assert_array_equal(result.node_index[0, :3], [[0, 1, 0, -1], [0, -1, 0, -1], [2, 3, 2, -1]])
    assert_array_equal(result.grid_mass, [[1.5, 1, 1.5, 1.5]])
    assert_array_equal(result.particle_velocity_new[0, 2], [8, -2, 1])


def test_migration(dtype):
    frames = []
    for step, offset in enumerate([0, 1, 2, 1, 0, -1, 0]):
        inputs = _frame(dtype)
        inputs[3][..., 2] += offset
        inputs[1][..., 0] += step
        inputs[2][0, 2] = step % 2
        frames.append((inputs, 4 + step % 2))
    _replay(frames)


def test_reorder_and_shrink(dtype):
    changed = _frame(dtype)
    changed[3][:] = changed[3][:, :, [1, 0, 1, 3]]
    changed[5][0, 2] = False
    _replay([(_frame(dtype), 6), (changed, 2), (_frame(dtype), 4)])


def test_origin_and_cancellation(dtype):
    inputs = _frame(dtype)
    inputs[0][0, :2] = 1
    inputs[1][0, 1] = -inputs[1][0, 0]
    inputs[2].fill(0)
    inputs[3].fill(0)
    inputs[4][0, 0, 1] = 0
    inputs[5][0, 2] = False
    result = _replay([(inputs, 5), (inputs, 1), (_frame(dtype), 4)])
    assert_array_equal(result.revoked, [[True]])


@pytest.mark.parametrize('empty', ['particles', 'slots', 'mask', 'mass', 'weight'])
def test_empty_and_reappear(dtype, empty):
    inputs = _frame(dtype)
    if empty == 'particles':
        inputs = tuple(field[:, :0] for field in inputs)
    elif empty == 'slots':
        inputs = tuple(field[:, :, :0] if pos in (3, 4, 6) else field for pos, field in enumerate(inputs))
    else:
        inputs[{'mask': 6, 'mass': 0, 'weight': 4}[empty]].fill(0 if empty == 'mask' else -1)
    _replay([(_frame(dtype), 5), (inputs, 0), (inputs, 3), (_frame(dtype), 4)])


@pytest.mark.parametrize('capacity', [0, 3])
def test_capacity_retry(dtype, capacity):
    inputs = tuple(np.repeat(field, 2, axis=0) for field in _frame(dtype))
    inputs[5][0] = False
    previous = mpm_active_grid.run(*inputs, 4)
    snapshot = [field.copy() for field in previous]
    inputs[3][1, ..., 1] += 1
    with pytest.raises(ValueError, match='need 4'):
        mpm_active_grid.run(*inputs, capacity, previous)
    result = mpm_active_grid.run(*inputs, 4, previous)
    assert_array_equal(result.count, [0, 4])
    assert_array_equal(result.revoked[1], True)
    for field, saved in zip(previous, snapshot, strict=True):
        assert_array_equal(field, saved)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batch(dtype, nenv):
    rng = np.random.default_rng(3030)
    frames = []
    for step in range(3):
        shape = nenv, 6
        slots = *shape, 5
        mass = rng.uniform(.1, 3, shape).astype(dtype)
        velocity = rng.uniform(-2, 2, (*shape, 3)).astype(dtype)
        material = rng.integers(0, 3, shape)
        coord = rng.integers(-1, 2, (*slots, 3))
        weight = rng.uniform(.01, .4, slots).astype(dtype)
        valid = rng.random(shape) > .2
        inside = rng.random(slots) > .1
        valid[-1] = step != 1
        frames.append(((mass, velocity, material, coord, weight, valid, inside), 30))
    _replay(frames)


def test_domain_stencil(dtype):
    position = np.array([[[-.25, 1, 1], [1.5, 1.5, .5], [4, 0, 0]]], dtype)
    mass = np.array([[1, 2, 3]], dtype)
    velocity = np.array([[[2, -1, 0], [1, 0, 3], [0, 2, 1]]], dtype)
    valid = np.ones_like(mass, bool)
    shape = (3, 4, 3)
    domain = mpm_domain_transfer.run(position, mass, velocity, valid, [0] * 3, 1, shape, 0)
    coord = np.stack(np.unravel_index(domain.node_index.clip(min=0), shape), axis=-1)
    inputs = mass, velocity, np.zeros_like(mass, int), coord, domain.weight, valid, domain.neighbor_valid
    _replay([(inputs, 36)])


def test_large_signed_keys(dtype):
    inputs = _frame(dtype)
    coord = inputs[3].astype(np.int64)
    coord[..., 0] += 2**50
    coord[:, :, 2, 1] -= 2**32
    result = mpm_active_grid.run(*inputs[:3], coord, *inputs[4:], 6)
    assert_array_equal(result.count, [6])
    assert_array_equal(result.node_key[0, :3, 1:], coord[0, 0, :3])


def frame(nenv=1):
    mass = np.tile(np.array([2, 1], np.float32), (nenv, 1))
    velocity = np.tile(np.array([[3, 1, -2], [-1, 2, 4]], np.float32), (nenv, 1, 1))
    material = np.zeros(mass.shape, np.int64)
    coord = np.tile(np.array([[2, -1, 0], [0, 0, 0], [2, -1, 0]], np.int64), (nenv, 2, 1, 1))
    weight = np.tile(np.array([.25, .5, .25], np.float32), (nenv, 2, 1))
    return mass, velocity, material, coord, weight, np.ones_like(mass, bool), np.ones_like(weight, bool)


def compare(actual, expected, inputs):
    assert actual._fields == expected._fields
    mass, velocity, _, _, weight, _, _ = inputs
    env, particle, slot = np.nonzero(expected.node_index >= 0)
    node = expected.node_index[env, particle, slot]
    amount = mass[env, particle] * weight[env, particle, slot]
    momentum_terms = np.zeros_like(expected.grid_momentum, dtype=np.float64)
    pic_terms = np.zeros_like(expected.particle_velocity_new, dtype=np.float64)
    np.add.at(momentum_terms, (env, node), abs(amount[:, None] * velocity[env, particle]))
    np.add.at(pic_terms, (env, particle), abs(weight[env, particle, slot, None] * expected.grid_velocity[env, node]))
    terms = {'grid_momentum': momentum_terms, 'particle_velocity_new': pic_terms}
    peak = 0.
    for name, got, want in zip(actual._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype, name
        if want.dtype != np.float32:
            assert_array_equal(got, want, err_msg=name)
            continue
        assert np.isfinite(got).all() and np.isfinite(want).all(), name
        reference = want.astype(np.float64)
        scale = terms.get(name, abs(reference))
        ratio = abs(got - reference) / ((scale + 1) * (16 * np.finfo(np.float32).eps))
        assert np.all(ratio <= 1), (name, ratio.max())
        peak = max(peak, ratio.max(initial=0))
        if name.startswith('grid_'):
            padding = np.arange(want.shape[1]) >= expected.count[:, None]
            assert_array_equal(got[padding], 0, err_msg=name)
        else:
            assert_array_equal(got[(expected.node_index < 0).all(axis=2)], 0, err_msg=name)


@pytest.fixture(params=['nki', pytest.param('compiler', marks=pytest.mark.compiled)])
def check(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.core.mpm_active_grid import kernel as grid

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    calls = []

    def launch(kernel, args):
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        calls.append(kernel)
        if request.param == 'nki':
            return kernel.simulate_batch(*args)
        from tests.support.compiled import compile_trn2, instruction_counts

        folder = tmp_path / str(len(calls))
        folder.mkdir()
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert instruction_counts(folder)['GATHER'] == 3 * kernel.G
        return outputs

    def step(inputs, capacity, previous=None, *, group=1, need=None):
        before = len(calls)
        prior, reference = (None, None) if previous is None else previous
        snapshot = None if prior is None else tuple(field.copy() for field in prior)
        if need is None:
            expected = numpy_ref.run(*inputs, capacity, reference)
        else:
            with pytest.raises(ValueError, match=f'need {need} nodes'):
                numpy_ref.run(*inputs, capacity, reference)
        with patch.object(numpy_ref, 'run', side_effect=AssertionError('NumPy reference called during launch')):
            if need is None:
                actual = grid.run(*inputs, capacity, prior, G=group, launch=launch)
            else:
                with pytest.raises(ValueError, match=f'need {need} nodes'):
                    grid.run(*inputs, capacity, prior, G=group, launch=launch)
        assert len(calls) - before == (len(inputs[0]) + 128 * group - 1) // (128 * group)
        if prior is not None:
            for field, saved in zip(prior, snapshot, strict=True):
                assert_array_equal(field, saved)
        if need is None:
            compare(actual, expected, inputs)
            return actual, expected

    return step


@pytest.mark.simulator
def test_duplicates(check):
    actual, _ = check(frame(), 2)
    assert_array_equal(actual.node_index[0], [[0, 1, 0], [0, 1, 0]])
    assert_array_equal(actual.grid_mass, [[1.5, 1.5]])
    assert_array_equal(actual.grid_momentum[0], [[2.5, 2, 0], [2.5, 2, 0]])


@pytest.mark.simulator
def test_origin_cancellation(check):
    inputs = frame()
    inputs[3].fill(0)
    inputs[0].fill(1)
    inputs[1][:, 1] = -inputs[1][:, 0]
    actual, _ = check(inputs, 1)
    assert_array_equal(actual.count, [1])
    assert_array_equal(actual.grid_mass, [[2.]])
    assert_array_equal(actual.grid_momentum, 0.)
    assert_array_equal(actual.particle_velocity_new, 0.)


@pytest.mark.simulator
def test_key_words(check):
    inputs = frame(7)
    inputs[2][:, 1] = 1 << 50
    inputs[3][:, :, 0, 0] = -(1 << 59)
    inputs[3][:, :, 2, 0] = -(1 << 59) + 1
    inputs[3][:, :, 1, 1] = (1 << 63) - 1
    actual, _ = check(inputs, 6)
    assert_array_equal(actual.count, 6)


@pytest.mark.simulator
def test_disabled_and_nonpositive(check):
    inputs = frame(7)
    inputs[0][0, 0] = -1
    inputs[0][1, 1] = 0
    inputs[5][2, 0] = False
    inputs[1][2, 0] = np.nan
    inputs[4][3, 1, :] = [-1, 0, -0.]
    inputs[6][:, 0, 0] = False
    inputs[4][:, 0, 0] = np.nan
    actual, _ = check(inputs, 5)
    assert_array_equal(actual.node_index[4, 0], [-1, 0, 1])


@pytest.mark.simulator
def test_move_reorder_and_shrink(check):
    inputs = frame(7)
    inputs[2][:, 1] = 1
    previous = check(inputs, 5)
    inputs[3][:, 0] = inputs[3][:, 0, [1, 0, 1]]
    inputs[3][:, 1, :, 2] += 1
    inputs[1][:] *= -2
    moved = check(inputs, 4, previous)
    assert_array_equal(moved[0].revoked[0], [False, False, True, True, False])
    inputs[5][:, 0] = False
    shrunk, _ = check(inputs, 2, moved)
    assert_array_equal(shrunk.revoked[0], [True, True, False, False])


@pytest.mark.simulator
@pytest.mark.parametrize('empty', ['mask', 'particles', 'slots'])
def test_empty_and_return(check, empty):
    inputs = frame()
    previous = check(inputs, 4)
    if empty == 'mask':
        inputs[6].fill(False)
    elif empty == 'particles':
        inputs = tuple(field[:, :0] for field in inputs)
    else:
        inputs = tuple(field[:, :, :0] if pos in (3, 4, 6) else field for pos, field in enumerate(inputs))
    blank = check(inputs, 4 if empty == 'mask' else 0, previous)
    assert_array_equal(blank[0].revoked, [[True, True, False, False]])
    check(frame(), 3, blank)


@pytest.mark.simulator
@pytest.mark.parametrize('capacity', [0, 3])
def test_overflow_retry(check, capacity):
    inputs = frame(7)
    previous = check(inputs, 2)
    inputs[2][-1, 1] = 9
    inputs[6][:-1] = False
    check(inputs, capacity, previous, need=4)
    check(inputs, 4, previous)


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2])
def test_tail_and_random_weights(check, group):
    inputs = frame(129)
    rng = np.random.default_rng(130)
    inputs[0][:] = rng.uniform(.1, 4., inputs[0].shape)
    inputs[1][:] = rng.normal(size=inputs[1].shape)
    inputs[2][:, 1] = np.arange(129) % 2
    inputs[3][:, :, :, 2] = np.arange(129)[:, None, None]
    inputs[4][:] = rng.uniform(.01, 1., inputs[4].shape)
    inputs[6][:] = rng.random(inputs[6].shape) > .25
    inputs[6][-1] = True
    inputs[3][-1, 1, 2, 0] = -15
    result, _ = check(inputs, 5, group=group)
    assert_array_equal(result.node_key[-1, 2], [0, -15, -1, 128])


def _subnormal_frame(nenv=7):
    """Both particles reach node (0, 0, 0) through a weight 2**-130 only: a node mass of 3 * 2**-130 kg, below the
    smallest normal float32."""
    inputs = frame(nenv)
    inputs[4][:, :, 1] = 2.**-130
    return inputs


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``): velocity 0.
    Its momentum over its mass was finite on the host and inf on the device, whose reciprocal of the mass overflows;
    test_subnormal_node_mass checks the device (2026-12-28)."""
    result = numpy_ref.run(*_subnormal_frame(), 2)
    assert_array_equal(result.grid_mass[:, 1], np.float32(3 * 2.**-130))
    assert_array_equal(result.grid_velocity[:, 1], 0)
    assert np.isfinite(result.particle_velocity_new).all()


@pytest.mark.simulator
def test_subnormal_node_mass(check):
    """The kernel empties the same node; before the rule its velocity was inf, and NaN where the momentum is 0."""
    actual, _ = check(_subnormal_frame(), 2)
    assert_array_equal(actual.grid_mass[:, 1], np.float32(3 * 2.**-130))
    assert_array_equal(actual.grid_velocity[:, 1], 0)
