"""Independent scalar checks of the local PIC/FLIP energy balance.

The kernel cases check all physical transfer outputs, including padded environments, at both levels.
"""

from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.core.mpm_adaptive_transfer.reference import Transfer, mpm_adaptive_transfer


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, nenv=1):
    def batch(values, kind=dtype):
        return np.repeat(np.asarray(values, dtype=kind)[None], nenv, axis=0)

    before = batch([[1, -2, 3], [3, -1, 2], [5, 0, 1], [7, 1, 0]])
    before[:, :, 1] += (np.arange(nenv) % 7)[:, None]
    after = before + batch([[0, 2, -1], [1, -2, 3], [-3, 1, 0], [4, 0, -2]])
    after[:, 3, 2] += np.arange(nenv, dtype=dtype) / 128
    return dict(position=batch([[0, 0, 0], [1.5, 0, 0], [3, 0, 0]]), mass=batch([2, 4, 1]),
                velocity=batch([[1, -1, 2], [-2, 1, 3], [4, 1, -2]]),
                node_index=batch([[0, 1, 2, 3], [3, 1, 1, 0], [3, 2, 1, 0]], np.int32),
                weight=batch([[1, 1, 1, 1], [2, 1, 3, 2], [1, 0, 0, 0]]) / 8,
                particle_valid=np.ones((nenv, 3), bool), neighbor_valid=np.ones((nenv, 3, 4), bool),
                fixed=np.zeros((nenv, 3), bool), grid_mass=batch([1, 2, 4, 8]),
                grid_velocity_before=before, grid_velocity_after=after,
                dt=(np.arange(nenv, dtype=dtype) + 1) / 256, flip_min=0., flip_max=1.)


def _kinetic(mass, velocity):
    squared_speed = 0.
    for component in velocity:
        squared_speed += float(component) * float(component)
    return .5 * float(mass) * squared_speed


def _reference(data):
    mass = data['mass']
    expected = {name: np.zeros(mass.shape) for name in ('variance', 'flip_ratio', 'kinetic_delta')}
    for name in ('flip_delta', 'pic_velocity', 'flip_velocity'):
        expected[name] = np.zeros(data['velocity'].shape)
    expected['updated'] = np.zeros(mass.shape, bool)
    for name in ('position', 'velocity'):
        expected[name] = data[name].astype(float)
    for key in np.ndindex(mass.shape):
        env, particle = key
        if not data['particle_valid'][key] or data['fixed'][key] or mass[key] <= 0:
            continue
        support = []
        for slot, node in enumerate(data['node_index'][key]):
            weight = float(data['weight'][env, particle, slot])
            if data['neighbor_valid'][env, particle, slot] and weight > 0 and data['grid_mass'][env, node] > 0:
                support.append((node, weight))
        total = sum(weight for node, weight in support)
        if total <= np.finfo(mass.dtype).tiny:
            continue
        expected['updated'][key] = True
        power = coherent = 0.
        for axis in range(3):
            mean = pic = 0.
            for node, weight in support:
                after = float(data['grid_velocity_after'][env, node, axis])
                change = after - float(data['grid_velocity_before'][env, node, axis])
                mean += weight * change
                pic += weight * after
                power += weight * change * change
            mean /= total
            coherent += mean * mean
            expected['flip_delta'][key][axis] = mean
            expected['pic_velocity'][key][axis] = pic / total
            expected['flip_velocity'][key][axis] = float(data['velocity'][key][axis]) + mean
        power /= total
        expected['variance'][key] = power - coherent
        lower, upper = (float(np.broadcast_to(data[name], mass.shape)[key]) for name in ('flip_min', 'flip_max'))
        ratio = min(upper, max(lower, coherent / power if power > np.finfo(mass.dtype).tiny else 1.))
        expected['flip_ratio'][key] = ratio
        step = float(np.broadcast_to(data['dt'], (len(mass),))[env])
        for axis in range(3):
            new = (1 - ratio) * expected['pic_velocity'][key][axis] + ratio * expected['flip_velocity'][key][axis]
            expected['velocity'][key][axis] = new
            expected['position'][key][axis] += step * new
        initial = _kinetic(mass[key], data['velocity'][key])
        final = _kinetic(mass[key], expected['velocity'][key])
        expected['kinetic_delta'][key] = final - initial
    return expected


def _check(data):
    expected = _reference(data)
    snapshot = {name: value.copy() for name, value in data.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = mpm_adaptive_transfer(**data)
    for name, original in snapshot.items():
        assert data[name].tobytes() == original.tobytes()
    inactive = ~expected['updated']
    peak = 0.
    for name, target in expected.items():
        actual = getattr(result, name)
        assert actual.shape == target.shape
        assert actual.dtype == (bool if name == 'updated' else data['velocity'].dtype)
        if name in ('position', 'velocity'):
            assert actual[inactive].tobytes() == data[name][inactive].tobytes()
        if actual.dtype != np.float32:
            np.testing.assert_array_equal(actual, target)
            continue
        np.testing.assert_array_equal(actual[inactive], target[inactive])
        scale = abs(target)
        if name == 'kinetic_delta':
            scale = data['mass'] * (np.sum(expected['velocity'] ** 2, axis=-1)
                                    + np.sum(data['velocity'].astype(float) ** 2, axis=-1)) / 2
        error = abs(actual[~inactive] - target[~inactive]) / ((scale[~inactive] + 1) * 16 * np.finfo(np.float32).eps)
        assert np.all(error <= 1), name
        peak = max(peak, error.max(initial=0))
    return result


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_local_jumps(dtype, nenv):
    result = _check(_case(dtype, nenv))
    assert np.all((result.flip_ratio[:, :2] > 0) & (result.flip_ratio[:, :2] < 1))
    assert np.all(result.flip_ratio[:, 2] == 1)


@pytest.mark.parametrize('change', [[0, 0, 0], [2, -1, 4]])
def test_constant(dtype, change):
    data = _case(dtype)
    data['grid_velocity_before'][:] = [2, 3, -4]
    data['grid_velocity_after'][:] = data['grid_velocity_before'] + np.asarray(change, dtype=dtype)
    data.update(flip_max=.75, dt=.5)
    result = _check(data)
    np.testing.assert_array_equal(result.variance, 0)
    np.testing.assert_array_equal(result.flip_ratio, .75)


def test_linear_field(dtype):
    data = _case(dtype)
    data['position'][0, 0, 0] = 1.5
    data['weight'][0, 1] = [.25, .25, .5, 0]
    data['grid_velocity_after'][:] = [[-1, 2, 3], [0, 4, 2], [1, 6, 1], [2, 8, 0]]
    result = _check(data)
    np.testing.assert_array_equal(result.pic_velocity[0], [[.5, 5, 1.5], [.5, 5, 1.5], [2, 8, 0]])


@pytest.mark.parametrize(('lower', 'upper'), [(0, 0), (1, 1), (.25, .75), (0, 1)])
def test_cancelling_changes(dtype, lower, upper):
    data = _case(dtype)
    data.update(flip_min=lower, flip_max=upper)
    data['grid_velocity_after'][:] = data['grid_velocity_before'] + np.array([[2, 0, 1], [-2, 0, -1]] * 2, dtype)
    result = _check(data)
    np.testing.assert_array_equal(result.flip_ratio[0, [0, 2]], [lower, upper])
    if lower == upper:
        np.testing.assert_array_equal(result.velocity, result.flip_velocity if lower else result.pic_velocity)


def test_truncated_boundary(dtype):
    data = _case(dtype)
    data['neighbor_valid'][0, :, 1] = False
    data['node_index'][0, 1, 1] = -1
    data['grid_mass'][0, 2] = 0
    data['grid_velocity_after'][0, 2] = np.nan
    data['grid_velocity_before'][0, 2] = np.inf
    data['weight'][0, 1, 2] = 4 / 8
    data.update(flip_min=np.array([[.5, .25, 0]], dtype), flip_max=np.array([[1, .5, .75]], dtype))
    result = _check(data)
    np.testing.assert_array_equal(result.pic_velocity[0, 0], [6, .5, 0])


@pytest.mark.parametrize('reason', ['mask', 'weight', 'node_mass', 'particle', 'no_slots'])
def test_no_support(dtype, reason):
    data = _case(dtype)
    if reason == 'mask':
        data['neighbor_valid'][:] = False
        data['node_index'][:] = -1
    elif reason == 'weight':
        data['weight'][:] = 0
    elif reason == 'node_mass':
        data['grid_mass'][:] = [0, -1, 0, 0]
    elif reason == 'particle':
        data['particle_valid'][0, 0] = False
        data['mass'][0, 1] = 0
        data['fixed'][0, 2] = True
    else:
        for name in ('neighbor_valid', 'node_index', 'weight'):
            data[name] = data[name][..., :0]
    data['position'][0, 1] = [-0., np.nan, 0]
    data['velocity'][0, 0] = [np.nan, -0., 0]
    data['flip_min'] = .5
    assert not _check(data).updated.any()


def test_subnormal_weight_total():
    """A particle whose only positive weight is 2**-130, below the smallest normal float32, has no support
    (``mpm_grid_update.static.held`` of its weight total): it keeps its state with zero diagnostics, as a particle of
    no weight. The kernel multiplied by the reciprocal of that total, which overflows: a NaN or infinite flip_delta
    where the reference divided (test_transfer mode 'subnormal' checks the device, 2026-12-28). In float64 the same
    weight is normal and supports the particle."""
    for dtype, updated in ((np.float32, False), (np.float64, True)):
        data = _case(dtype)
        data['weight'][0, 2] = [2.**-130, 0, 0, 0]
        result = _check(data)
        assert result.updated[0, 2] == updated and result.updated[0, :2].all()
        assert np.isfinite(result.flip_delta).all()


def test_frame_shift(dtype):
    data = _case(dtype)
    data['grid_velocity_after'][:] = data['grid_velocity_before'] + np.array([[2, 0, 1], [0, 0, 0]] * 2, dtype)
    original = _check(data)
    shift = np.array([4, -2, 1], dtype)
    for name in ('velocity', 'grid_velocity_before', 'grid_velocity_after'):
        data[name] += shift
    moved = _check(data)
    for name in ('variance', 'flip_delta', 'flip_ratio'):
        np.testing.assert_array_equal(getattr(moved, name), getattr(original, name))
    for name in ('pic_velocity', 'flip_velocity', 'velocity'):
        np.testing.assert_array_equal(getattr(moved, name), getattr(original, name) + shift)
    work = data['mass'] * ((original.velocity - (data['velocity'] - shift)) @ shift)
    np.testing.assert_array_equal(moved.kinetic_delta, original.kinetic_delta + work)


def test_stop_and_retain(dtype):
    data = _case(dtype)
    data['grid_velocity_after'][:] = 0
    data['flip_max'] = 0
    data['fixed'][0, 1] = True
    data['neighbor_valid'][0, 2] = False
    data['node_index'][0, 1:] = -1
    result = _check(data)
    np.testing.assert_array_equal(result.updated, [[True, False, False]])
    np.testing.assert_array_equal(result.kinetic_delta, [[-6, 0, 0]])
    np.testing.assert_array_equal(result.position, data['position'])


@pytest.mark.parametrize(('lower', 'upper'), [(-.5, 1), (.75, .5), (0, 2), (0, np.nan)])
def test_invalid_bounds(dtype, lower, upper):
    data = _case(dtype)
    data.update(flip_min=lower, flip_max=upper)
    with pytest.raises(ValueError, match='flip_min'):
        mpm_adaptive_transfer(**data)


def _kernel_case(nenv):
    def batch(values, dtype=np.float32):
        return np.repeat(np.array([values], dtype=dtype), nenv, axis=0)

    env = np.arange(nenv, dtype=np.int32)
    before = batch([[1, 2, 0], [2, -1, 1], [0, 2, -2], [3, 0, 1]])
    after = before + batch([[1, 0, 0], [-1, 0, 0], [2, 1, 0], [0, -1, 3]])
    after[:, 3, 1] += env.astype(np.float32) / 256
    nodes = batch([[0, 1, 2], [2, 3, 3], [3, 0, 1], [1, 2, 0], [0, 2, 1]], np.int32)
    nodes[:, 2, 1] = env % 4
    return dict(position=batch([[.95, 1, 0], [1, 0, 2], [1, 2, 3], [-0., 0, 1], [1, 0, 3]]),
                mass=batch([2, 1, 3, 4, 1]), velocity=batch([[2, 1, 3], [1, -2, 0], [0, 0, 2], [-0., 1, 0], [2, 1, 0]]),
                node_index=nodes, weight=batch([[1, 1, 2], [.3, .5, .1], [1, 2, 3], [2, 0, 1], [1, 1, 1]]),
                particle_valid=batch([1, 1, 1, 1, 0], bool), neighbor_valid=np.ones_like(nodes, bool),
                fixed=batch([0, 0, 0, 1, 0], bool), grid_mass=batch([1, 2, 3, 4]),
                grid_velocity_before=before, grid_velocity_after=after, dt=(env % 3 + 1).astype(np.float32) / 8,
                flip_min=batch([0, .1, .25, 0, 0]), flip_max=batch([1, .9, .75, 1, 1]))


def _compare(result, expected, inputs, rows):
    peak = 0.
    for name, physical, reference in zip(Transfer._fields, result, expected, strict=True):
        target = reference[rows]
        assert physical.shape == (128, len(rows) // 128, target.shape[1], 1 if target.ndim == 2 else 3)
        actual = physical.reshape(target.shape)
        if name == 'updated':
            np.testing.assert_array_equal(actual, target.astype(np.int32), strict=True)
            continue
        assert actual.dtype == target.dtype == np.float32
        if name in ('position', 'velocity'):
            protected = ~expected.updated[rows]
            assert actual[protected].tobytes() == inputs[name][rows][protected].tobytes()
        else:
            assert not actual[~expected.updated[rows]].any()
        scale = np.abs(target.astype(np.float64)) + 1
        if name == 'kinetic_delta':
            old = inputs['velocity'][rows].astype(np.float64)
            new = expected.velocity[rows].astype(np.float64)
            scale = 1 + .5 * np.abs(inputs['mass'][rows].astype(np.float64)) * np.sum(old**2 + new**2, axis=2)
        error = np.abs(actual.astype(np.float64) - target) / (16 * np.finfo(np.float32).eps * scale)
        assert np.all(error <= 1), (name, error.max())
        peak = max(peak, error.max())


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only
    from neuron_sim.mpm.core.mpm_adaptive_transfer.kernel import build

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2, instruction_counts

    kernel = build(nnode=4, nparticle=5, nneighbor=3)
    assert kernel.writes == Transfer._fields
    assert 0 < kernel.sbuf_peak <= CAPACITY
    assert kernel.instructions['DMA'] == 23
    launches = count()

    def check(inputs):
        expected = mpm_adaptive_transfer(**inputs)
        nenv = len(inputs['mass'])
        data = SimpleNamespace(nenv=nenv, **inputs)
        chunks = []
        for batch, args in enumerate(kernel.batches(data)):
            if request.param == 'nki':
                with simulator_only(), np.errstate(all='raise'):
                    result = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / str(next(launches))
                folder.mkdir()
                neff, result = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                instruction_counts(folder)
            rows = batch * 128 + np.arange(128)
            rows[rows >= nenv] = 0
            _compare(result, expected, inputs, rows)
            chunks.append([value.reshape(128, *ref.shape[1:]) for value, ref in zip(result, expected, strict=True)])
        return Transfer(*(np.concatenate(parts)[:nenv] for parts in zip(*chunks, strict=True)))

    return check


@pytest.mark.simulator
@pytest.mark.parametrize('mode', ['constant', 'unchanged', 'jump', 'lower', 'upper', 'cancel', 'missing', 'masked',
                                  'massless', 'zero_dt', 'single', 'negative', 'pic', 'flip', 'subnormal'])
def test_transfer(run, mode):
    inputs = _kernel_case(1 if mode in ('constant', 'unchanged') else 7)
    before, after = inputs['grid_velocity_before'], inputs['grid_velocity_after']
    if mode == 'constant':
        before[:] = [1, 2, 3]
        after[:] = [2, 0, 4]
    elif mode == 'unchanged':
        after[:] = before
    elif mode == 'jump':
        after[:, 2] = [-9, 4, 6]
    elif mode == 'lower':
        inputs['flip_min'][:, 0] = .8
    elif mode == 'upper':
        inputs['flip_max'][:, 0] = .2
    elif mode == 'cancel':
        inputs['weight'][:, 0, 2] = 0
        inputs['flip_min'][:, 0] = .125
    elif mode == 'missing':
        inputs['grid_mass'][::2] = 0
        inputs['neighbor_valid'][1::2] = False
        inputs['flip_min'][:] = np.nan
    elif mode == 'masked':
        inputs['mass'][:, :2] = [0, -1]
        inputs['node_index'][:, [0, 1, 3, 4]] = -1
        inputs['neighbor_valid'][:, 2, 0] = False
        inputs['weight'][:, 2, 1] = -1
        inputs['node_index'][:, 2, :2] = [999, -1]
        inputs['grid_mass'][:, 3] = -1
        before[:, 3] = np.nan
        after[:, 3] = np.inf
    elif mode == 'massless':
        inputs['grid_mass'][:, 2] = 0
        before[:, 2] = np.inf
        after[:, 2] = np.nan
    elif mode == 'zero_dt':
        inputs['dt'].fill(0)
    elif mode == 'single':
        inputs['weight'][:, :, 1:] = 0
        inputs['node_index'][:, :, 1:] = -1
    elif mode == 'negative':
        inputs['weight'][:, :, 0] = -2
        inputs['node_index'][:, :, 0] = 999
    elif mode in ('pic', 'flip'):
        inputs['flip_min'][:] = inputs['flip_max'][:] = float(mode == 'flip')
    elif mode == 'subnormal':
        # particle 0's only positive weight is 2**-130, below the smallest normal float32: no support
        inputs['weight'][:, 0] = [2.**-130, 0, 0]
    result = run(inputs)
    if mode == 'subnormal':
        assert not result.updated[:, 0].any() and result.updated[:, 1:3].all()
    if mode in ('unchanged', 'constant'):
        assert abs(result.variance[0, 0]) <= 16 * np.finfo(np.float32).eps
        assert abs(result.flip_ratio[0, 0] - 1) <= 16 * np.finfo(np.float32).eps * 2
    if mode in ('lower', 'upper', 'cancel'):
        assert result.flip_ratio[0, 0] == np.float32({'lower': .8, 'upper': .2, 'cancel': .125}[mode])
    if mode == 'missing':
        assert not result.updated.any()


@pytest.mark.simulator
def test_snapshots(run):
    inputs = _kernel_case(7)
    first = run(inputs)
    before, after = inputs['grid_velocity_before'], inputs['grid_velocity_after']
    inputs.update(grid_velocity_before=after, grid_velocity_after=before)
    reverse = run(inputs)
    np.testing.assert_array_equal(reverse.flip_delta, -first.flip_delta)
    np.testing.assert_array_equal(reverse.flip_ratio, first.flip_ratio)
    assert not np.array_equal(reverse.pic_velocity, first.pic_velocity)
    after[-1, 0, 0] += 3
    changed = run(inputs)
    assert changed.flip_ratio[-1, 0] != reverse.flip_ratio[-1, 0]
    np.testing.assert_array_equal(changed.pic_velocity, reverse.pic_velocity)


@pytest.mark.simulator
def test_cross_cell(run):
    inputs = _kernel_case(129)
    first = run(inputs)
    assert inputs['position'][-1, 0, 0] < 1 < first.position[-1, 0, 0]
    inputs.update(position=first.position, velocity=first.velocity)
    inputs['node_index'][-1, 0] = [1, 2, 3]
    inputs['fixed'][-1, 3] = False
    inputs['particle_valid'][-1, 4] = True
    inputs['neighbor_valid'][-1, 1, 0] = False
    second = run(inputs)
    assert second.updated[-1].all()
    assert second.flip_ratio[-1, 0] != first.flip_ratio[-1, 0]
    np.testing.assert_array_equal(second.flip_ratio[:-1], first.flip_ratio[:-1])
