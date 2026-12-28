"""Independent all-pairs, one-particle-at-a-time adaptive SPH checks.

Compare each adaptive support field with the float32 NumPy reference.

Simulate the compiled trn2 program on each physical batch.
"""

import math
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.sph.core.sph_adaptive_support.reference import (_adaptive_support, _minimum_image,
                                                                sph_adaptive_support)
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def scene(dtype, coords, *, mass=1, initial=1, lower=0.25, upper=2, eta=1.5, steps=3):
    pos = np.asarray(coords, dtype=dtype).reshape(1, -1, 3)
    shape = pos.shape[:2]
    return dict(pos=pos, mass=np.broadcast_to(np.asarray(mass, dtype), shape).copy(), valid=np.ones(shape, bool),
                smoothing_length=np.asarray(initial, dtype), h_min=np.asarray(lower, dtype),
                h_max=np.asarray(upper, dtype), eta=dtype(eta), iterations=steps)


def scalar(pos, mass, valid, smoothing_length, h_min, h_max, eta, iterations):
    pos, mass = pos.astype(float), mass.astype(float)
    radius, lower, upper = (np.broadcast_to(value, mass.shape).astype(float)
                            for value in (smoothing_length, h_min, h_max))
    density = np.zeros_like(mass)
    omega = np.ones_like(mass)
    candidate = np.zeros((*mass.shape, mass.shape[1]), bool)
    neighbor = np.zeros_like(candidate)
    near = 0
    for env, flags in enumerate(valid):
        ids = [idx for idx, flag in enumerate(flags) if flag and 0 < mass[env, idx] < math.inf]
        for target in ids:
            row = env, target
            length = max(lower[row], min(upper[row], radius[row]))
            for step in range(iterations + 1):
                total = moment = 0.
                for source in ids:
                    slot = env, target, source
                    distance2 = sum((left - right) ** 2 for left, right in zip(pos[row], pos[env, source], strict=True))
                    candidate[slot] = distance2 < upper[row] ** 2
                    neighbor[slot] = distance2 < length ** 2
                    if step == iterations:
                        near += int(abs(distance2 - length ** 2) < 16 * np.finfo(np.float32).eps * (length ** 2 + 1))
                    if neighbor[slot]:
                        fraction = distance2 / (length * length)
                        gap = 1 - fraction
                        term = mass[env, source] * gap * gap
                        total += term * gap
                        moment += term * fraction
                density[row] = (315 / (64 * math.pi)) * total / (length * length * length)
                if step < iterations:
                    trial = float(eta) * np.cbrt(mass[row] / density[row])
                    length = max(lower[row], min(upper[row], trial))
            radius[row] = length
            if lower[row] < length < upper[row] and moment:
                omega[row] = 2 * moment / total
    return dict(smoothing_length=radius, density=density, omega=omega,
                candidate_valid=candidate, neighbor_valid=neighbor), near


def reference_check(case):
    expected, near = scalar(**case)
    with np.errstate(all='raise'):
        result = sph_adaptive_support(**case)
    dtype = case['pos'].dtype
    if dtype == np.float32:
        assert 100 * near <= expected['neighbor_valid'].size
    for name, target in expected.items():
        actual = result[name]
        assert actual.shape == target.shape
        assert actual.dtype == (bool if target.dtype == bool else dtype)
        if target.dtype == bool or dtype == np.float64:
            np.testing.assert_array_equal(actual, target)
        else:
            fixed = (target == 0) | ~np.isfinite(target)
            if name == 'omega':
                fixed |= target == 1
            if name == 'smoothing_length':
                fixed |= (target == case['h_min']) | (target == case['h_max']) | (expected['density'] == 0)
            np.testing.assert_array_equal(actual[fixed], target[fixed])
            error = abs(actual[~fixed].astype(float) - target[~fixed])
            bound = 16 * np.finfo(np.float32).eps * (abs(target[~fixed]) + 1)
            ratio = np.max(error / bound, initial=0.)
            assert ratio <= 1
    return result


@pytest.mark.parametrize('steps', [0, 1, 2, 5])
def test_lattice(dtype, steps):
    coords = np.indices((3, 3, 3)).reshape(3, -1).T * 0.5
    result = reference_check(scene(dtype, coords, initial=0.9, steps=steps))
    if steps:
        assert result['smoothing_length'][0, 13] < result['smoothing_length'][0, 0]


@pytest.mark.parametrize('initial,eta,entering', [(0.5, 1.6, True), (1, 1, False)])
def test_crossing(dtype, initial, eta, entering):
    case = scene(dtype, [[0, 0, 0], [0.8, 0, 0]], initial=initial, eta=eta)
    for steps in range(4):
        result = reference_check(dict(case, iterations=steps))
        assert result['candidate_valid'].all()
        assert result['neighbor_valid'][0, 0, 1] == (entering if steps >= 2 else not entering)


def test_directed_derivative(dtype):
    case = scene(dtype, [[0, 0, 0], [0, 0, 0.5]], initial=[1, 0.375], mass=[1, 64], steps=0)
    result = reference_check(case)
    np.testing.assert_array_equal(result['neighbor_valid'][0], [[True, True], [False, True]])
    assert result['omega'][0, 0] == dtype(1 + Fraction(-3 * 28 + 54, 3 * 28))
    assert result['omega'][0, 1] == 1


def test_transition(dtype):
    coords = [[coord, 0, 0] for coord in (-0.2, -0.1, 0, 0.1, 0.6, 1.25, 2.5)]
    case = scene(dtype, coords, mass=[1, 2, 1, 3, 2, 1, 1], initial=0.75, steps=4)
    result = reference_check(case)
    assert result['smoothing_length'][0, 2] < 0.75 < result['smoothing_length'][0, -1]
    assert np.any(result['omega'] != 1)


def test_both_bounds(dtype):
    case = scene(dtype, [[0, 0, 0], [0.125, 0, 0], [0.375, 0, 0]], mass=[1, 32, 2],
                 initial=[3, -1, 1], lower=[0.5, 0.75, 1], upper=[1, 0.875, 1])
    result = reference_check(case)
    np.testing.assert_array_equal(result['smoothing_length'], [[0.5, 0.875, 1]])
    np.testing.assert_array_equal(result['omega'], 1)
    assert result['neighbor_valid'].all()


def test_isolated_and_coincident(dtype):
    case = scene(dtype, [[0, 0, 0], [0, 0, 0], [8, 0, 0]], initial=0.5, steps=6)
    result = reference_check(case)
    np.testing.assert_array_equal(result['omega'], 1)
    assert result['smoothing_length'][0, 2] == 2
    assert result['density'][0, 2] == dtype(315 / (512 * math.pi))


def test_zero_mass_and_padding(dtype):
    case = scene(dtype, [[0, 0, 0], [0, 0, 0], [np.nan, 0, 0]], mass=[1, 0, np.nan], initial=[1, 4, np.nan])
    case['valid'][0, 2] = False
    result = reference_check(case)
    assert result['candidate_valid'].sum() == 1
    np.testing.assert_array_equal(result['smoothing_length'][0, 1:], [4, np.nan])


@pytest.mark.parametrize('count', [0, 3])
def test_reference_empty(dtype, count):
    result = reference_check(scene(dtype, np.zeros((count, 3)), mass=0))
    assert not result['neighbor_valid'].any()
    np.testing.assert_array_equal(result['density'], 0)


def test_open_support(dtype):
    coords = [[0, 0, 0], [1, 0, 0]] + [[idx / 16, 0.25, 0] for idx in range(1, 15)]
    result = reference_check(scene(dtype, coords, initial=[1, 3] + [1] * 14, upper=[2, 1] + [2] * 14, steps=0))
    assert result['candidate_valid'][0, 0, 1] and not result['neighbor_valid'][0, 0, 1]
    assert not result['candidate_valid'][0, 1, 0]


@pytest.mark.parametrize('nenv', [7, 129])
def test_environment_isolation(dtype, nenv):
    rng = np.random.default_rng(24)
    shape = (nenv, 6)
    case = dict(pos=rng.uniform(-1, 1, (*shape, 3)).astype(dtype), mass=rng.uniform(0.5, 2, shape).astype(dtype),
                valid=rng.random(shape) > 0.2, smoothing_length=rng.uniform(0.5, 1.25, shape).astype(dtype),
                h_min=dtype(0.25), h_max=rng.uniform(1.5, 2, (nenv, 1)).astype(dtype), eta=dtype(1.4), iterations=4)
    reference_check(case)


@pytest.mark.parametrize('change', [dict(h_min=0), dict(h_max=np.inf), dict(h_min=3), dict(eta=0),
                                    dict(iterations=-1), dict(iterations=1.5)])
def test_reference_invalid_parameters(change):
    case = scene(np.float64, [[0, 0, 0]])
    with pytest.raises(ValueError):
        sph_adaptive_support(**(case | change))


def test_periodic_minimum_image(dtype):
    """Two particles 0.03 apart across the periodic x face match the same pair inside the box."""
    box = ((1., 1., 1.), (True, False, False))
    across = scene(dtype, [[.01, .5, .5], [.98, .5, .5]], initial=.25, lower=.0625, upper=.25)
    inside = scene(dtype, [[.515, .5, .5], [.485, .5, .5]], initial=.25, lower=.0625, upper=.25)
    wrapped = _adaptive_support(**across, box=box)
    shifted = _adaptive_support(**inside)
    assert wrapped['candidate_valid'][0, 0, 1] and wrapped['candidate_valid'][0, 1, 0]
    np.testing.assert_array_equal(wrapped['candidate_valid'], shifted['candidate_valid'])
    np.testing.assert_array_equal(wrapped['neighbor_valid'], shifted['neighbor_valid'])
    tolerance = dict(rtol=1e-4) if dtype == np.float32 else dict(rtol=1e-10)
    for name in ('smoothing_length', 'density', 'omega'):
        np.testing.assert_allclose(wrapped[name], shifted[name], err_msg=name, **tolerance)
    plain = sph_adaptive_support(**across)
    assert not plain['candidate_valid'][0, 0, 1]
    assert plain['density'][0, 0] < wrapped['density'][0, 0]
    # A position two boxes away (not wrapped) gives the same pairs.
    pos = across['pos'].copy()
    pos[0, 0, 0] += 2
    moved = _adaptive_support(**dict(across, pos=pos), box=box)
    np.testing.assert_array_equal(moved['candidate_valid'], wrapped['candidate_valid'])
    np.testing.assert_allclose(moved['density'], wrapped['density'], **tolerance)


def test_periodic_box_invalid():
    case = scene(np.float64, [[0, 0, 0]])
    with pytest.raises(ValueError, match='box_size'):
        _adaptive_support(**case, box=((1., 0., 1.), (True, False, False)))


CASES = ('enter', 'leave', 'one_update', 'directed', 'transition', 'bounds', 'isolated', 'coincident',
         'invalid', 'disabled', 'lattice', 'initial_clip', 'wide', 'boundary', 'mixed7', 'mixed129')


def inputs(name):
    pair = [[0, 0, 0], [0, 0, .8]]
    if name in ('enter', 'one_update'):
        return scene(np.float32, pair, initial=.5, eta=1.6, steps=1 if name == 'one_update' else 3)
    if name == 'leave':
        return scene(np.float32, pair, eta=1.)
    if name == 'directed':
        return scene(np.float32, [[0, 0, 0], [0, .5, 0]], mass=[1, 64], initial=[1, .375], steps=0)
    if name == 'transition':
        return scene(np.float32, [[coord, 0, 0] for coord in (-.2, -.1, 0, .1, .6, 1.25, 2.5)],
                     mass=[1, 2, 1, 3, 2, 1, 1], initial=.75, steps=4)
    if name in ('bounds', 'initial_clip'):
        return scene(np.float32, [[0, 0, 0], [.125, 0, 0], [.375, 0, 0]], mass=[1, 32, 2],
                     initial=[3, -1, 1], lower=[.5, .75, 1], upper=[1, .875, 1],
                     steps=0 if name == 'initial_clip' else 3)
    if name == 'isolated':
        return scene(np.float32, [[0, 0, 0]], initial=.5, steps=6)
    if name == 'coincident':
        return scene(np.float32, [[0, 0, 0], [0, 0, 0], [8, 0, 0]], initial=.5, steps=2)
    if name in ('invalid', 'disabled'):
        case = scene(np.float32, [[0, 0, 0]] + [[np.nan, 0, 0]] * 5, mass=[1, 0, -1, np.nan, np.inf, 3],
                     initial=[.8, 4, -1, np.nan, 5, 9], steps=2)
        case['valid'][0, -1] = False
        if name == 'disabled':
            case['valid'][:] = False
        return case
    if name == 'lattice':
        return scene(np.float32, np.indices((2, 2, 2)).reshape(3, -1).T * .5, initial=.9, steps=2)
    if name == 'wide':
        return scene(np.float32, [[0, 0, 0], [200, 0, 0]], initial=[.01, 33], lower=.001, upper=100, steps=2)
    if name == 'boundary':
        coords = [[0, 0, 0], [1, 0, 0]] + [[idx / 16, .25, 0] for idx in range(1, 15)]
        return scene(np.float32, coords, initial=[1, 3] + [1] * 14, upper=[2, 1] + [2] * 14, steps=0)
    rng = np.random.default_rng(124)
    shape = (int(name.removeprefix('mixed')), 4)
    return dict(pos=rng.uniform(-1, 1, (*shape, 3)).astype(np.float32),
                mass=rng.uniform(.5, 2, shape).astype(np.float32),
                valid=rng.random(shape) > .2, smoothing_length=rng.uniform(.5, 1.25, shape).astype(np.float32),
                h_min=np.float32(.25), h_max=rng.uniform(1.5, 2, (shape[0], 1)).astype(np.float32),
                eta=np.float32(1.4), iterations=3)


def check(case, actual):
    expected = sph_adaptive_support(**case)
    assert actual.keys() == expected.keys()
    limit = 16 * np.finfo(np.float32).eps
    active = expected['density'] > 0
    pos = np.where(active[..., None], case['pos'], 0.)
    delta = pos[:, :, None] - pos[:, None, :]
    if case.get('box') is not None:
        delta = _minimum_image(delta, case['box'])
    distance = np.sum(delta ** 2, axis=-1)
    for key, radius in [('candidate_valid', case['h_max']), ('neighbor_valid', expected['smoothing_length'])]:
        square = np.broadcast_to(radius, active.shape)[..., None] ** 2
        near = (abs(distance - square) < limit * (square + 1)) & active[:, :, None] & active[:, None, :]
        assert 100 * near.sum() <= near.size
        np.testing.assert_array_equal(actual[key], expected[key], strict=True)
    for key in ('smoothing_length', 'density', 'omega'):
        result, target = actual[key], expected[key]
        assert result.shape == target.shape and result.dtype == target.dtype == np.float32
        fixed = ~active | ~np.isfinite(target) | (target == 0)
        if key == 'smoothing_length':
            fixed |= (target == case['h_min']) | (target == case['h_max'])
        if key == 'omega':
            fixed |= target == 1
        np.testing.assert_array_equal(result[fixed], target[fixed])
        reference = target[~fixed].astype(float)
        error = abs(result[~fixed] - reference)
        ratio = np.max(error / (limit * (abs(reference) + 1)), initial=0.)
        assert ratio <= 1, key


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
def test_support(name):
    from neuron_sim.sph.core.sph_adaptive_support import kernel

    case = inputs(name)
    check(case, kernel.run(**case))


PERIODIC = ('across', 'unwrapped', 'tie', 'mixed7', 'mixed129')


def periodic(name):
    """Periodic cases (``box``): pairs across the faces, positions boxes away from the box, an offset of half a
    box, and random particles spread over four boxes on the periodic x and z axes."""
    box = ((1., 2., 1.), (True, False, True))
    if name in ('across', 'unwrapped'):
        coords = [[.01, .5, .5], [.98, .5, .5], [.5, 1., .03], [.5, 1., .99]]
        if name == 'unwrapped':
            coords = [[.01 + 3, .5, .5], [.98 - 2, .5, .5], [.5, 1., .03 - 5], [.5, 1., .99 + 1]]
        return scene(np.float32, coords, initial=.25, lower=.0625, upper=.25) | dict(box=box)
    if name == 'tie':
        # x offset of exactly half the box: no image moves, as round(0.5) is 0 in the reference
        return scene(np.float32, [[.25, 0, 0], [.75, 0, 0]], initial=.25, lower=.0625, upper=.75) | dict(
            box=((1., 1., 1.), (True, False, False)))
    rng = np.random.default_rng(1229)
    shape = (int(name.removeprefix('mixed')), 6)
    return dict(pos=rng.uniform(-1.5, 2.5, (*shape, 3)).astype(np.float32),
                mass=rng.uniform(.5, 2, shape).astype(np.float32), valid=rng.random(shape) > .2,
                smoothing_length=rng.uniform(.25, .5, shape).astype(np.float32), h_min=np.float32(.125),
                h_max=rng.uniform(.375, .4375, (shape[0], 1)).astype(np.float32), eta=np.float32(1.4),
                iterations=3, box=box)


@pytest.mark.simulator
@pytest.mark.parametrize('name', PERIODIC)
def test_periodic_support(name):
    """``box``: the kernel's minimum images give the reference's pairs and lengths."""
    from neuron_sim.sph.core.sph_adaptive_support import kernel

    case = periodic(name)
    actual = kernel.run(**case)
    check(case, actual)
    plain = sph_adaptive_support(**{key: value for key, value in case.items() if key != 'box'})
    if name != 'tie':
        assert not np.array_equal(actual['candidate_valid'], plain['candidate_valid'])


@pytest.mark.simulator
def test_periodic_box_refused_by_the_kernel():
    from neuron_sim.sph.core.sph_adaptive_support import kernel

    with pytest.raises(ValueError, match='box_size'):
        kernel.run(**periodic('across') | dict(box=((1., 0., 1.), (True, False, False))))


@pytest.mark.simulator
def test_grouped_tail(monkeypatch):
    from neuron_sim.sph.core.sph_adaptive_support import kernel

    calls = []
    simulate = kernel.nki.simulate

    def record(function):
        calls.append(function)
        return simulate(function)

    monkeypatch.setattr(kernel.nki, 'simulate', record)
    case = inputs('mixed257')
    check(case, kernel.run(**case, G=2))
    assert len(calls) == 2


@pytest.mark.simulator
@pytest.mark.parametrize('shape', [(0, 2), (7, 0)])
def test_kernel_empty(shape):
    from neuron_sim.sph.core.sph_adaptive_support import kernel

    case = dict(pos=np.empty((*shape, 3), np.float32), mass=np.empty(shape, np.float32), valid=np.empty(shape, bool),
                smoothing_length=1., h_min=.1, h_max=2., eta=1.5, iterations=2)
    check(case, kernel.run(**case))


@pytest.mark.simulator
@pytest.mark.parametrize('change', [dict(h_min=0), dict(h_max=np.inf), dict(h_min=3), dict(eta=0),
                                    dict(iterations=-1), dict(iterations=True), dict(iterations=1.5)])
def test_kernel_invalid_parameters(change):
    from neuron_sim.sph.core.sph_adaptive_support import kernel

    with pytest.raises(ValueError):
        kernel.run(**(inputs('enter') | change))


@pytest.fixture
def compiler(monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    module = compiled.fresh()
    return module


@pytest.mark.compiled
@pytest.mark.parametrize('name', CASES)
def test_compiled(name, tmp_path, compiler):
    from nki import _config

    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.sph.core.sph_adaptive_support.kernel import build

    case = inputs(name)
    envs, count = case['mass'].shape
    kernel = build(count=count, iterations=case['iterations'])
    data = SimpleNamespace(nenv=envs, **case)
    for field in ('smoothing_length', 'h_min', 'h_max'):
        setattr(data, field, np.broadcast_to(case[field], (envs, count)))
    data.eta = np.broadcast_to(case['eta'], (envs,))
    chunks = {key: [] for key in kernel.writes}
    for start, args in zip(range(0, envs, 128), kernel.batches(data), strict=True):
        folder = tmp_path / str(start)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
        assert report['instructions']['DMA'] == kernel.instructions['DMA']
        for key, output in zip(kernel.writes, outputs, strict=True):
            mask = key.endswith('_valid')
            assert output.shape == (128, 1, count, count if mask else 1)
            assert output.dtype == (np.int32 if mask else np.float32)
            chunk = output[:envs - start, 0]
            if mask:
                assert ((chunk == 0) | (chunk == 1)).all()
                chunk = chunk.astype(bool)
            else:
                chunk = chunk[..., 0]
            chunks[key].append(chunk)
    check(case, {key: np.concatenate(parts) for key, parts in chunks.items()})
