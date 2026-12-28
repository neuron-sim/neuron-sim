"""Independent source-by-particle budgets and closed forms for distributed SPH exchange.

Both physically executed paths against the float32 reference step.
"""

from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.sph.boundary.sph_volume_sources.reference import sph_volume_sources
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def case(request):
    dtype = request.param
    return dict(pos=np.array([[[0, 0, 0], [1, 0, 0], [2, 0, 0]]], dtype),
                mass=np.array([[2, 3, 1]], dtype), vel=np.array([[[1, -2, 0], [2, 3, -1], [0, 2, 1]]], dtype),
                temperature=np.array([[10, 4, 8]], dtype), heat_capacity=np.array([[4, 3, 5]], dtype),
                valid=np.ones((1, 3), bool), source_pos=np.zeros((1, 4, 3), dtype),
                source_valid=np.ones((1, 4), bool), mass_rate=np.array([[2, 4, -3, -9]], dtype),
                source_vel=np.array([[[3, 0, 1], [-1, 4, 2], [7, 6, 5], [0, 3, 2]]], dtype),
                source_temperature=np.array([[2, 14, 9, 3]], dtype),
                source_specific_heat=np.array([[3, 1, 2, 1]], dtype), smoothing_length=1., dt=.5, min_mass=.5)


def reference(pos, vel, mass, temperature, heat_capacity, valid, source_pos, mass_rate, source_vel,
              source_temperature, source_specific_heat, source_valid, smoothing_length, dt, min_mass):
    radius = np.broadcast_to(smoothing_length, mass_rate.shape)
    reserve = np.broadcast_to(min_mass, mass.shape)
    requested = np.where(source_valid, mass_rate, 0) * np.broadcast_to(dt, (len(pos),))[:, None]
    weight = np.zeros((*mass_rate.shape, mass.shape[1]))
    for env, src in zip(*np.nonzero(source_valid), strict=True):
        row = weight[env, src]
        for particle in np.flatnonzero(valid[env]):
            distance = np.linalg.norm(pos[env, particle] - source_pos[env, src])
            row[particle] = max(0., 1 - (distance / radius[env, src])**2)**3
        if row.sum():
            row /= row.sum()
    flow = requested[:, :, None] * weight
    for env, particle in np.ndindex(mass.shape):
        column = flow[env, :, particle]
        sinks = column < 0
        need = -column[sinks].sum()
        limit = max(0., mass[env, particle] - reserve[env, particle])
        if need > limit:
            column[sinks] = column[sinks] / need * limit

    gain = flow.clip(min=0)
    loss = flow.clip(max=0)
    specific = heat_capacity / mass
    added = gain * source_specific_heat[:, :, None]
    removed = loss * specific[:, None, :]
    impulse = gain[..., None] * source_vel[:, :, None] + loss[..., None] * vel[:, None]
    energy = added * source_temperature[:, :, None] + removed * temperature[:, None]
    final_mass = mass + flow.sum(axis=1)
    capacity = heat_capacity + (added + removed).sum(axis=1)
    final_vel = (mass[..., None] * vel + impulse.sum(axis=1)) / final_mass[..., None]
    final_temp = (heat_capacity * temperature + energy.sum(axis=1)) / capacity
    applied = flow.sum(axis=2)
    expected = dict(weight=weight, transfer=flow, requested_mass=requested, applied_mass=applied,
                    unmet_mass=requested - applied, momentum=impulse.sum(axis=2), heat=energy.sum(axis=2),
                    mass=final_mass, heat_capacity=capacity, vel=final_vel, temperature=final_temp)
    scales = dict(unmet_mass=abs(requested) + abs(applied), momentum=abs(impulse).sum(axis=2),
                  heat=abs(energy).sum(axis=2))
    return expected, scales


def check(case):
    dtype = case['pos'].dtype
    inputs = {key: np.asarray(value, float) if np.asarray(value).dtype.kind == 'f' else value
              for key, value in case.items()}
    expected, scales = reference(**inputs)
    with np.errstate(all='raise'):
        result = sph_volume_sources(**case)
    ratios = {}

    def compare(name, actual, target, scale):
        ratio = abs(actual - target) / (16 * np.finfo(dtype).eps * (scale + 1))
        ratios[name] = float(np.max(ratio, initial=0))
        assert ratios[name] <= 1, (name, ratios[name])

    for name, target in expected.items():
        actual = result[name]
        assert actual.dtype == dtype and actual.shape == target.shape
        compare(name, actual.astype(float), target, scales.get(name, abs(target)))
    for name in ('weight', 'transfer'):
        assert np.array_equal(result[name] == 0, expected[name] == 0)
    for name in ('mass', 'vel', 'temperature', 'heat_capacity'):
        static = ~(expected['transfer'] != 0).any(axis=1)
        assert result[name][static].tobytes() == case[name][static].tobytes()

    def totals(state):
        return (state['mass'], state['mass'][..., None] * state['vel'], state['heat_capacity'] * state['temperature'])

    actual = {key: value.astype(float) for key, value in result.items()}
    for name, old, new, target in zip(('applied_mass', 'momentum', 'heat'), totals(inputs), totals(actual),
                                      totals(expected), strict=True):
        residual = new.sum(axis=1) - old.sum(axis=1) - actual[name].sum(axis=1)
        scale = (abs(old) + abs(target)).sum(axis=1) + abs(expected[name]).sum(axis=1)
        compare(name + '_balance', residual, 0., scale)
    return result


def test_shared_sinks_and_injections(case):
    result = check(case)
    np.testing.assert_array_equal(result['transfer'][0, :, 0], [1, 2, -.375, -1.125])
    np.testing.assert_array_equal(result['unmet_mass'][0], [0, 0, -1.125, -3.375])
    assert result['mass'][0, 0] == 3.5
    assert result['heat_capacity'][0, 0] == 6
    assert result['temperature'][0, 0] == case['pos'].dtype.type(44 / 6)


def test_joint_limit_below_individual_caps(case):
    case['mass_rate'][0] = [0, 0, -2, -2]
    result = check(case)
    np.testing.assert_array_equal(result['transfer'][0, :, 0], [0, 0, -.75, -.75])
    np.testing.assert_array_equal(result['unmet_mass'][0], [0, 0, -.25, -.25])
    assert result['mass'][0, 0] == .5


def test_reference_one_limited_column(case):
    case['smoothing_length'] = 2.
    case['source_pos'][0, 3, 0] = .5
    case['mass_rate'][0] = [0, 0, -4, -4]
    result = check(case)
    assert result['weight'][0, 2, 2] == 0
    assert result['mass'][0, 0] == .5
    assert result['mass'][0, 1] > .5
    np.testing.assert_array_equal(result['vel'], case['vel'])
    np.testing.assert_array_equal(result['temperature'], case['temperature'])


def test_moving_centers(case):
    for center, recipient in ((0, 0), (2, 2), (5, None), (1, 1)):
        case['source_pos'][..., 0] = center
        result = check(case)
        if recipient is None:
            np.testing.assert_array_equal(result['unmet_mass'], case['mass_rate'] * case['dt'])
        else:
            assert np.all(result['weight'][0, :, recipient] == 1)
        for field in ('mass', 'heat_capacity', 'temperature', 'vel'):
            case[field] = result[field]


@pytest.mark.parametrize('envs', [1, 7, 129])
def test_matrix(case, envs):
    rng = np.random.default_rng(3309)
    dtype = case['pos'].dtype
    for name, value in case.items():
        if isinstance(value, np.ndarray):
            shape = (envs, *value.shape[1:])
            if value.dtype == bool:
                case[name] = rng.random(shape) > .14
            elif 'pos' in name or 'vel' in name:
                case[name] = rng.uniform(-.5, .5, shape).astype(dtype)
            else:
                case[name] = rng.uniform(.75, 3., shape).astype(dtype)
    case['mass_rate'] *= np.array([2, 3, -5, -4], dtype)
    case['dt'] = rng.uniform(.1, 1., envs).astype(dtype)
    case['smoothing_length'] = rng.uniform(.65, 1.5, (envs, 4)).astype(dtype)
    case['min_mass'] = rng.uniform(.3, .6, (envs, 3)).astype(dtype)
    result = check(case)
    assert np.all(result['mass'] >= case['min_mass'])


@pytest.mark.parametrize('field', ['dt', 'valid', 'source_valid', 'mass_rate'])
def test_no_exchange(case, field):
    case[field] = np.zeros_like(case[field])
    result = check(case)
    assert not result['transfer'].any()


def test_drain_and_padding(case):
    case['min_mass'] = 0.
    case['source_valid'][0, :2] = False
    case['source_pos'][0, :2] = np.nan
    case['source_vel'][:] = np.nan
    case['source_specific_heat'][:] = np.nan
    case['valid'][0, 1] = False
    case['pos'][0, 1] = np.nan
    case['mass'][0, 2] = -1
    case['pos'][0, 2] = 0
    with np.errstate(all='raise'):
        result = sph_volume_sources(**case)
    np.testing.assert_array_equal(result['mass'], [[0, 3, -1]])
    np.testing.assert_array_equal(result['heat_capacity'], [[0, 3, 5]])
    np.testing.assert_array_equal(result['heat'], [[0, 0, -10, -30]])
    np.testing.assert_array_equal(result['vel'], case['vel'])
    np.testing.assert_array_equal(result['temperature'], case['temperature'])


@pytest.mark.parametrize('axis', ['particle', 'source'])
def test_empty_slots(case, axis):
    fields = ('pos', 'mass', 'vel', 'temperature', 'heat_capacity', 'valid')
    for name, value in case.items():
        if isinstance(value, np.ndarray) and (name in fields) == (axis == 'particle'):
            case[name] = value[:, :0]
    check(case)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path, monkeypatch):
    batches = count()
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        compiler = compiled.fresh()

    def launch(kernel, case):
        expected = sph_volume_sources(**case)
        data = SimpleNamespace(nenv=len(case['pos']), **case)
        results = {name: [] for name in kernel.writes}
        for args in kernel.batches(data):
            if request.param == 'nki':
                outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / f'batch-{next(batches)}'
                folder.mkdir()
                neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
                assert neff and Path(neff).stat().st_size > 0
            for name, output in zip(kernel.writes, outputs, strict=True):
                assert output.dtype == np.float32 and output.shape[:2] == (128, kernel.G)
                results[name].append(output.reshape(128 * kernel.G, *expected[name].shape[1:]))
        actual = {name: np.concatenate(parts)[:data.nenv] for name, parts in results.items()}
        _check(actual, expected, case)
        return actual

    return launch


def _check(actual, expected, case):
    assert actual.keys() == expected.keys()
    flow = expected['transfer'].astype(np.float64)
    env, source, particle = np.nonzero(flow)
    amount = flow[env, source, particle]
    velocity = np.where((amount > 0)[:, None], case['source_vel'][env, source], case['vel'][env, particle])
    thermal = np.where(amount > 0, case['source_temperature'][env, source], case['temperature'][env, particle])
    specific = np.where(amount > 0, case['source_specific_heat'][env, source],
                        case['heat_capacity'][env, particle] / case['mass'][env, particle])
    scales = {'momentum': np.zeros_like(expected['momentum'], np.float64),
              'heat': np.zeros_like(expected['heat'], np.float64),
              'unmet_mass': abs(expected['requested_mass'].astype(np.float64)) + abs(expected['applied_mass'])}
    np.add.at(scales['momentum'], (env, source), abs(amount[:, None] * velocity))
    np.add.at(scales['heat'], (env, source), abs(amount * specific * thermal))
    for name, target in expected.items():
        value = actual[name]
        assert target.dtype == value.dtype == np.float32 and target.shape == value.shape
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        scale = scales.get(name, abs(target.astype(np.float64)))
        error = abs(value.astype(np.float64)[finite] - target[finite])
        ratio = error / (16 * np.finfo(np.float32).eps * (scale[finite] + 1))
        worst = ratio.max(initial=0.)
        assert worst <= 1, (name, worst)
    for name in ('mass', 'heat_capacity', 'vel', 'temperature'):
        idle = ~(flow > 0).any(axis=1) if name in ('vel', 'temperature') else ~(flow != 0).any(axis=1)
        assert actual[name][idle].tobytes() == case[name][idle].tobytes(), name
    for name in ('weight', 'transfer'):
        np.testing.assert_array_equal(actual[name] == 0, expected[name] == 0)


def _case(envs=1):
    def rows(values):
        return np.broadcast_to(np.asarray(values, np.float32), (envs, *np.shape(values))).copy()

    return dict(pos=rows([[0, 0, 0], [1, 0, 0], [2, 0, 0]]), mass=rows([2, 3, 1]),
                vel=rows([[1, -2, 0], [2, 3, -1], [0, 2, 1]]), temperature=rows([10, 4, 8]),
                heat_capacity=rows([4, 3, 5]), valid=np.ones((envs, 3), bool),
                source_pos=np.zeros((envs, 4, 3), np.float32), source_valid=np.ones((envs, 4), bool),
                mass_rate=rows([2, 4, -3, -9]), source_vel=rows([[3, 0, 1], [-1, 4, 2], [7, 6, 5], [0, 3, 2]]),
                source_temperature=rows([2, 14, 9, 3]), source_specific_heat=rows([3, 1, 2, 1]),
                smoothing_length=rows([1, 1, 1, 1]), dt=rows(.5), min_mass=rows([.5, .5, .5]))


@pytest.mark.simulator
def test_shared_donors(execute):
    from neuron_sim.sph.boundary.sph_volume_sources import kernel as device

    result = execute(device.build(count=3, sources=4), _case())
    np.testing.assert_array_equal(result['transfer'][0, :, 0], [1, 2, -.375, -1.125])
    np.testing.assert_array_equal(result['unmet_mass'][0], [0, 0, -1.125, -3.375])
    np.testing.assert_array_equal(result['heat'][0], [6, 28, -7.5, -22.5])
    assert result['mass'][0, 0] == 3.5 and result['heat_capacity'][0, 0] == 6


@pytest.mark.simulator
def test_empty_neighborhood(execute):
    from neuron_sim.sph.boundary.sph_volume_sources import kernel as device

    case = _case(7)
    case['source_pos'][:, :, 1] = 1
    result = execute(device.build(count=3, sources=4), case)
    np.testing.assert_array_equal(result['unmet_mass'], case['mass_rate'] * case['dt'][:, None])
    np.testing.assert_array_equal(result['transfer'], 0)


@pytest.mark.simulator
def test_kernel_one_limited_column(execute):
    from neuron_sim.sph.boundary.sph_volume_sources import kernel as device

    case = _case()
    case['smoothing_length'][:] = 2
    case['source_pos'][0, 3, 0] = .5
    case['mass_rate'][:] = [0, 0, -4, -4]
    result = execute(device.build(count=3, sources=4), case)
    assert result['mass'][0, 0] == .5 < result['mass'][0, 1]
    assert result['weight'][0, 2, 2] == 0


@pytest.mark.simulator
def test_drain_masked_payloads(execute):
    from neuron_sim.sph.boundary.sph_volume_sources import kernel as device

    case = _case(7)
    case['min_mass'][:] = 0
    case['source_valid'][:, :2] = False
    case['mass_rate'][:, :2] = np.nan
    case['source_pos'][:, :2] = np.nan
    case['source_vel'][:] = case['source_specific_heat'][:] = np.nan
    case['pos'][:, 1:] = 0
    case['vel'][:, 1, 2] = np.inf
    case['valid'][:, 2] = False
    case['mass'][:, 2] = np.nan
    result = execute(device.build(count=3, sources=4), case)
    np.testing.assert_array_equal(result['mass'][:, 0], 0)
    np.testing.assert_array_equal(result['heat_capacity'][:, 0], 0)


@pytest.mark.simulator
def test_moving_requests(execute):
    from neuron_sim.sph.boundary.sph_volume_sources import kernel as device

    case = _case()
    kernel = device.build(count=3, sources=4)
    first = execute(kernel, case)
    for name in ('mass', 'heat_capacity', 'vel', 'temperature'):
        case[name] = first[name]
    case['source_pos'][0, :, 0] = [1, 2, 1, 2]
    case['mass_rate'][0] = [-1, 2, 3, 0]
    second = execute(kernel, case)
    np.testing.assert_array_equal(second['transfer'][0, :, 1], [-.5, 0, 1.5, 0])
    np.testing.assert_array_equal(second['mass'][0], [3.5, 4, 2])


@pytest.mark.simulator
@pytest.mark.parametrize('envs', [7, 129])
def test_dynamic_batch(execute, envs):
    from neuron_sim.sph.boundary.sph_volume_sources import kernel as device

    case = _case(envs)
    rng = np.random.default_rng(133)
    for name, field in case.items():
        if field.dtype == bool:
            field[:] = rng.random(field.shape) > .1
        elif 'pos' in name or 'vel' in name:
            field[:] = rng.uniform(-.5, .5, field.shape)
        else:
            field[:] = rng.uniform(.75, 3, field.shape)
    case['smoothing_length'][:] = rng.uniform(.65, 1.5, (envs, 4))
    case['min_mass'][:] = rng.uniform(.3, .6, (envs, 3))
    case['dt'][:] = rng.uniform(.1, 1, envs)
    case['dt'][0] = 0
    case['mass_rate'] *= np.array([2, 3, -5, -4], np.float32)
    result = execute(device.build(count=3, sources=4), case)
    assert np.any(result['transfer'][-1]) and not np.any(result['transfer'][0])


@pytest.mark.simulator
def test_nki_array_interface():
    from neuron_sim.sph.boundary.sph_volume_sources import kernel as device

    case = _case(7)
    case.update(smoothing_length=1., min_mass=.5, dt=.5)
    _check(device.run(**case, G=2), sph_volume_sources(**case), case)


BOX = ((3., 2., 2.), (True, False, True))


def _periodic(envs=1):
    """Sources near the periodic x and z faces of ``BOX``, two of them a box or more outside it, and a particle
    outside the box: each source reaches particles across a face only through their nearest images."""
    case = _case(envs)
    case['pos'][:, 2] = [-1., 0, 4.]
    case['source_pos'][:] = [[2.9, 0, 0], [-.25, 0, .1], [6.5, 0, 1.9], [1, 0, -4.]]
    case['smoothing_length'][:] = [1.25, 1.25, 1., .75]
    case['box'] = BOX
    return case


@pytest.mark.simulator
def test_periodic_sources(execute):
    """``box``: the kernel's source-particle minimum images give the reference's weights and transfers."""
    from neuron_sim.sph.boundary.sph_volume_sources import kernel as device

    case = _periodic(7)
    result = execute(device.build(count=3, sources=4, box=BOX), case)
    plain = sph_volume_sources(**{key: value for key, value in case.items() if key != 'box'})
    assert not np.array_equal(result['weight'] > 0, plain['weight'] > 0)
    assert (result['weight'][0, 0] > 0).sum() == 3


@pytest.mark.simulator
def test_periodic_array_interface():
    from neuron_sim.sph.boundary.sph_volume_sources import kernel as device

    case = _periodic(129)
    rng = np.random.default_rng(1229)
    case['pos'][:] = rng.uniform(-3, 6, case['pos'].shape)
    case['source_pos'][:] = rng.uniform(-3, 6, case['source_pos'].shape)
    case['source_valid'][:] = rng.random(case['source_valid'].shape) > .1
    _check(device.run(**case, G=2), sph_volume_sources(**case), case)
    with pytest.raises(ValueError, match='box_size'):
        device.run(**case | dict(box=((3., 2., 2.), (True, False))))


@pytest.mark.simulator
def test_single_source_grouped(execute):
    from neuron_sim.sph.boundary.sph_volume_sources import kernel as device

    case = _case(7)
    for name in ('source_pos', 'source_valid', 'source_vel', 'source_temperature', 'source_specific_heat',
                 'mass_rate', 'smoothing_length'):
        case[name] = case[name][:, :1]
    case['source_pos'][:, 0, 0] = np.arange(7) / 3
    case['mass_rate'][:, 0] = np.arange(7) - 3
    case['smoothing_length'][:] = 1.5
    result = execute(device.build(count=3, sources=1, G=2), case)
    assert result['heat'][0, 0] < 0 < result['heat'][-1, 0]


@pytest.mark.simulator
@pytest.mark.parametrize('empty', ['source', 'particle'])
def test_nki_empty_axis(empty):
    from neuron_sim.sph.boundary.sph_volume_sources import kernel as device

    case = _case()
    for name, array in case.items():
        if array.ndim > 1 and array.shape[1] == (4 if empty == 'source' else 3):
            case[name] = array[:, :0]
    _check(device.run(**case), sph_volume_sources(**case), case)
