"""Scalar calorimetry and independent particle ledgers for the combined heat boundary step.

Compare every resident boundary output with the float32 reference step.
"""

from itertools import count
from math import fsum
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.thermal.mpm_combined_heat_boundary.reference import CombinedHeatBoundary, run
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], kind), count, axis=0)

    return dict(mass=batch([2, 1, 2, 1, 1, 0]), material=batch([0, 0, 1, 1, 0, -1], int),
                enthalpy=batch([8, 12, 6, 5, 4, -7]), valid=np.ones((count, 6), bool),
                node_index=batch([[0, 0, 1], [0, 1, 8], [0, 1, -1], [1, 1, 1], [-1]*3, [-1]*3], int),
                weight=batch([[1, 1, 2], [2, 0, 1], [1, 1, -1], [1, 2, 1], [0]*3, [1]*3]),
                neighbor_valid=batch([[1]*3, [1, 1, 0], [1]*3, [1]*3, [1]*3, [1]*3], bool),
                specific_heat=batch([2, 1]), solidus=batch([4, 2]), liquidus=batch([8, 2]),
                latent_heat=batch([8, 4]), heat=np.zeros((count, 3, 2, 4), dtype),
                fixed=np.zeros((count, 3, 2, 3), bool), fixed_temperature=np.full((count, 3, 2, 3), np.nan, dtype))


def _state(energy, mass, props):
    specific, low, high, latent = props
    per_mass = energy / mass
    if per_mass <= specific * low:
        return per_mass / specific, 0.
    if per_mass >= specific * high + latent:
        return (per_mass - latent) / specific, 1.
    ratio = (per_mass - specific * low) / (specific * high + latent - specific * low)
    return low * (1 - ratio) + high * ratio, ratio


def _goal(target, mass, props, free):
    specific, low, high, latent = props
    sensible = mass * specific * target
    if target == low == high:
        return sorted([sensible, free, sensible + mass * latent])[1]
    if target <= low:
        return sensible
    if target >= high:
        return sensible + mass * latent
    return sensible + mass * latent * (target - low) / (high - low)


def _ledger(case):
    data = {key: value.astype(float) if value.dtype.kind == 'f' else value for key, value in case.items()}
    mass = data['mass']
    grid = data['heat'].shape[:-1]
    fields = ('grid_mass', 'grid_enthalpy', 'grid_temperature', 'source_heat', 'fixed_heat',
              'boundary_heat', 'grid_enthalpy_new', 'grid_temperature_new')
    book = {name: np.zeros(grid) for name in fields}
    book.update(conflict=np.zeros(grid, bool), env_conflict=np.zeros(len(mass), bool),
                slot_heat=np.zeros_like(data['weight']), particle_enthalpy=data['enthalpy'].copy(),
                particle_temperature=np.zeros_like(mass), liquid_fraction=np.zeros_like(mass))
    for row in range(len(mass)):
        props = list(zip(*(data[key][row] for key in ('specific_heat', 'solidus', 'liquidus', 'latent_heat')),
                         strict=True))
        support = {}
        for particle, amount in enumerate(mass[row]):
            kind = data['material'][row, particle]
            if not data['valid'][row, particle] or amount <= 0 or props[kind][0] <= 0:
                continue
            weights = data['weight'][row, particle]
            slots = [slot for slot, value in enumerate(weights)
                     if value > 0 and data['neighbor_valid'][row, particle, slot]]
            for slot in slots:
                key = row, data['node_index'][row, particle, slot], kind
                share = weights[slot] / fsum(weights[slots])
                support.setdefault(key, []).append((particle, slot, share))

        goals = {}
        for key, members in support.items():
            targets = set(data['fixed_temperature'][key][data['fixed'][key]])
            book['conflict'][key] = len(targets) > 1
            if targets:
                goals[key] = min(targets)
            book['grid_mass'][key] = fsum(mass[row, part] * share for part, _, share in members)
            book['grid_enthalpy'][key] = fsum(data['enthalpy'][row, part] * share for part, _, share in members)
            book['source_heat'][key] = fsum(data['heat'][key])

        rejected = book['conflict'][row].any()
        book['env_conflict'][row] = rejected
        for key, members in support.items():
            amount = book['grid_mass'][key]
            start = book['grid_enthalpy'][key]
            material = props[key[-1]]
            book['grid_temperature'][key] = _state(start, amount, material)[0]
            supplied = 0 if rejected else book['source_heat'][key]
            end = start + supplied
            if key in goals and not rejected:
                end = _goal(goals[key], amount, material, end)
                book['fixed_heat'][key] = end - start - supplied
            book['grid_enthalpy_new'][key] = end
            book['grid_temperature_new'][key] = _state(end, amount, material)[0]
            book['boundary_heat'][key] = end - start
            for part, slot, share in members:
                increment = (end - start) / amount * mass[row, part] * share
                book['slot_heat'][row, part, slot] = increment
                book['particle_enthalpy'][row, part] += increment
        for part, amount in enumerate(mass[row]):
            kind = data['material'][row, part]
            if data['valid'][row, part] and amount > 0 and props[kind][0] > 0:
                state = _state(book['particle_enthalpy'][row, part], amount, props[kind])
                book['particle_temperature'][row, part], book['liquid_fraction'][row, part] = state
    book['particle_heat'] = book['particle_enthalpy'] - data['enthalpy']
    book['external_heat'] = book['boundary_heat'].sum(axis=(1, 2))
    return book


def _check(case, exact=True):
    before = {key: value.copy() for key, value in case.items()}
    expected = _ledger(case)
    result = run(**case)
    for key in case:
        np.testing.assert_array_equal(case[key], before[key])
    assert set(result._fields) == set(expected)
    ratios = []
    for key, actual in result._asdict().items():
        reference = expected[key]
        assert actual.shape == reference.shape
        assert actual.dtype == (bool if reference.dtype == bool else case['mass'].dtype)
        if exact or reference.dtype == bool:
            np.testing.assert_array_equal(actual, reference, err_msg=key)
            continue
        scale = abs(reference)
        if key == 'fixed_heat':
            scale = abs(expected['grid_enthalpy_new']) + abs(expected['grid_enthalpy']) + abs(expected['source_heat'])
        if key == 'boundary_heat':
            scale = abs(expected['grid_enthalpy_new']) + abs(expected['grid_enthalpy'])
        if key == 'external_heat':
            scale = abs(expected['boundary_heat']).sum(axis=(1, 2))
        if key == 'particle_heat':
            scale = abs(expected['slot_heat']).sum(axis=-1)
        ratio = abs(actual - reference) / (16 * np.finfo(np.float32).eps * (scale + 1))
        assert ratio.max() <= 1, (key, ratio.max())
        ratios.append(ratio.max())
    if not ratios:
        np.testing.assert_array_equal(result.particle_heat.sum(axis=1), result.external_heat)
        np.testing.assert_array_equal((result.grid_enthalpy_new - result.grid_enthalpy).sum(axis=(1, 2)),
                                      result.external_heat)
    unchanged = expected['particle_heat'] == 0
    assert result.particle_enthalpy[unchanged].tobytes() == case['enthalpy'][unchanged].tobytes()
    return result


@pytest.mark.parametrize('sources', [[1, 7, -2, 3], [-4, -7, 3, 0], [3, 1, -1, -3], [0]*4])
def test_source_ledger(dtype, sources):
    case = _case(dtype)
    case['heat'][0, 0, 0] = sources
    case['heat'][0, 1, 1] = sources[::-1]
    result = _check(case)
    assert result.external_heat[0] == 2 * sum(sources)


@pytest.mark.parametrize('target', [-1, 4, 5, 8, 10])
def test_single_compensation(dtype, target):
    case = _case(dtype)
    case['heat'][0, 0, 0] = [4, -1, 2, 1]
    case['fixed'][0, 0, 0] = True
    case['fixed_temperature'][0, 0, 0] = target
    duplicate = _check(case)
    case['fixed'][0, 0, 0, 1:] = False
    single = _check(case)
    for first, second in zip(duplicate, single, strict=True):
        np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize(('supply', 'reaction'), [(-4, 3), (1, 0), (7, -4)])
def test_isothermal_plateau(dtype, supply, reaction):
    case = _case(dtype)
    case['heat'][0, 0, 1, 0] = supply
    case['fixed'][0, 0, 1, 1] = True
    case['fixed_temperature'][0, 0, 1, 1] = 2
    result = _check(case)
    assert result.fixed_heat[0, 0, 1] == reaction


@pytest.mark.parametrize('count', [1, 7, 129])
def test_conflict_is_atomic(dtype, count):
    case = _case(dtype, count)
    case['heat'][:, 1, 0, 0] = np.arange(count) + 1
    case['heat'][:, 0, 1] = [2, 3, -1, 4]
    case['fixed'][:, 0] = True
    case['fixed_temperature'][:, 0, 0] = 6
    case['fixed_temperature'][:, 0, 1] = 3
    case['fixed_temperature'][::4, 0, 1, 2] = np.nextafter(dtype(3), dtype(4))
    result = _check(case)
    np.testing.assert_array_equal(result.particle_enthalpy[::4], case['enthalpy'][::4])
    np.testing.assert_array_equal(result.grid_enthalpy_new[::4], result.grid_enthalpy[::4])
    assert not result.boundary_heat[::4].any()


def test_release_and_empty_nodes(dtype):
    case = _case(dtype)
    case['heat'][:, 2] = np.nan
    case['fixed'][:, 2] = True
    case['fixed_temperature'][:, 2] = [1, 5, 8]
    case['fixed'][:, 0, 0] = True
    case['fixed_temperature'][:, 0, 0] = 6
    case['heat'][:, 0, 0] = [2, 2, -1, 1]
    first = _check(case)
    case['enthalpy'] = first.particle_enthalpy
    case['fixed'].fill(False)
    second = _check(case)
    assert second.fixed_heat.sum() == 0
    assert second.external_heat[0] == 4
    assert second.grid_temperature_new[0, 0, 0] == 6
    case['enthalpy'] = second.particle_enthalpy
    case['heat'][:, 0, 0] *= -1
    third = _check(case)
    assert third.grid_temperature_new[0, 0, 0] < 6


def test_reference_no_requests(dtype):
    case = _case(dtype)
    case['heat'] = case['heat'][..., :0]
    case['valid'][:, 0] = False
    case['specific_heat'][:, 1] = 0
    case['enthalpy'][:, 0] = -0.
    expected = _check(case)
    del case['fixed'], case['fixed_temperature']
    for actual, reference in zip(run(**case), expected, strict=True):
        np.testing.assert_array_equal(actual, reference)


def test_mass_shares_and_reordering(dtype):
    case = _case(dtype)
    case['mass'][0, 1] = 3
    case['heat'][0, 0, 0] = [7, -4, 6, -1]
    case['fixed'][0, 0, 1] = [True, False, True]
    case['fixed_temperature'][0, 0, 1] = [1, 9, 1]
    result = _check(case)
    np.testing.assert_array_equal(result.particle_heat[0, :2], [2, 6])
    for key in ('heat', 'fixed', 'fixed_temperature'):
        case[key] = np.roll(case[key], 1, axis=-1)
    for actual, original in zip(_check(case), result, strict=True):
        np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize(('field', 'value', 'error'), [
    ('material', -1, IndexError), ('node_index', 3, IndexError), ('heat', np.inf, ValueError),
    ('liquidus', 1, ValueError), ('latent_heat', -1, ValueError), ('fixed', True, ValueError),
])
def test_invalid_active_inputs(dtype, field, value, error):
    case = _case(dtype)
    case[field].flat[0] = value
    with pytest.raises(error):
        run(**case)


def test_permuted_batch():
    rng = np.random.default_rng(79)
    case = _case(np.float32, 129)
    case['heat'][:] = rng.uniform(-2, 2, case['heat'].shape)
    case['fixed'][:, 0, 0, ::2] = True
    case['fixed_temperature'][:, 0, 0, ::2] = rng.uniform(4, 8, (129, 1))
    case['fixed_temperature'][::5, 0, 0, 0] = -2
    result = _check(case, exact=False)
    good = ~result.env_conflict
    np.testing.assert_array_equal(result.grid_temperature_new[good, 0, 0], case['fixed_temperature'][good, 0, 0, 0])
    order = rng.permutation(129)
    shuffled = {key: value[order] for key, value in case.items()}
    shuffled['heat'] = shuffled['heat'][..., [1, 3, 2, 0]]
    for key in ('fixed', 'fixed_temperature'):
        shuffled[key] = shuffled[key][..., [2, 0, 1]]
    for actual, original in zip(run(**shuffled), result, strict=True):
        np.testing.assert_array_equal(actual, original[order])


def case(envs=1):
    def batch(values, dtype=np.float32):
        return np.repeat(np.array([values], dtype), envs, axis=0)

    return dict(mass=batch([2, 1, 2, 1, 1, 0]), material=batch([0, 0, 1, 1, 0, -1], np.int32),
                enthalpy=batch([8, 12, 6, 5, 4, -0.]), valid=np.ones((envs, 6), bool),
                node_index=batch([[0, 0, 1], [0, 1, 8], [0, 1, -1], [1, 1, 1], [-1]*3, [-1]*3], np.int32),
                weight=batch([[1, 1, 2], [2, 0, 1], [1, 1, -1], [1, 2, 1], [0]*3, [1]*3]),
                neighbor_valid=batch([[1]*3, [1, 1, 0], [1]*3, [1]*3, [1]*3, [1]*3], bool),
                specific_heat=batch([2, 1]), solidus=batch([4, 2]), liquidus=batch([8, 2]),
                latent_heat=batch([8, 4]), heat=np.zeros((envs, 3, 2, 4), np.float32),
                fixed=np.zeros((envs, 3, 2, 3), bool), fixed_temperature=np.full((envs, 3, 2, 3), np.nan, np.float32))


def compare(actual, expected, inputs):
    assert actual._fields == CombinedHeatBoundary._fields
    scales = {'external_heat': abs(expected.boundary_heat.astype(float)).sum(axis=(1, 2)),
              'particle_heat': abs(expected.slot_heat.astype(float)).sum(axis=-1),
              'fixed_heat': abs(expected.boundary_heat.astype(float)) + abs(expected.source_heat.astype(float)),
              'source_heat': abs(inputs['heat'].astype(float)).sum(axis=-1)}
    scales['source_heat'][expected.grid_mass == 0] = 0
    peak = (0., '', 0)
    for name, value, reference in zip(actual._fields, actual, expected, strict=True):
        assert value.shape == reference.shape and value.dtype == reference.dtype, name
        if reference.dtype == np.bool_:
            np.testing.assert_array_equal(value, reference, err_msg=name)
            continue
        assert value.dtype == np.float32
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(np.isfinite(value), finite, err_msg=name)
        np.testing.assert_array_equal(value[~finite], reference[~finite], err_msg=name)
        scale = scales.get(name, abs(reference.astype(float)))
        ratio = np.zeros(reference.shape)
        ratio[finite] = abs(value[finite].astype(float) - reference[finite]) / (16 * np.finfo(np.float32).eps
                                                                              * (scale[finite] + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, value[worst], reference[worst], ratio[worst])
        peak = max(peak, (float(ratio[worst]), name, int(worst[0])))
    unchanged = expected.particle_heat == 0
    assert actual.particle_enthalpy[unchanged].tobytes() == inputs['enthalpy'][unchanged].tobytes()
    rejected = expected.env_conflict
    for name in ('fixed_heat', 'boundary_heat', 'external_heat', 'slot_heat', 'particle_heat'):
        np.testing.assert_array_equal(getattr(actual, name)[rejected], 0, err_msg=name)
    for name in ('grid_enthalpy', 'grid_temperature'):
        assert getattr(actual, name + '_new')[rejected].tobytes() == getattr(actual, name)[rejected].tobytes()
    endpoints = (expected.liquid_fraction == 0) | (expected.liquid_fraction == 1)
    np.testing.assert_array_equal(actual.liquid_fraction[endpoints], expected.liquid_fraction[endpoints])
    if 'fixed' in inputs:
        pins = inputs['fixed'].any(axis=-1) & (expected.grid_mass > 0) & ~rejected[:, None, None]
        assert actual.grid_temperature_new[pins].tobytes() == expected.grid_temperature_new[pins].tobytes()


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def step(request, tmp_path, monkeypatch):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.thermal.mpm_combined_heat_boundary import kernel

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support.compiled import compile_trn2

    launches = count()
    models = {}

    def advance(inputs, history=None):
        expected = run(**(inputs if history is None else dict(inputs, enthalpy=history)))
        spec, data = kernel.bind(**inputs)
        spec = models.setdefault(spec, spec)
        if request.param == 'nki':
            result, info = _conv.run_segment(spec, data, kernel.BINDING.segment)
            assert info['executed'] == 'simulator' and info['instructions']['GpSimd'] > 0
            actual = kernel.CombinedHeatBoundary(*(getattr(result, name) for name in kernel.BINDING.writes))
        else:
            program = kernel.build(spec)
            batches = []
            for args in program.batches(data):
                folder = tmp_path / str(next(launches))
                folder.mkdir()
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                report = resources(folder)
                assert 0 < report['sbuf_bytes_per_partition'] <= program.sbuf_peak <= _conv.CAPACITY
                assert report['instructions'] == program.instructions
                batches.append(outputs)
            assert len(batches) == (data.nenv + 127) // 128
            fields = []
            for chunks, reference in zip(zip(*batches, strict=True), expected, strict=True):
                values = np.concatenate(chunks).reshape(-1, *reference.shape[1:])
                padding = values[data.nenv:]
                np.testing.assert_array_equal(padding, np.broadcast_to(values[0], padding.shape), strict=True)
                if reference.dtype == np.bool_:
                    assert values.dtype == np.int32 and np.isin(values, [0, 1]).all()
                    values = values.astype(bool)
                fields.append(values[:data.nenv])
            actual = kernel.CombinedHeatBoundary(*fields)
        compare(actual, expected, inputs)
        return actual, expected

    return advance


@pytest.mark.simulator
@pytest.mark.parametrize('direction', [-1, 1])
def test_signed_sources(step, direction):
    inputs = case()
    inputs['heat'][0, 0, 0] = np.array([7, -4, 6, -1]) * direction
    inputs['heat'][0, 1, 1] = np.array([-3, 1, -2, 0]) * direction
    actual, _ = step(inputs)
    assert actual.external_heat[0] == 4 * direction
    np.testing.assert_array_equal(actual.slot_heat[0, 0], [2 * direction, 2 * direction, 0])


@pytest.mark.simulator
def test_duplicate_compensation(step):
    inputs = case(7)
    inputs['heat'][:, 0, 0] = [5, -2, 1, 2]
    inputs['fixed'][:, 0, 0, [0, 2]] = True
    inputs['fixed_temperature'][:, 0, 0, :] = np.arange(3, 10)[:, None]
    actual, expected = step(inputs)
    assert not actual.env_conflict.any()
    with pytest.raises(AssertionError, match='fixed_heat'):
        compare(actual._replace(fixed_heat=-actual.fixed_heat), expected, inputs)


@pytest.mark.simulator
def test_isothermal_projection(step):
    inputs = case(7)
    inputs['fixed'][:, 0, 1, 1] = True
    inputs['fixed_temperature'][:, 0, 1, 1] = 2
    inputs['heat'][:, 0, 1, 0] = [-9, -1, 0, 1, 2, 3, 9]
    actual, _ = step(inputs)
    np.testing.assert_array_equal(actual.grid_enthalpy_new[:, 0, 1], [2, 2, 3, 4, 5, 6, 6])


@pytest.mark.simulator
def test_atomic_conflict(step):
    inputs = case(129)
    inputs['heat'][:, 1, 0, 0] = np.arange(129) + 1
    inputs['heat'][:, 0, 1, :] = [2, 3, -1, 4]
    inputs['fixed'][:, 0, 0, :] = True
    inputs['fixed_temperature'][:, 0, 0, :] = 6
    inputs['fixed'][:, 1, 1, :] = True
    inputs['fixed_temperature'][:, 1, 1, :] = 2
    inputs['fixed_temperature'][1::2, 1, 1, 0] = np.nextafter(np.float32(2), np.float32(3))
    inputs['fixed_temperature'][128, 1, 1, 1] = 4
    actual, expected = step(inputs)
    assert actual.env_conflict.sum() == 65
    partial = actual.boundary_heat.copy()
    partial[actual.env_conflict, 1, 0] = actual.source_heat[actual.env_conflict, 1, 0]
    with pytest.raises(AssertionError, match='boundary_heat'):
        compare(actual._replace(boundary_heat=partial), expected, inputs)


@pytest.mark.simulator
def test_release(step):
    inputs = case()
    inputs['fixed'][0, 0, 0, 0] = True
    inputs['fixed_temperature'][0, 0, 0, 0] = 9
    inputs['heat'][0, 0, 0] = [1, 2, -3, 4]
    first, expected = step(inputs)
    inputs['enthalpy'] = first.particle_enthalpy
    inputs['fixed'].fill(False)
    second, _ = step(inputs, expected.particle_enthalpy)
    assert second.external_heat[0] == 4 and not second.fixed_heat.any()


@pytest.mark.simulator
def test_empty_and_invalid(step):
    inputs = case()
    inputs['heat'][:, 2] = np.nan
    inputs['fixed'][:, 2] = True
    inputs['fixed_temperature'][:, 2] = [1, 2, np.nan]
    inputs['valid'][0, 1] = False
    inputs['material'][0, 1] = -9
    inputs['enthalpy'][0, 1] = np.nan
    inputs['specific_heat'][0, 1] = 0
    inputs['heat'][0, 0, 0, 2] = -2
    step(inputs)


@pytest.mark.simulator
def test_kernel_no_requests(step):
    inputs = case()
    inputs['heat'] = inputs['heat'][..., :0]
    del inputs['fixed'], inputs['fixed_temperature']
    step(inputs)


@pytest.mark.simulator
def test_only_thermostats(step):
    inputs = case(7)
    inputs['heat'] = np.empty((7, 4, 2, 0), np.float32)
    inputs['fixed'] = np.ones((7, 4, 2, 2), bool)
    inputs['fixed_temperature'] = np.full((7, 4, 2, 2), -2., np.float32)
    inputs['node_index'] = np.broadcast_to([3, 3, 1, 2, 0, -1], (7, 6))[..., None]
    inputs['weight'] = np.ones((7, 6, 1), np.float32)
    inputs['neighbor_valid'] = np.ones((7, 6, 1), bool)
    inputs['specific_heat'][:, 0] = np.arange(1, 8)
    inputs['latent_heat'][:, 1] = 0
    inputs['fixed_temperature'][:, 1, 1] = 3
    actual, _ = step(inputs)
    np.testing.assert_array_equal(actual.source_heat, 0)
    np.testing.assert_array_equal(actual.fixed_heat, actual.boundary_heat)


@pytest.mark.simulator
def test_dynamic_mapping(step):
    inputs = case(129)
    rng = np.random.default_rng(179)
    inputs['material'][:] = rng.integers(2, size=inputs['material'].shape)
    inputs['node_index'][:] = rng.integers(3, size=inputs['node_index'].shape)
    inputs['weight'][:] = rng.uniform(.1, 2., inputs['weight'].shape)
    inputs['heat'][:] = rng.uniform(-2, 2, inputs['heat'].shape)
    inputs['fixed'][:, :, :, 1] = rng.random((129, 3, 2)) > .6
    inputs['fixed_temperature'][..., 1] = rng.uniform(-1, 9, (129, 3, 2))
    step(inputs)


def _left_out_matches(result, clean, dropped, skip):
    """Environment 1 matches the clean run; environment 0 matches the run with the left-out particle made invalid,
    except the entries ``skip[name]`` (an index into the environment-0 array) that belong to that particle."""
    for name, value in zip(result._fields, result, strict=True):
        if not isinstance(value, np.ndarray):
            continue
        np.testing.assert_array_equal(value[1], getattr(clean, name)[1], err_msg=name)
        got, expected = value[0].copy(), getattr(dropped, name)[0].copy()
        if name in skip:
            got[skip[name]] = expected[skip[name]] = 0
        np.testing.assert_array_equal(got, expected, err_msg=name)


def _poison(case, field, index, bad):
    """``(poisoned, dropped)``: ``field[index]`` set to ``bad``, and the particle ``index`` made invalid instead."""
    poisoned = case | {field: case[field].copy()}
    poisoned[field][index] = bad
    dropped = case | {'valid': case['valid'].copy()}
    dropped['valid'][index] = False
    return poisoned, dropped


@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_non_finite_enthalpy_leaves_only_its_particle_out(dtype, bad):
    case = _case(dtype, 2)
    case['heat'][:, 0, 0, 0] = 3
    poisoned, dropped = _poison(case, 'enthalpy', (0, 1), bad)
    clean, result, left_out = run(**case), run(**poisoned), run(**dropped)
    _left_out_matches(result, clean, left_out, dict.fromkeys(
        ('particle_enthalpy', 'particle_temperature', 'liquid_fraction'), (1,)))
    np.testing.assert_array_equal(result.particle_enthalpy[0, 1], poisoned['enthalpy'][0, 1])
    assert np.isnan(result.particle_temperature[0, 1]) and np.isnan(result.liquid_fraction[0, 1])
    assert result.particle_heat[0, 0] != 0


def _subnormal_node():
    """Particle 4, of 2**-100 kg at 3 degrees, reaches node 2 through a weight of 2**-30 only: material 0 there holds a
    subnormal mass (2**-130 kg) and a heat source."""
    inputs = case()
    inputs['mass'][0, 4] = 2.**-100
    inputs['node_index'][0, 4] = [2, 1, -1]
    inputs['weight'][0, 4] = [2.**-30, 1, 0]
    inputs['enthalpy'][0, 4] = np.float32(2.**-100 * 2 * 3)
    inputs['heat'][0, 2, 0] = [2.**-140, 0, 0, 0]
    return inputs


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``) and ignores
    its requests. The kernel's capacity and mass reciprocals there overflowed: an infinite grid temperature
    (test_subnormal_node_mass checks the device, 2026-12-28)."""
    result = run(**_subnormal_node())
    assert 0 < result.grid_mass[0, 2, 0] <= np.finfo(np.float32).tiny
    np.testing.assert_array_equal(result.source_heat[0, 2, 0], 0)
    np.testing.assert_array_equal(result.grid_temperature[0, 2, 0], 0)
    for field in result:
        assert np.isfinite(field).all()


@pytest.mark.simulator
def test_subnormal_node_mass(step):
    actual, _ = step(_subnormal_node())
    assert np.isfinite(actual.grid_temperature).all() and np.isfinite(actual.grid_temperature_new).all()


def _subnormal_capacity():
    """Material 1 (2**-120 J/kg/K) on particles 2 and 3 of 2**-10 and 2**-11 kg: its nodes hold normal masses
    (2**-11 and 2**-10 kg) but heat capacities below the smallest normal float32, as do the two particles; node 1
    receives a heat source of 2**-12 J. The latent heat (4 J/kg) keeps their phase spans normal; their enthalpy, 8
    J/kg, is above it (liquid)."""
    inputs = case()
    inputs['mass'][0, 2:4] = [2.**-10, 2.**-11]
    inputs['specific_heat'][0, 1] = 2.**-120
    inputs['enthalpy'][0, 2:4] = [2.**-10 * 8, 2.**-11 * 8]
    inputs['heat'][0, 1, 1] = [2.**-12, 0, 0, 0]
    return inputs


def test_reference_subnormal_capacity():
    """A heat capacity at or below the smallest normal float32, of a node of normal mass or of a particle, has no
    reciprocal (``mpm_phase_enthalpy._phase``, ``mpm_grid_update.static.held``): temperature 0 off the phase interval;
    the heat still reaches the particles. The kernel's reciprocals of those capacities overflowed: infinite
    temperatures (test_subnormal_capacity checks the device, 2026-12-28)."""
    inputs = _subnormal_capacity()
    result = run(**inputs)
    tiny = np.finfo(np.float32).tiny
    assert (result.grid_mass[0, :2, 1] > tiny).all() and (result.grid_mass[0, :2, 1] * 2.**-120 <= tiny).all()
    for field in result:
        assert np.isfinite(field).all()
    np.testing.assert_array_equal(result.grid_temperature[0, :2, 1], 0)
    np.testing.assert_array_equal(result.particle_temperature[0, 2:4], 0)
    assert (result.particle_heat[0, 2:4] > 0).all()
    np.testing.assert_array_equal(result.liquid_fraction[0, 2:4], 1)


@pytest.mark.simulator
def test_subnormal_capacity(step):
    actual, _ = step(_subnormal_capacity())
    np.testing.assert_array_equal(actual.grid_temperature[0, :2, 1], 0)
    np.testing.assert_array_equal(actual.particle_temperature[0, 2:4], 0)
