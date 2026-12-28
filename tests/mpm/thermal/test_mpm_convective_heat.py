"""Closed-form bath relaxation and an independent dense heat ledger for convective heat.

Two-level checks of dynamic sampling, nodal heat accounting and phase history.
"""

import math
from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.thermal.mpm_convective_heat.reference import run
from neuron_sim.mpm.thermal.mpm_convective_heat import reference as numpy_ref


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.fixture
def check(dtype):
    ratios = []

    def compare(actual, expected, terms=None):
        expected = np.asarray(expected, float)
        assert actual.dtype == dtype and actual.shape == expected.shape
        scale = np.abs(expected) if terms is None else np.asarray(terms, float)
        ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + scale))
        assert np.all(ratio <= 1), ratio
        ratios.append(ratio.max())

    yield compare


def _single(dtype):
    return dict(mass=np.array([[2]], dtype), specific_heat=np.array([[3]], dtype),
                enthalpy=np.array([[24]], dtype), valid=np.ones((1, 1), bool),
                node_index=np.zeros((1, 1, 1), np.int32), weight=np.full((1, 1, 1), 7, dtype),
                neighbor_valid=np.ones((1, 1, 1), bool), grid_shape=(1, 1, 1),
                area=dtype(1.5), ambient=dtype(12), convection=dtype(2), dt=dtype(.5))


@pytest.mark.parametrize('bath,step', [(12, .5), (-2, .75), (19, 1000), (1, 400), (15, 1e-8)])
def test_single_relaxation(dtype, check, bath, step):
    case = _single(dtype)
    case.update(ambient=dtype(bath), dt=dtype(step))
    result = run(**case)
    exponent = -float(case['dt']) / 2
    temperature = bath + (4 - bath) * math.exp(exponent)
    heat = 6 * (4 - bath) * math.expm1(exponent)
    check(result.external_heat, [heat])
    check(result.convection_heat, [[heat]])
    check(result.particle_heat, [[heat]])
    check(result.particle_enthalpy, [[6 * temperature]])
    check(result.particle_temperature, [[temperature]])
    assert min(4, bath) <= result.particle_temperature.item() <= max(4, bath)
    if step == 1e-8:
        assert result.external_heat.item() > 0


@pytest.mark.parametrize('field,value', [('area', 0), ('convection', 0), ('dt', 0), ('ambient', 4),
                                         ('weight', -1), ('neighbor_valid', False)])
def test_no_exchange(dtype, field, value):
    case = _single(dtype)
    case[field] = np.full_like(case[field], value)
    if field in ('area', 'weight', 'neighbor_valid'):
        case.update(ambient=np.nan, convection=np.nan)
    if field in ('weight', 'neighbor_valid'):
        case['node_index'].fill(-9)
    result = run(**case)
    for actual in (result.convection_heat, result.boundary_heat, result.slot_heat,
                   result.particle_heat, result.external_heat):
        np.testing.assert_array_equal(actual, 0)
    assert result.particle_enthalpy.tobytes() == case['enthalpy'].tobytes()
    np.testing.assert_array_equal(result.particle_temperature, [[4]])
    np.testing.assert_array_equal(result.grid_enthalpy_new, result.grid_enthalpy)


def test_shared_node_cancellation(dtype, check):
    case = _single(dtype)
    for name in ('mass', 'specific_heat', 'enthalpy', 'valid', 'node_index', 'weight', 'neighbor_valid'):
        case[name] = np.repeat(case[name], 2, axis=1)
    case['enthalpy'][0, 1] = 120
    result = run(**case)
    heat = 48 * (1 - math.exp(-.25))
    check(result.convection_heat, [[heat, -heat]])
    np.testing.assert_array_equal(result.external_heat, 0)
    np.testing.assert_array_equal(result.slot_heat, 0)
    np.testing.assert_array_equal(result.particle_enthalpy, case['enthalpy'])
    np.testing.assert_array_equal(result.particle_temperature, [[4, 20]])


def test_replay_variable_steps(dtype, check):
    case = _single(dtype)
    for step, bath in [(.25, 20), (1.125, 20), (.5, 1), (2, 6)]:
        case.update(dt=dtype(step), ambient=dtype(bath))
        before = case['enthalpy'].item()
        result = run(**case)
        after = 6 * bath + (before - 6 * bath) * math.exp(-step / 2)
        check(result.external_heat, [after - before], [abs(after) + abs(before)])
        check(result.particle_enthalpy, [[after]])
        check(result.particle_temperature, [[after / 6]])
        assert case['enthalpy'].item() == before
        case['enthalpy'] = result.particle_enthalpy


@pytest.mark.parametrize('liquidus,start,bath,initial,final,fraction', [
    (4, 28, 6, 4, 4, .5), (4, 36, 2, 4, 4, .3), (6, 40, 9, 5, 5.75, .875), (6, 56, 1, 6, 5.0625, .53125),
])
def test_latent_interval(dtype, check, liquidus, start, bath, initial, final, fraction):
    case = _single(dtype)
    case['enthalpy'].fill(start)
    case.update(solidus=4, liquidus=liquidus, latent_heat=10, dt=dtype(2 * math.log(2)), ambient=bath)
    result = run(**case)
    heat = 6 * (initial - bath) * math.expm1(-float(case['dt']) / 2)
    check(result.external_heat, [heat])
    check(result.particle_enthalpy, [[start + heat]])
    correction = heat - 3 * (bath - initial)
    check(result.particle_temperature, [[final + correction * (liquidus - 4) / (6 * (liquidus - 4) + 20)]])
    check(result.liquid_fraction, [[fraction + correction / (6 * (liquidus - 4) + 20)]])


def _batch(dtype, count):
    def rows(values, kind=dtype):
        return np.repeat(np.array([values], kind), count, axis=0)

    offsets = np.arange(count, dtype=dtype)[:, None] / 128
    return dict(mass=rows([2, 1, 2]), specific_heat=rows([3, 4, 1]), enthalpy=rows([12, 40, 10]),
                valid=rows([True, True, True], bool), grid_shape=(2, 1, 2),
                node_index=rows([[0, 1, 0, -1], [1, 2, -1, 1], [2, 0, 1, 99]], np.int32),
                weight=rows([[1, 2, 1, 7], [1, 6, 0, 1], [2, 1, 1, -1]]),
                neighbor_valid=rows([[True, True, True, False], [True]*4, [True]*4], bool),
                area=rows([.75, 1.5, 0]), ambient=rows([4, 12, 2, np.nan]) + offsets,
                convection=rows([1, 3, 5, np.nan]) + offsets / 2, dt=(.125 + offsets[:, 0] / 4))


@pytest.mark.parametrize('count', [1, 7, 129])
def test_dense_ledger(dtype, check, count):
    case = _batch(dtype, count)
    snapshot = {name: value.copy() for name, value in case.items() if isinstance(value, np.ndarray)}
    result = run(**case)
    for name, value in snapshot.items():
        np.testing.assert_array_equal(case[name], value)
    matrix = np.array([[.5, .5, 0], [0, .25, .75], [.25, .25, .5]])
    capacity = np.array([6., 4., 2.])
    original = np.array([12., 40., 10.])
    nodal = capacity @ matrix
    energy = original @ matrix
    for env in range(count):
        bath = matrix @ case['ambient'][env, :3].astype(float)
        coefficient = matrix @ case['convection'][env, :3].astype(float)
        bath[2] = coefficient[2] = 0
        decay = np.exp(-case['dt'][env].item() * coefficient * [.75, 1.5, 0] / capacity)
        source = (capacity * bath - original) * (1 - decay)
        boundary = source @ matrix
        delta = boundary / nodal
        received = capacity * (matrix @ delta)
        first, second, third = delta
        slots = [[1.5 * first, 3 * second, 1.5 * first, 0], [.5 * second, 3 * third, 0, .5 * second],
                 [third, .5 * first, .5 * second, 0]]
        check(result.sampled_temperature[env], bath)
        check(result.sampled_convection[env], coefficient)
        check(result.convection_heat[env], source)
        check(result.grid_capacity[env], np.r_[nodal, 0])
        check(result.grid_enthalpy[env], np.r_[energy, 0])
        check(result.boundary_heat[env], np.r_[boundary, 0], np.r_[abs(source) @ matrix, 0])
        check(result.grid_enthalpy_new[env], np.r_[energy + boundary, 0])
        check(result.external_heat[env], source.sum(), abs(source).sum())
        check(result.slot_heat[env], slots)
        check(result.particle_heat[env], received, capacity * (matrix @ abs(delta)))
        check(result.particle_enthalpy[env], original + received)
        check(result.particle_temperature[env], (original + received) / capacity)
        check(result.particle_enthalpy[env].sum() - original.sum().astype(dtype), source.sum(),
              abs(original + received).sum() + original.sum())
        assert result.particle_heat[env, 2] != 0
        np.testing.assert_array_equal(result.slot_heat[env][case['weight'][env] <= 0], 0)
        assert result.slot_heat[env, 0, 3] == 0


@pytest.mark.parametrize('field', ['valid', 'mass', 'specific_heat'])
def test_inactive(dtype, field):
    case = _single(dtype)
    case[field].fill(0)
    case['node_index'].fill(42)
    case.update(area=np.nan, grid_shape=(0, 1, 1))
    result = run(**case)
    assert result.grid_capacity.shape == (1, 0)
    np.testing.assert_array_equal(result.particle_enthalpy, case['enthalpy'])
    for actual in (result.external_heat, result.particle_temperature, result.liquid_fraction, result.slot_heat):
        np.testing.assert_array_equal(actual, 0)


@pytest.mark.parametrize('field,value', [('area', -1), ('convection', -1), ('ambient', np.nan),
                                         ('dt', -1), ('latent_heat', -1), ('solidus', 2)])
def test_invalid_field(dtype, field, value):
    case = _single(dtype)
    case[field] = value
    with pytest.raises(ValueError):
        run(**case)


def test_outside_grid(dtype):
    case = _single(dtype)
    case['node_index'].fill(-1)
    with pytest.raises(IndexError):
        run(**case)


BOUND = 16 * np.finfo(np.float32).eps
GRID = (2, 2, 1)


def case(nenv=1):
    particles = (nenv, 4)
    slots = (*particles, 3)
    return dict(mass=np.full(particles, 2, np.float32), specific_heat=np.full(particles, 2, np.float32),
                enthalpy=np.full(particles, 8, np.float32), valid=np.ones(particles, bool),
                node_index=np.broadcast_to(np.arange(4, dtype=np.int32)[:, None], slots).copy(),
                weight=np.broadcast_to(np.array([1, 0, 0], np.float32), slots).copy(),
                neighbor_valid=np.ones(slots, bool), grid_shape=GRID, dt=.5, area=1, ambient=10, convection=2)


@pytest.fixture(scope='module')
def program():
    from neuron_sim.mpm.thermal.mpm_convective_heat import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    kernel = device.build(nparticle=4, nneighbor=3, grid_shape=GRID)
    assert kernel.writes == numpy_ref.ConvectiveHeat._fields
    assert 0 < kernel.sbuf_peak <= CAPACITY
    assert kernel.instructions['DMA'] == len(kernel.reads) + len(kernel.writes)
    return kernel


def compare(actual, expected, inputs):
    peak = 0.
    for name, value, reference in zip(expected._fields, actual, expected, strict=True):
        assert value.dtype == reference.dtype == np.float32 and value.shape == reference.shape
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(np.isfinite(value), finite)
        np.testing.assert_array_equal(value[~finite], reference[~finite])
        target = reference[finite].astype(float)
        ratio = abs(value[finite].astype(float) - target) / (BOUND * (1 + abs(target)))
        assert np.all(ratio <= 1), (name, ratio.max(), ratio.argmax())
        peak = max(peak, ratio.max(initial=0))
    unchanged = expected.particle_heat == 0
    assert actual.particle_enthalpy[unchanged].tobytes() == inputs['enthalpy'][unchanged].tobytes()
    endpoints = (expected.liquid_fraction == 0) | (expected.liquid_fraction == 1)
    np.testing.assert_array_equal(actual.liquid_fraction[endpoints], expected.liquid_fraction[endpoints])
    for name in ('sampled_temperature', 'sampled_convection', 'convection_heat', 'slot_heat', 'particle_heat'):
        target = getattr(expected, name)
        np.testing.assert_array_equal(getattr(actual, name)[target == 0], 0)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def advance(request, program, tmp_path, monkeypatch):
    from neuron_sim.mpm.thermal.mpm_convective_heat import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    launches = count()
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support.compiled import compile_trn2, instruction_counts

    def step(inputs, history=None):
        expected = numpy_ref.run(**(inputs if history is None else dict(inputs, enthalpy=history)))
        if request.param == 'nki':
            with simulator_only():
                _, data = device.frame(**inputs)
                result = program.simulate(data)
                actual = device.ConvectiveHeat(*(getattr(result, name) for name in program.writes))
        else:
            _, data = device.frame(**inputs)
            batches = []
            for args in program.batches(data):
                folder = tmp_path / str(next(launches))
                folder.mkdir()
                neff, result = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                counts = instruction_counts(folder)
                assert counts['GATHER'] == 4 and counts['TENSOR_REDUCE'] >= 12
                batches.append(result)
            assert len(batches) == (data.nenv + 127) // 128
            outputs = []
            for arrays, target in zip(zip(*batches, strict=True), expected, strict=True):
                physical = np.concatenate(arrays).reshape(-1, *target.shape[1:])
                padding = physical[data.nenv:]
                np.testing.assert_array_equal(padding, np.broadcast_to(physical[0], padding.shape), strict=True)
                outputs.append(physical[:data.nenv])
            actual = device.ConvectiveHeat(*outputs)
        compare(actual, expected, inputs)
        return actual, expected

    return step


@pytest.mark.simulator
def test_dynamic_reversal_and_withdrawal(advance):
    inputs = case(7)
    history = inputs['enthalpy'].copy()
    for bath, coefficient, area, sign in ((12, 2, 1, 1), (-2, 3, .5, -1), (np.nan, np.nan, 0, 0)):
        inputs.update(ambient=bath, convection=coefficient, area=area)
        result, reference = advance(inputs, history)
        np.testing.assert_array_equal(np.sign(result.external_heat), sign)
        inputs['enthalpy'], history = result.particle_enthalpy, reference.particle_enthalpy


@pytest.mark.simulator
def test_shared_insulated_receiver(advance):
    inputs = case()
    inputs['node_index'].fill(0)
    inputs.update(area=[1, 0, 0, 0], dt=2 * np.log(2))
    result, _ = advance(inputs)
    np.testing.assert_allclose(result.convection_heat, [[16, 0, 0, 0]], rtol=BOUND, atol=BOUND)
    np.testing.assert_allclose(result.particle_enthalpy, 12, rtol=BOUND, atol=BOUND)


@pytest.mark.simulator
def test_shared_cancellation(advance):
    inputs = case()
    inputs['node_index'].fill(1)
    inputs['enthalpy'][:] = [8, 72, 8, 72]
    result, _ = advance(inputs)
    np.testing.assert_array_equal(result.boundary_heat, 0)
    np.testing.assert_array_equal(result.external_heat, 0)
    assert np.all(result.convection_heat != 0)


@pytest.mark.simulator
def test_spatial_duplicate_and_truncated(advance):
    inputs = case(7)
    inputs.update(ambient=[3, 7, 11, np.nan], convection=[4, 2, 1, np.nan], area=[1, 0, 2, 1])
    inputs['node_index'][:] = [[0, 1, 1], [3, 1, 2], [2, -9, 0], [0, 2, 99]]
    inputs['weight'][:] = [[2, 1, 1], [3, 1, 0], [3, -1, 1], [1, 3, 5]]
    inputs['neighbor_valid'][:, 3, 2] = False
    result, _ = advance(inputs)
    np.testing.assert_array_equal(result.sampled_temperature[0], [5, 0, 9, 9])
    np.testing.assert_array_equal(result.sampled_convection[0], [3, 0, 1.75, 1.75])


@pytest.mark.simulator
def test_latent_recovery(advance):
    inputs = case()
    inputs.update(solidus=4, liquidus=[4, 4, 6, 6], latent_heat=8, dt=2 * np.log(2), ambient=[8, 2, 8, 1])
    inputs['enthalpy'][:] = [20, 28, 28, 40]
    result, _ = advance(inputs)
    np.testing.assert_array_equal(result.particle_temperature[0, :2], 4)
    assert np.all((result.liquid_fraction > 0) & (result.liquid_fraction < 1))


@pytest.mark.simulator
def test_disabled_and_unsupported(advance):
    inputs = case(7)
    inputs['valid'][:, 0] = False
    inputs['mass'][:, 1] = 0
    inputs['specific_heat'][:, 2] = -1
    inputs['enthalpy'][:] = [np.nan, -0., 9, 4]
    inputs['weight'][:, 3] = [0, -1, 0]
    inputs['node_index'].fill(-99)
    inputs.update(ambient=np.nan, convection=np.nan)
    result, _ = advance(inputs)
    np.testing.assert_array_equal(result.grid_capacity, 0)
    np.testing.assert_array_equal(result.particle_temperature[0], [0, 0, 0, 1])


@pytest.mark.simulator
def test_zero_response(advance):
    inputs = case(7)
    inputs.update(dt=np.arange(7, dtype=np.float32), ambient=[2, 10, 2, 7], convection=[1, 0, 4, 0])
    result, _ = advance(inputs)
    np.testing.assert_array_equal(result.external_heat, 0)
    np.testing.assert_array_equal(result.grid_enthalpy_new, result.grid_enthalpy)


@pytest.mark.simulator
def test_tiny_and_saturated(advance):
    inputs = case()
    inputs.update(convection=[1e-8, 1, 40, 1000])
    result, _ = advance(inputs)
    assert result.convection_heat[0, 0] > 0
    assert result.convection_heat[0, -1] == 32


@pytest.mark.simulator
def test_tail_129(advance):
    inputs = case(129)
    rng = np.random.default_rng(170)
    inputs['node_index'][:] = rng.integers(0, 4, inputs['weight'].shape)
    inputs['weight'][:] = rng.uniform(.1, 2, inputs['weight'].shape)
    inputs['specific_heat'][:] = rng.uniform(1, 3, (129, 4))
    inputs.update(dt=np.linspace(.01, 1.5, 129, dtype=np.float32), area=rng.uniform(.1, 2, (129, 4)),
                  ambient=rng.uniform(5, 15, (129, 4)), convection=rng.uniform(.1, 3, (129, 4)))
    result, _ = advance(inputs)
    assert result.external_heat[-1] != result.external_heat[0]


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
    case = _batch(dtype, 2)
    poisoned, dropped = _poison(case, 'enthalpy', (0, 1), bad)
    clean, result, left_out = run(**case), run(**poisoned), run(**dropped)
    _left_out_matches(result, clean, left_out, dict.fromkeys(
        ('particle_enthalpy', 'particle_temperature', 'liquid_fraction'), (1,)))
    np.testing.assert_array_equal(result.particle_enthalpy[0, 1], poisoned['enthalpy'][0, 1])
    assert np.isnan(result.particle_temperature[0, 1]) and np.isnan(result.liquid_fraction[0, 1])
    assert np.isfinite(result.particle_enthalpy[0, [0, 2]]).all()


def _subnormal_capacity():
    """Particles 2 and 3 of normal mass (2**-40 kg) and specific heat (2**-90 J/kg/K) have heat capacities of 2**-130
    J/K, below the smallest normal float32, and an enthalpy of 2**-40 J: particle 2 alone at node 2 (a subnormal node
    capacity), particle 3 sharing node 0 with particle 0."""
    inputs = case()
    inputs['mass'][0, 2:] = 2.**-40
    inputs['specific_heat'][0, 2:] = 2.**-90
    inputs['enthalpy'][0, 2:] = 2.**-40
    inputs['node_index'][0, 3] = 0
    return inputs


def test_reference_subnormal_capacity():
    """A particle or node heat capacity at or below the smallest normal float32 has no reciprocal
    (``mpm_grid_update.static.held``, ``mpm_phase_enthalpy._phase``): such a particle relaxes at rate 0 and has
    temperature 0 off its phase interval, such a node returns no heat. The kernel's reciprocals overflowed: infinite
    temperatures and heat (test_subnormal_capacity checks the device, 2026-12-28)."""
    result = numpy_ref.run(**_subnormal_capacity())
    for field in result:
        assert np.isfinite(field).all()
    assert 0 < result.grid_capacity[0, 2] <= np.finfo(np.float32).tiny
    np.testing.assert_array_equal(result.particle_temperature[0, 2:], 0)
    np.testing.assert_array_equal(result.convection_heat[0, 2:], 0)
    np.testing.assert_array_equal(result.slot_heat[0, 2], 0)
    assert result.particle_heat[0, 0] > 0


@pytest.mark.simulator
def test_subnormal_capacity(advance):
    actual, _ = advance(_subnormal_capacity())
    np.testing.assert_array_equal(actual.particle_temperature[0, 2:], 0)
