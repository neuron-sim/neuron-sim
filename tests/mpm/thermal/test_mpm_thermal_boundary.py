"""Independent calorimetry and nodal energy ledgers for the thermal boundary step.

Identical float32 frames through NKI and compiled trn2 simulation.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.thermal.mpm_thermal_boundary.reference import run
from neuron_sim.mpm.thermal.mpm_thermal_boundary import reference as numpy_ref


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, shape=(1, 1, 1), count=1, slots=1, environments=1):
    particles = (environments, count)
    support = (*particles, slots)
    return dict(mass=np.full(particles, 2, dtype), specific_heat=np.full(particles, 2, dtype),
                energy=np.full(particles, 16, dtype), valid=np.ones(particles, bool),
                node_index=np.zeros(support, np.int32), weight=np.ones(support, dtype),
                neighbor_valid=np.ones(support, bool), grid_shape=shape, conductance=0, dt=1)


def _exact(result, expected, dtype):
    for actual, reference in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, np.asarray(reference, dtype), strict=True)


@pytest.mark.parametrize(('flux', 'coefficient', 'ambient'), [
    (0, 0, 0), (4, 0, 0), (-2, 0, 0), (0, 2, 0), (0, 2, 12), (4, 2, 2),
])
def test_calorimeter(dtype, flux, coefficient, ambient):
    case = _case(dtype)
    case.update(enabled=[True, False, False, False, False, False], area=2, dt=.5,
                flux=flux, convection=coefficient, ambient=ambient)
    temperature = 4
    for _ in range(5):
        transfer = coefficient * (ambient - temperature)
        change = flux + transfer
        next_temperature = (1 - coefficient / 4) * temperature + (flux + coefficient * ambient) / 4
        result = run(**case)
        _exact(result, ([[4]], [[4 * temperature]], [[temperature]], [[0]], [[flux]], [[transfer]],
                        [[0]], [[change]], [change], [[4 * next_temperature]], [[next_temperature]],
                        [[[change]]], [[change]], [[4 * next_temperature]]), dtype)
        np.testing.assert_array_equal(case['energy'], [[4 * temperature]])
        case['energy'] = result.particle_energy
        temperature = next_temperature


def test_corner_faces_and_interior(dtype):
    shape = (3, 4, 5)
    case = _case(dtype, shape, count=60)
    case['node_index'][0, :, 0] = np.arange(60)
    case.update(area=[2, 1, 2, 1, 2, 1], flux=[1, 4, 4, 16, 16, 64],
                convection=[1, 0, 2, 0, 3, 0], ambient=[5, 0, 3, 0, 6, 0])
    result = run(**case)
    flux, convection = [], []
    for row, column, depth in np.ndindex(shape):
        flux.append([2, 0, 4][row] + [8, 0, 0, 16][column] + [32, 0, 0, 0, 64][depth])
        convection.append(2 * (row == 0) - 4 * (column == 0) + 12 * (depth == 0))
    np.testing.assert_array_equal(result.flux_heat, [flux])
    np.testing.assert_array_equal(result.convection_heat, [convection])
    np.testing.assert_array_equal(result.particle_energy, 16 + np.add([flux], [convection]))
    np.testing.assert_array_equal(result.external_heat, [sum(flux) + sum(convection)])


def test_thermostat_balance(dtype):
    case = _case(dtype, (2, 1, 1), count=2)
    case['node_index'][0, 1] = 1
    case['energy'][0, 1] = 8
    case.update(conductance=[1, 0, 0], fixed=[True, False, False, False, False, False], fixed_temperature=6,
                flux=[3, 0, 0, 0, 0, 0], convection=[2, 0, 0, 0, 0, 0], ambient=5)
    _exact(run(**case), ([[4, 4]], [[16, 8]], [[4, 2]], [[-4, 4]], [[3, 0]], [[-2, 0]],
                         [[11, 0]], [[12, 0]], [12], [[24, 12]], [[6, 3]], [[[8], [4]]],
                         [[8, 4]], [[24, 12]]), dtype)


@pytest.mark.parametrize('dt', [0, 1])
def test_coincident_fixed_faces(dtype, dt):
    case = _case(dtype)
    case.update(fixed=True, fixed_temperature=2, flux=1, dt=dt)
    result = run(**case)
    np.testing.assert_array_equal(result.fixed_heat, [[-8 - 6 * dt]])
    np.testing.assert_array_equal(result.external_heat, [-8])
    np.testing.assert_array_equal(result.particle_energy, [[8]])
    with pytest.raises(ValueError, match='conflicting'):
        run(**(case | dict(fixed_temperature=[2, 2, 2, 2, 2, 3])))


def test_shared_capacity_and_truncation(dtype):
    case = _case(dtype, (2, 1, 1), 3, 4)
    case['node_index'][0] = [[0, 0, 1, -1], [0, 7, 7, 7], [-1] * 4]
    case['neighbor_valid'][0, 0, 3] = False
    case['weight'][0] = [[1, 1, 2, 8], [2, 0, -1, 0], [0] * 4]
    case['specific_heat'][0, 1] = 1
    case['energy'][0, 1] = 12
    result = run(**case, flux=[-8, 4, 0, 0, 0, 0])
    _exact(result, ([[4, 2]], [[20, 8]], [[5, 4]], [[0, 0]], [[-8, 4]], [[0, 0]], [[0, 0]],
                    [[-8, 4]], [-4], [[12, 12]], [[3, 6]], [[[-2, -2, 4, 0], [-4, 0, 0, 0], [0] * 4]],
                    [[0, -4, 0]], [[16, 8, 16]]), dtype)


def test_empty_and_disabled(dtype):
    case = _case(dtype, (1, 1, 2), 4)
    case['node_index'][0, 1:] = 1
    case['valid'][0, 1] = False
    case['mass'][0, 2] = 0
    case['specific_heat'][0, 3] = -1
    case['energy'][0] = [-0., np.nan, 12, 5]
    case.update(conductance=3, enabled=[[[False], [True]]], fixed=True, fixed_temperature=np.nan,
                flux=np.nan, ambient=np.nan, convection=np.nan)
    result = run(**case)
    np.testing.assert_array_equal(result.particle_energy.view(np.uint8), case['energy'].view(np.uint8))
    np.testing.assert_array_equal(result.grid_capacity, [[4, 0]])
    for field in result[1:-1]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_local_switches(dtype, environments):
    case = _case(dtype, (1, 2, 1), 2, environments=environments)
    case['node_index'][:, 1] = 1
    index = np.arange(environments)[:, None]
    enabled = (index + [0, 1]) % 3 != 1
    fixed = (index + [1, 0]) % 4 == 0
    target = (index % 9 + [1, 2]).astype(dtype)
    case.update(dt=index[:, 0] % 5 / 4, flux=[4, 0, 0, 0, 0, 0], convection=[0, 1, 0, 0, 0, 0],
                ambient=8, fixed=fixed[..., None], fixed_temperature=target[..., None])
    for switch in (enabled, ~enabled):
        result = run(**case, enabled=switch[..., None])
        change = np.where(switch, np.where(fixed, 4 * target - 16, 2 * (index % 5)), 0)
        np.testing.assert_array_equal(result.particle_energy, 16 + change)
        np.testing.assert_array_equal(result.grid_temperature_new, 4 + change / 4)
        np.testing.assert_array_equal(result.external_heat, change.sum(axis=1))


def test_no_support(dtype):
    case = _case(dtype, (0, 2, 1), slots=0)
    result = run(**case, fixed=True, flux=3)
    assert result.grid_capacity.shape == (1, 0)
    assert result.slot_heat.shape == (1, 1, 0)
    np.testing.assert_array_equal(result.external_heat, [0])
    np.testing.assert_array_equal(result.particle_energy, [[16]])


def test_invalid_data(dtype):
    case = _case(dtype)
    for options in (dict(area=-1), dict(convection=-1), dict(fixed=True), dict(flux=np.inf)):
        with pytest.raises(ValueError):
            run(**case, **options)
    case['node_index'].fill(-1)
    with pytest.raises(IndexError):
        run(**case)


def test_float32_energy_budget():
    rng = np.random.default_rng(41)
    case = _case(np.float32, count=3, environments=129)
    for key in ('mass', 'specific_heat', 'energy'):
        case[key][:] = rng.uniform(1, 4, (129, 3))
    case.update(dt=.125, flux=.375, area=.75, convection=.25, ambient=6)
    result = run(**case)
    capacity = case['mass'].astype(float) * case['specific_heat']
    energy = case['energy'].astype(float)
    total = capacity.sum(axis=1, keepdims=True)
    initial = energy.sum(axis=1, keepdims=True)
    temperature = initial / total
    supplied = np.full_like(total, 6 * .125 * .75 * .375)
    convected = 6 * .125 * .75 * .25 * (6 - temperature)
    change = supplied + convected
    increment = capacity * (change / total)
    zero = np.zeros_like(total)
    expected = (total, initial, temperature, zero, supplied, convected, zero, change, change[:, 0], initial + change,
                temperature + change / total, increment[..., None], increment, energy + increment)
    ratios = []
    for actual, reference in zip(result, expected, strict=True):
        assert actual.dtype == np.float32 and actual.shape == reference.shape
        error = abs(actual.astype(float) - reference)
        ratios.append(np.max(error / (16 * np.finfo(np.float32).eps * (abs(reference) + 1))))
    residual = (result.particle_energy.astype(float) - energy).sum(axis=1) - result.external_heat
    scale = (energy + increment + energy).sum(axis=1) + change[:, 0] + 1
    ratios.append(np.max(abs(residual) / (16 * np.finfo(np.float32).eps * scale)))
    assert np.max(ratios) <= 1


def case(name, nenv):
    if name == 'balance':
        mass = np.array([[2, 2]], np.float32)
        return dict(mass=mass, specific_heat=mass, energy=np.array([[16, 8]], np.float32),
                    valid=np.ones_like(mass, bool), node_index=np.array([[[0], [1]]], np.int32),
                    weight=np.ones((1, 2, 1), np.float32), neighbor_valid=np.ones((1, 2, 1), bool),
                    grid_shape=(2, 1, 1), conductance=1, dt=1, fixed=[True, False, False, False, False, False],
                    fixed_temperature=6, flux=[3, 0, 0, 0, 0, 0], convection=[2, 0, 0, 0, 0, 0], ambient=5)
    env = np.arange(nenv)[:, None]
    mass = np.tile(np.array([2, 1, 2, 4], np.float32), (nenv, 1))
    energy = (mass * (env % 7 + [2, 5, 3, 4])).astype(np.float32)
    index = np.tile(np.array([[0, 0, 1], [0, 2, 3], [1, 2, 2], [3, 3, 0]], np.int32), (nenv, 1, 1))
    weight = np.tile(np.array([[1, 1, 2], [2, 1, 1], [2, 1, 1], [1, 1, 0]], np.float32), (nenv, 1, 1))
    valid = np.ones_like(mass, bool)
    neighbor = np.ones_like(index, bool)
    inputs = dict(mass=mass, specific_heat=np.full_like(mass, 2), energy=energy, valid=valid, node_index=index,
                  weight=weight, neighbor_valid=neighbor, grid_shape=(2, 2, 1), conductance=[.5, .25, .125],
                  dt=.125, area=[1, 2, .5, 1, 2, .25], flux=[2, -1, 3, 4, -2, 1], convection=.25, ambient=4)
    if name == 'insulated':
        inputs.update(enabled=False, grid_shape=(1, 1, 4))
    elif name == 'corner':
        inputs.update(fixed=[True, False, True, False, False, True], fixed_temperature=-2.)
    elif name == 'zero_step':
        inputs.update(dt=0, fixed=[False, True, False, False, False, False], fixed_temperature=6.)
    elif name == 'empty':
        index.fill(0)
        inputs.update(enabled=[[[False], [True], [True], [True]]], area=np.nan, fixed=True, flux=np.inf)
    elif name == 'poison':
        valid[:, 3] = False
        energy[:, 3] = np.nan
        mass[:, 3] = np.inf
        mass[:, 2] = 0
        energy[:, 2] = -0.
        index[:, 2:] = -999
        neighbor[:, 1, 2] = False
        index[:, 1, 2] = 999
        weight[:, 1, 2] = np.inf
        weight[:, 0, 1:] = [-1, np.nan]
        inputs.update(area=[0, 1, 0, 1, 0, 1], flux=[np.nan, 2, np.inf, 1, np.nan, 0], convection=0, ambient=np.nan)
    elif name in ('switch', 'tail'):
        index[:, 0, 2] = env[:, 0] % 4
        inputs.update(enabled=((env + np.arange(4)) % 3 != 1)[..., None], dt=(env[:, 0] % 5) * .0625,
                      fixed=((env + np.arange(4)) % 2 == 0)[..., None], fixed_temperature=(env % 9 + 1)[..., None])
    elif name == 'subnormal':
        # particle 3 reaches node 7 of a 2 x 2 x 2 grid through a weight of 2**-140 only: a subnormal node capacity
        # (2**-138 J/K) on six heated faces
        index[:, 3, 2] = 7
        weight[:, 3, 2] = 2.**-140
        inputs.update(grid_shape=(2, 2, 2))
    elif name == 'fractional':
        rng = np.random.default_rng(141)
        mass[:] = rng.uniform(1, 3, mass.shape)
        weight[:] = rng.uniform(.25, 1, weight.shape)
        inputs.update(grid_shape=(2, 1, 2), fixed=[False, True, False, False, False, False], fixed_temperature=3.25)
    return inputs


def compare(actual, expected, inputs):
    assert actual._fields == expected._fields
    bound = 16 * np.finfo(np.float32).eps
    scales = {
        'external_heat': abs(expected.boundary_heat.astype(float)).sum(axis=1),
        'particle_heat': abs(expected.slot_heat.astype(float)).sum(axis=2),
        'particle_energy': abs(inputs['energy'].astype(float)) + abs(expected.particle_heat.astype(float)),
        'fixed_heat': sum(abs(data.astype(float)) for data in (expected.boundary_heat, expected.flux_heat,
                                                              expected.convection_heat)),
    }
    worst = (0., '', 0)
    for field in expected._fields:
        got, ref = getattr(actual, field), getattr(expected, field)
        assert got.dtype == ref.dtype == np.float32 and got.shape == ref.shape
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(got[~finite], ref[~finite], err_msg=field)
        scale = scales.get(field, abs(ref.astype(float)))
        ratio = np.zeros_like(ref, dtype=float)
        ratio[finite] = abs(got[finite].astype(float) - ref[finite]) / (bound * (1 + scale[finite]))
        assert np.all(ratio <= 1), (field, ratio.max(), got, ref)
        if ratio.size:
            worst = max(worst, (float(ratio.max()), field, int(np.unravel_index(ratio.argmax(), ratio.shape)[0])))
    unchanged = expected.particle_heat == 0
    np.testing.assert_array_equal(actual.particle_energy[unchanged].view(np.uint32),
                                  expected.particle_energy[unchanged].view(np.uint32))
    if 'fixed' in inputs:
        shape = inputs['grid_shape']
        coords = np.indices(shape).reshape(3, -1).T
        faces = np.stack((coords == 0, coords == np.asarray(shape) - 1), axis=-1).reshape(-1, 6)
        pinned = (faces & inputs['fixed'] & inputs.get('enabled', True)).any(axis=-1) & (expected.grid_capacity > 0)
        np.testing.assert_array_equal(actual.grid_temperature_new[pinned].view(np.uint32),
                                      expected.grid_temperature_new[pinned].view(np.uint32))


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('name,nenv', [
    ('balance', 1), ('insulated', 1), ('overlap', 7), ('corner', 1), ('zero_step', 7),
    ('empty', 7), ('poison', 7), ('switch', 7), ('tail', 129), ('fractional', 31), ('subnormal', 7),
])
def test_step(level, name, nenv, tmp_path, monkeypatch):
    from neuron_sim.mpm.thermal.mpm_thermal_boundary import kernel as boundary
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    inputs = case(name, nenv)
    model, data = boundary.frame(**inputs)
    program = boundary.build(model)
    assert 0 < program.sbuf_peak <= CAPACITY
    assert program.writes == numpy_ref.ThermalBoundary._fields
    previous = None
    for step in range(2 if name == 'switch' else 1):
        if step:
            inputs.update(fixed_temperature=inputs['fixed_temperature'] + 5)
            _, data = boundary.frame(**inputs)
        expected = numpy_ref.run(**inputs)
        if level == 'nki':
            with simulator_only():
                result = program.simulate(data)
            actual = boundary.ThermalBoundary(*(getattr(result, key) for key in program.writes))
        else:
            from tests.support.compiled import compile_trn2, instruction_counts

            batches = []
            for batch, args in enumerate(program.batches(data)):
                folder = tmp_path / f'{step}-{batch}'
                folder.mkdir()
                neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                assert instruction_counts(folder)['GATHER'] == 2
                assert len(outputs) == len(expected)
                batches.append(outputs)
            assert len(batches) == (nenv + 127) // 128
            fields = zip(zip(*batches, strict=True), expected, strict=True)
            actual = boundary.ThermalBoundary(*(np.concatenate(parts).reshape(-1, *ref.shape[1:])[:nenv]
                                                for parts, ref in fields))
        compare(actual, expected, inputs)
        if name == 'subnormal':
            for field in actual:
                assert np.isfinite(field).all()
            np.testing.assert_array_equal(actual.boundary_heat[:, 7], 0)
        if name == 'balance':
            np.testing.assert_array_equal(actual.fixed_heat, [[11, 0]])
            np.testing.assert_array_equal(actual.particle_energy, [[24, 12]])
        if step:
            assert np.any(previous != actual.particle_energy)
        previous = actual.particle_energy


def test_reference_subnormal_node_capacity():
    """A node whose capacity is at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``):
    no faces, no exchange. Its face heat over that capacity overflowed on every device, and the kernel's reciprocal
    of it was inf; test_step's 'subnormal' case checks the device (2026-12-28)."""
    result = numpy_ref.run(**case('subnormal', 7))
    assert (0 < result.grid_capacity[:, 7]).all() and (result.grid_capacity[:, 7] <= np.finfo(np.float32).tiny).all()
    np.testing.assert_array_equal(result.boundary_heat[:, 7], 0)
    np.testing.assert_array_equal(result.slot_heat[:, 3, 2], 0)
    for field in result:
        assert np.isfinite(field).all()


@pytest.mark.simulator
def test_nki_run_validation():
    from neuron_sim.mpm.thermal.mpm_thermal_boundary import kernel as boundary
    from tests.support.kernel_contract_checks import simulator_only

    inputs = case('overlap', 1)
    for options in (dict(area=-1), dict(convection=-1), dict(fixed=True), dict(flux=np.inf),
                    dict(fixed=True, fixed_temperature=[1, 1, 1, 1, 1, 2])):
        with pytest.raises(ValueError):
            boundary.run(**(inputs | options))
    inputs['node_index'].fill(-1)
    with pytest.raises(IndexError):
        boundary.run(**inputs)
    inputs.update(grid_shape=(0, 2, 1), valid=np.zeros_like(inputs['valid']))
    with simulator_only():
        actual = boundary.run(**inputs)
    compare(actual, numpy_ref.run(**inputs), inputs)


@pytest.mark.simulator
@pytest.mark.parametrize('count,width', [(0, 1), (1, 0), (1, 1)])
def test_nki_single_node(count, width):
    from neuron_sim.mpm.thermal.mpm_thermal_boundary import kernel as boundary
    from tests.support.kernel_contract_checks import simulator_only

    inputs = case('balance', 1)
    for key in ('mass', 'specific_heat', 'energy', 'valid'):
        inputs[key] = inputs[key][:, :count]
    for key in ('node_index', 'weight', 'neighbor_valid'):
        inputs[key] = inputs[key][:, :count, :width]
    inputs.update(grid_shape=(1, 1, 1), fixed=True)
    with simulator_only():
        actual = boundary.run(**inputs)
    compare(actual, numpy_ref.run(**inputs), inputs)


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
def test_non_finite_energy_leaves_only_its_particle_out(dtype, bad):
    case = _case(dtype, count=2, environments=2) | {'flux': 1}
    poisoned, dropped = _poison(case, 'energy', (0, 1), bad)
    clean, result, left_out = run(**case), run(**poisoned), run(**dropped)
    _left_out_matches(result, clean, left_out, {'particle_energy': (1,)})
    np.testing.assert_array_equal(result.particle_energy[0, 1], poisoned['energy'][0, 1])
    assert result.particle_heat[0, 0] != 0 and np.isfinite(result.particle_energy[0, 0])
