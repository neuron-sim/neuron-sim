"""Independent calorimetry and shared-grid ledgers for the phase enthalpy reference.

Two independent execution levels against the phase enthalpy reference and closed-form heat ledgers.
"""

from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.thermal.mpm_phase_enthalpy.reference import PhaseEnthalpy, run


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1, slots=1, environments=1):
    shape = (environments, count)
    support = (*shape, slots)
    return dict(mass=np.full(shape, 2, dtype), specific_heat=np.full(shape, 2, dtype),
                solidus=np.full(shape, 4, dtype), liquidus=np.full(shape, 8, dtype),
                latent_heat=np.full(shape, 8, dtype), enthalpy=np.full(shape, 8, dtype),
                valid=np.ones(shape, bool), node_index=np.zeros(support, np.int32),
                weight=np.ones(support, dtype), neighbor_valid=np.ones(support, bool),
                grid_shape=(1, 1, 1), conductance=0, dt=1)


def _exact(result, expected, dtype):
    for actual, reference in zip(result, expected, strict=True):
        assert actual.dtype == dtype
        np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize(('upper', 'latent', 'path'), [
    (8, 8, [(2, 0), (4, 0), (5, .25), (5, .25), (7, .75), (8, 1), (10, 1)]),
    (4, 8, [(2, 0), (4, 0), (4, .25), (4, .5), (4, .5), (4, 1), (6, 1)]),
    (8, 0, [(2, 0), (4, 0), (6, .5), (8, 1), (10, 1)]),
    (4, 0, [(2, 0), (4, 0), (5, 1)]),
    (8, 8, [(2, 0), (12, 1)]),
    (4, 8, [(2, 0), (12, 1)]),
])
def test_calorimetry_cycles(dtype, upper, latent, path):
    case = _case(dtype)
    case['liquidus'].fill(upper)
    case['latent_heat'].fill(latent)
    previous, old_fraction = path[0]
    for target, fraction in (path[1:] + path[-2::-1]) * 4:
        heat = 4 * (target - previous) + 2 * latent * (fraction - old_fraction)
        before = 4 * previous + 2 * latent * old_fraction
        after = 4 * target + 2 * latent * fraction
        result = run(**case, boundary_power=heat)
        _exact(result, ([[4]], [[before]], [[previous]], [[0]], [[heat]], [[after]],
                        [[[heat]]], [[heat]], [[after]], [[target]], [[fraction]]), dtype)
        np.testing.assert_array_equal(case['enthalpy'], [[before]])
        case['enthalpy'] = result.particle_enthalpy
        previous, old_fraction = target, fraction


@pytest.mark.parametrize('axis', range(3))
def test_reference_shared_faces(dtype, axis):
    case = _case(dtype, 2, 3)
    case['grid_shape'] = tuple(3 if direction == axis else 1 for direction in range(3))
    case['conductance'] = [2 if direction == axis else 7 for direction in range(3)]
    case['dt'] = .5
    case['mass'][0] = [2, 1]
    case['solidus'][0] = [4, 6]
    case['liquidus'][0] = [4, 10]
    case['latent_heat'][0] = [8, 0]
    case['enthalpy'][0] = [24, 16]
    case['node_index'][0] = [[0, 1, 0], [0, -1, 8]]
    case['weight'][0] = [[1, 2, 1], [3, -1, 10]]
    case['neighbor_valid'][0, 1, 2] = False
    result = run(**case, boundary_power=[12, -8, 100])
    _exact(result, ([[4, 2, 0]], [[28, 12, 0]], [[6, 4, 0]], [[-2, 2, 0]], [[6, -4, 0]],
                    [[32, 10, 0]], [[[1, -2, 1], [2, 0, 0]]], [[0, 2]], [[24, 18]],
                    [[4, 9]], [[.5, .75]]), dtype)
    np.testing.assert_array_equal(result.grid_enthalpy_new.sum(1), result.particle_enthalpy.sum(1))


def test_unequal_capacity_split(dtype):
    case = _case(dtype, 2)
    case['mass'][0, 1] = 3
    case['specific_heat'][0, 1] = 4
    case['liquidus'][0, 1] = 4
    case['latent_heat'][0, 1] = 16
    case['enthalpy'][0] = [32, 72]
    result = run(**case, boundary_power=16)
    _exact(result, ([[16]], [[104]], [[4.5]], [[0]], [[16]], [[120]], [[[4], [12]]],
                    [[4, 12]], [[36, 84]], [[6.5, 4]], [[.625, .75]]), dtype)


def test_closed_conduction(dtype):
    case = _case(dtype, 2)
    case['grid_shape'] = (1, 1, 2)
    case['node_index'][0, 1] = 1
    case['enthalpy'][0] = [8, 56]
    case['conductance'] = 2
    result = run(**case)
    _exact(result, ([[4, 4]], [[8, 56]], [[2, 10]], [[16, -16]], [[0, 0]], [[24, 40]],
                    [[[16], [-16]]], [[16, -16]], [[24, 40]], [[5, 7]], [[.25, .75]]), dtype)


def test_no_support(dtype):
    case = _case(dtype, 5)
    case['valid'][0, 0] = False
    case['mass'][0, 1] = 0
    case['specific_heat'][0, 2] = 0
    case['weight'][0, 3] = 0
    case['neighbor_valid'][0, 4] = False
    case['node_index'].fill(-1)
    case['enthalpy'][0] = [-0., 7, 12, 32, -4]
    result = run(**case, boundary_power=50)
    _exact(result, (*([[0]],) * 6, np.zeros((1, 5, 1)), np.zeros((1, 5)), case['enthalpy'],
                    [[0, 0, 0, 6, -1]], [[0, 0, 0, .5, 0]]), dtype)
    assert result.particle_enthalpy.tobytes() == case['enthalpy'].tobytes()


@pytest.mark.parametrize(('field', 'value', 'error'), [
    ('latent_heat', -1, ValueError), ('liquidus', 3, ValueError), ('node_index', 1, IndexError),
])
def test_invalid_input(dtype, field, value, error):
    case = _case(dtype)
    case[field].fill(value)
    with pytest.raises(error):
        run(**case)


@pytest.mark.parametrize('environments', [7, 129])
def test_mixed_batch(dtype, environments):
    case = _case(dtype, 2, environments=environments)
    case['mass'][:, 1] = 1
    case['specific_heat'][:, 1] = 4
    case['liquidus'][:, 1] = 4
    case['enthalpy'][:] = [32, 20]
    case['dt'] = np.arange(environments, dtype=dtype) % 4 / 4
    power = np.arange(environments, dtype=dtype)[:, None] % 17 - 8
    if dtype == np.float32:
        power /= 1.3
        case['dt'] /= 1.1
    result = run(**case, boundary_power=power)
    heat = power.astype(float) * case['dt'].astype(float)[:, None]
    received = np.repeat(heat / 2, 2, axis=1)
    unit = np.ones_like(heat)
    temperatures = np.hstack((6 + heat / 16, 4 * unit))
    fractions = np.hstack((.5 + heat / 64, .5 + heat / 16))
    expected = (8 * unit, 52 * unit, 5 * unit, 0 * unit, heat, 52 + heat, received[..., None],
                received, received + [32, 20], temperatures, fractions)
    if dtype == np.float64:
        _exact(result, expected, dtype)
        return
    peak = 0
    for actual, reference in zip(result, expected, strict=True):
        assert actual.dtype == dtype and actual.shape == reference.shape
        ratio = abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (abs(reference) + 1))
        assert np.all(ratio <= 1)
        peak = max(peak, ratio.max())


GRID = (2, 2, 2)
BOUND = 16 * np.finfo(np.float32).eps


@pytest.fixture(scope='module')
def program():
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.mpm.thermal.mpm_phase_enthalpy.kernel import build

    kernel = build(nparticle=4, nneighbor=3, grid_shape=GRID)
    assert kernel.writes == PhaseEnthalpy._fields
    assert 0 < kernel.sbuf_peak <= CAPACITY
    assert kernel.instructions['DMA'] == len(kernel.reads) + len(kernel.writes)
    return kernel


def case(nenv=1):
    particles = (nenv, 4)
    slots = (*particles, 3)
    return dict(mass=np.full(particles, 2, np.float32), specific_heat=np.full(particles, 2, np.float32),
                solidus=np.full(particles, 4, np.float32), liquidus=np.full(particles, 8, np.float32),
                latent_heat=np.full(particles, 8, np.float32), enthalpy=np.full(particles, 8, np.float32),
                valid=np.ones(particles, bool), node_index=np.broadcast_to(
                    np.arange(4, dtype=np.int32)[None, :, None], slots).copy(),
                weight=np.zeros(slots, np.float32), neighbor_valid=np.ones(slots, bool),
                grid_shape=GRID, conductance=np.zeros(3, np.float32), dt=np.ones(nenv, np.float32),
                boundary_power=np.zeros((nenv, 8), np.float32))


def compare(actual, expected):
    peak = 0.
    for name, value, reference in zip(PhaseEnthalpy._fields, actual, expected, strict=True):
        assert value.shape == reference.shape and value.dtype == reference.dtype == np.float32
        np.testing.assert_array_equal(np.isfinite(value), np.isfinite(reference))
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(value[~finite], reference[~finite])
        target = reference[finite].astype(float)
        ratio = abs(value[finite].astype(float) - target) / (BOUND * (abs(target) + 1))
        assert np.all(ratio <= 1), (name, ratio.max(), np.argmax(ratio))
        peak = max(peak, ratio.max(initial=0))
    for name in ('liquid_fraction', 'particle_temperature'):
        target = getattr(expected, name)
        fixed = target == 0
        if name == 'liquid_fraction':
            fixed |= target == 1
        np.testing.assert_array_equal(getattr(actual, name)[fixed], target[fixed])


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def advance(request, program, tmp_path, monkeypatch):
    launches = count()
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support.compiled import compile_trn2, instruction_counts

    def step(inputs, reference_history=None):
        nenv = len(inputs['mass'])
        reference = inputs if reference_history is None else dict(inputs, enthalpy=reference_history)
        expected = run(**reference)
        data = SimpleNamespace(nenv=nenv, **inputs)
        data.conductance = np.broadcast_to(data.conductance, (nenv, 3))
        batches = []
        for args in program.batches(data):
            if request.param == 'nki':
                result = program.simulate_batch(*args)
            else:
                folder = tmp_path / str(next(launches))
                folder.mkdir()
                neff, result = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                counts = instruction_counts(folder)
                assert counts['GATHER'] == 2 and counts['TENSOR_REDUCE'] >= 24
            batches.append(result)
        assert len(batches) == (nenv + 127) // 128
        outputs = []
        for arrays, target in zip(zip(*batches, strict=True), expected, strict=True):
            physical = np.concatenate(arrays).reshape(-1, *target.shape[1:])
            padding = physical[nenv:]
            np.testing.assert_array_equal(padding, np.broadcast_to(physical[0], padding.shape), strict=True)
            outputs.append(physical[:nenv])
        actual = PhaseEnthalpy(*outputs)
        compare(actual, expected)
        unchanged = expected.particle_heat == 0
        assert actual.particle_enthalpy[unchanged].tobytes() == data.enthalpy[unchanged].tobytes()
        return actual, expected

    return step


@pytest.mark.simulator
def test_cycle_and_double_latent(advance):
    inputs = case()
    inputs['weight'][:, :, 0] = 1
    inputs['liquidus'][:] = [4, 8, 8, 4]
    inputs['latent_heat'][:] = [8, 8, 0, 0]
    history = inputs['enthalpy'].copy()
    for target in (16, 24, 56, 24, 8):
        inputs['boundary_power'][:, :4] = target - history
        actual, expected = advance(inputs, history)
        np.testing.assert_array_equal(actual.particle_enthalpy, np.full((1, 4), target, np.float32))
        if target == 24:
            np.testing.assert_array_equal(actual.particle_temperature, [[4, 5, 6, 6]])
            np.testing.assert_array_equal(actual.liquid_fraction, [[.5, .25, .5, 1]])
            duplicate = actual.particle_enthalpy + inputs['mass'] * inputs['latent_heat'] * actual.liquid_fraction
            with pytest.raises(AssertionError, match='particle_enthalpy'):
                compare(actual._replace(particle_enthalpy=duplicate), expected)
        history = expected.particle_enthalpy
        inputs['enthalpy'] = actual.particle_enthalpy


@pytest.mark.simulator
@pytest.mark.parametrize('axis', range(3))
def test_kernel_shared_faces(advance, axis):
    inputs = case()
    other = 4 >> axis
    inputs['conductance'][:] = [1, 2, 4]
    inputs['dt'][:] = .5
    inputs['valid'][:, 2:] = False
    inputs['mass'][0, 1] = 1
    inputs['liquidus'][0, 0] = 4
    inputs['latent_heat'][0, 1] = 0
    inputs['enthalpy'][0, :2] = [24, 16]
    inputs['node_index'][0, :2] = [[0, other, 0], [0, -1, 99]]
    inputs['weight'][0, :2] = [[1, 2, 1], [3, -1, 10]]
    inputs['neighbor_valid'][0, 1, 2] = False
    inputs['boundary_power'][:] = 100
    inputs['boundary_power'][0, [0, other]] = [12, -8]
    actual, _ = advance(inputs)
    flow = 2 ** axis
    np.testing.assert_array_equal(actual.conduction_heat[0, [0, other]], [-flow, flow])
    np.testing.assert_array_equal(actual.grid_enthalpy[0, [0, other]], [28, 12])
    np.testing.assert_array_equal(actual.slot_heat[0, 0], [(6 - flow) / 4, flow - 4, (6 - flow) / 4])
    assert actual.particle_heat.sum() == actual.boundary_heat.sum() == 2


@pytest.mark.simulator
def test_material_and_mask_history(advance):
    inputs = case(7)
    inputs['weight'][:] = [1, 1, 2]
    inputs['boundary_power'][:, :4] = [16, 24, 8, 32]
    actual, expected = advance(inputs)
    inputs['enthalpy'] = actual.particle_enthalpy
    inputs['specific_heat'][:, 0] = 3
    inputs['liquidus'][:, 1] = 4
    inputs['latent_heat'][:, 2] = 0
    inputs['valid'][::2, 3] = False
    inputs['node_index'][:, 2, :] = 1
    inputs['neighbor_valid'][:, 0, 1:] = False
    inputs['boundary_power'][:] = -4
    result, _ = advance(inputs, expected.particle_enthalpy)
    np.testing.assert_array_equal(result.particle_enthalpy[::2, 3], 40)
    np.testing.assert_array_equal(result.particle_enthalpy[1::2, 3], 36)


@pytest.mark.simulator
def test_isolation(advance):
    inputs = case(129)
    inputs['valid'][:, 0] = False
    inputs['mass'][:, 1] = 0
    inputs['specific_heat'][:, 2] = -1
    inputs['solidus'][:, :3] = np.nan
    inputs['enthalpy'][:] = [-0., np.nan, 7, 32]
    inputs['node_index'][:] = -99
    inputs['weight'][:] = 1
    inputs['neighbor_valid'][:, 3] = False
    inputs['boundary_power'][:] = 50
    result, _ = advance(inputs)
    for field in result[:8]:
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.particle_temperature[:, 3], 6)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_grid(advance, nenv):
    inputs = case(nenv)
    env = np.arange(nenv, dtype=np.int32)
    inputs['mass'][:] = [2, 1, 3, 2]
    inputs['specific_heat'][:] = [2, 4, 2, 3]
    inputs['enthalpy'][:] = [32, 20, 42, 12]
    inputs['liquidus'][:, 1] = 4
    inputs['latent_heat'][:, 2] = 0
    inputs['weight'][:] = [[1, 2, 1], [1, 1, 0], [2, 3, 1], [1, 0, 0]]
    inputs['node_index'][:] = (np.arange(12).reshape(4, 3) + env[:, None, None]) % 8
    inputs['valid'][:, 3] = env % 3 != 0
    inputs['conductance'][:] = [.25, .5, .125]
    inputs['dt'][:] = ((env % 7) + 1) / 17
    inputs['boundary_power'][:] = (env[:, None] % 19 - np.arange(8)) / 3.7
    actual, expected = advance(inputs)
    inputs['enthalpy'] = actual.particle_enthalpy
    inputs['boundary_power'] *= -1
    inputs['valid'][:, 3] = ~inputs['valid'][:, 3]
    inputs['latent_heat'][:, 0] = env % 9
    inputs['liquidus'][:, 0] = 4 + env % 5
    inputs['node_index'][:] = (inputs['node_index'] + 3) % 8
    advance(inputs, expected.particle_enthalpy)


@pytest.mark.simulator
def test_closed_heat_balance(advance):
    inputs = case()
    inputs['weight'][:, :, 0] = 1
    inputs['valid'][:, 2:] = False
    inputs['enthalpy'][0, 1] = 56
    inputs['conductance'][:] = 2
    actual, _ = advance(inputs)
    np.testing.assert_array_equal(actual.particle_heat, [[16, -16, 0, 0]])
    np.testing.assert_array_equal(actual.particle_enthalpy, [[24, 40, 8, 8]])
    assert actual.grid_enthalpy_new.sum() == actual.grid_enthalpy.sum() == 64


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
    case = _case(dtype, 2, environments=2) | {'boundary_power': 4}
    case['enthalpy'][:] = [8, 20]
    poisoned, dropped = _poison(case, 'enthalpy', (0, 1), bad)
    clean, result, left_out = run(**case), run(**poisoned), run(**dropped)
    particle = (1,)
    _left_out_matches(result, clean, left_out, dict.fromkeys(
        ('particle_enthalpy', 'particle_temperature', 'liquid_fraction'), particle))
    assert result.particle_enthalpy[0, 1] == bad or np.isnan(bad) and np.isnan(result.particle_enthalpy[0, 1])
    assert np.isnan(result.particle_temperature[0, 1]) and np.isnan(result.liquid_fraction[0, 1])
    assert result.particle_heat[0, 0] != 0 and np.isfinite(result.particle_enthalpy[0, 0])


def _subnormal_case():
    """Particle 3 reaches node 7 through a weight of 2**-140 only: a subnormal node capacity (2**-138 J/K) next to
    the node it heats, while the other particles conduct."""
    inputs = case(7)
    inputs['weight'][:, :, 0] = 1
    inputs['node_index'][:, 3, 1] = 7
    inputs['weight'][:, 3, 1] = 2.**-140
    inputs['enthalpy'][:, 3] = 4
    inputs['conductance'] = np.array([1, 2, .5], np.float32)
    inputs['dt'] = np.full(7, 1 / 16, np.float32)
    return inputs


def test_reference_subnormal_node_capacity():
    """A node whose capacity is at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``):
    no exchange, and its grid temperature is left as the undivided capacity-weighted sum (subnormal), as at a node of
    no capacity. The kernel's reciprocal of that capacity was inf, and so was its grid temperature
    (test_subnormal_node_capacity checks the device, 2026-12-28)."""
    result = run(**_subnormal_case())
    assert (0 < result.grid_capacity[:, 7]).all() and (result.grid_capacity[:, 7] <= np.finfo(np.float32).tiny).all()
    assert (abs(result.grid_temperature[:, 7]) <= np.finfo(np.float32).tiny).all()
    np.testing.assert_array_equal(result.conduction_heat[:, 7], 0)
    for field in result:
        assert np.isfinite(field).all()


@pytest.mark.simulator
def test_subnormal_node_capacity(advance):
    """The kernel keeps the node's capacity-weighted temperature sum there (a subnormal number, within the
    comparison's bound of the reference's 0) but exchanges nothing; before the rule it was inf."""
    actual, _ = advance(_subnormal_case())
    assert (abs(actual.grid_temperature[:, 7]) <= np.finfo(np.float32).tiny).all()
    np.testing.assert_array_equal(actual.conduction_heat[:, 7], 0)


def _subnormal_capacity_case():
    """Particles 2 and 3 of normal mass (2**-40 kg) and specific heat (2**-90 J/kg/K) have a heat capacity of 2**-130
    J/K, below the smallest normal float32: particle 3 without latent heat (its phase span, 2**-128 J, is subnormal
    too) and liquid, particle 2 with 8 J/kg inside its melting interval. Each shares a node with a particle of normal
    capacity (node capacities normal, the particles receive heat)."""
    inputs = case(3)
    inputs['weight'][:, :, 0] = 1
    inputs['node_index'][:, 2:, 0] = [0, 1]
    inputs['mass'][:, 2:] = 2.**-40
    inputs['specific_heat'][:, 2:] = 2.**-90
    inputs['latent_heat'][:, 3] = 0
    inputs['enthalpy'][:, 2] = 2.**-40 * 4
    inputs['enthalpy'][:, 3] = 2.**-40
    inputs['boundary_power'][:, :2] = [16, -8]
    return inputs


def test_reference_subnormal_particle_capacity():
    """A particle heat capacity (m c) or phase span at or below the smallest normal float32 has no reciprocal
    (``mpm_grid_update.static.held``, ``_phase``): off the phase interval the temperature is 0, as of a capacity of
    0, on it solidus + width f; such a span is 0 (liquid above m c solidus). The kernel multiplied by the
    reciprocals, which overflow: an infinite or NaN temperature (test_subnormal_particle_capacity checks the device,
    2026-12-28)."""
    inputs = _subnormal_capacity_case()
    capacity = inputs['mass'] * inputs['specific_heat']
    assert (0 < capacity[:, 2:]).all() and (capacity[:, 2:] <= np.finfo(np.float32).tiny).all()
    result = run(**inputs)
    for field in result:
        assert np.isfinite(field).all()
    np.testing.assert_array_equal(result.particle_temperature[:, 3], 0)
    np.testing.assert_array_equal(result.liquid_fraction[:, 3], 1)
    fraction = result.liquid_fraction[:, 2]
    assert (fraction > 0).all() and (fraction < 1).all()
    np.testing.assert_allclose(result.particle_temperature[:, 2], 4 + 4 * fraction, rtol=1e-6)
    assert (result.particle_heat[:, 2:] != 0).all()


@pytest.mark.simulator
def test_subnormal_particle_capacity(advance):
    """The kernel's temperature of the liquid particle of subnormal capacity is 0 and the other's on its interval;
    before the rule the first was inf or NaN."""
    actual, _ = advance(_subnormal_capacity_case())
    np.testing.assert_array_equal(actual.particle_temperature[:, 3], 0)
