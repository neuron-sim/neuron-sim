"""Independent midpoint calorimetry for moving MPM heat sources.

Compare every moving-source ledger on both CPU-only NKI execution paths.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.thermal.mpm_moving_heat.reference import MovingHeat, run


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_case(dtype, particles=1, sources=1, rows=1):
    slots = (rows, particles)
    beams = (rows, sources)
    return dict(position=np.zeros((*slots, 3), dtype), mass=np.ones(slots, dtype),
                volume=np.ones(slots, dtype), material=np.zeros(slots, np.int32), valid=np.ones(slots, bool),
                enthalpy=np.full(slots, 4, dtype), specific_heat=np.array([2, 1], dtype),
                solidus=np.array([4, 3], dtype), liquidus=np.array([8, 3], dtype),
                latent_heat=np.array([8, 4], dtype), start=np.zeros((*beams, 3), dtype),
                end=np.zeros((*beams, 3), dtype), radius=np.full(beams, 2, dtype),
                power=np.full(beams, 8, dtype), material_mask=np.ones((*beams, 2), bool),
                enabled=np.ones(beams, bool), dt=np.ones(rows, dtype))


def _enumerate(case):
    data = {key: value.astype(float) if value.dtype.kind == 'f' else value for key, value in case.items()}
    rows, count = data['mass'].shape
    supply = np.zeros(data['power'].shape)
    lost = np.zeros_like(supply)
    absorbed = np.zeros_like(supply)
    transfer = np.zeros((*supply.shape, count))
    energy = data['enthalpy'].copy()
    temperature = np.zeros_like(energy)
    fraction = np.zeros_like(energy)
    for row in range(rows):
        active = [index for index in range(count) if data['valid'][row, index]
                  and data['mass'][row, index] > 0 and data['volume'][row, index] > 0]
        for source in range(supply.shape[1]):
            key = row, source
            if not data['enabled'][key]:
                continue
            supply[key] = data['dt'][row] * data['power'][key]
            for tick in range(1, 8, 2):
                center = ((8 - tick) * data['start'][key] + tick * data['end'][key]) / 8
                weights = {}
                for index in active:
                    if not data['material_mask'][row, source, data['material'][row, index]]:
                        continue
                    delta = center - data['position'][row, index]
                    squared = sum(component**2 for component in delta)
                    radius = data['radius'][key]
                    if squared < radius**2:
                        weights[index] = data['volume'][row, index] * (1 - squared / radius**2)
                if not weights:
                    lost[key] += supply[key] / 4
                    continue
                absorbed[key] += supply[key] / 4
                for index, weight in weights.items():
                    transfer[row, source, index] += supply[key] * weight / (4 * sum(weights.values()))
        for index in active:
            slot = row, index
            energy[slot] += sum(transfer[row, :, index])
            specific = energy[slot] / data['mass'][slot]
            kind = data['material'][slot]
            heat = data['specific_heat'][kind]
            latent = data['latent_heat'][kind]
            lower, upper = data['solidus'][kind], data['liquidus'][kind]
            if specific <= heat * lower:
                temperature[slot] = specific / heat
            elif specific >= heat * upper + latent:
                temperature[slot] = (specific - latent) / heat
                fraction[slot] = 1
            else:
                fraction[slot] = (specific - heat * lower) / (heat * (upper - lower) + latent)
                temperature[slot] = (specific - latent * fraction[slot]) / heat
    return supply, absorbed, lost, transfer, transfer.sum(axis=1), energy, temperature, fraction


def _reference_check(case, *, exact=True):
    expected = _enumerate(case)
    result = run(**case)
    ratios = []

    def compare(actual, reference, scale=None):
        if exact:
            np.testing.assert_array_equal(actual, reference)
        else:
            bound = 16 * np.finfo(np.float32).eps * (1 + (abs(reference) if scale is None else scale))
            ratio = abs(actual.astype(float) - reference) / bound
            assert np.all(ratio <= 1), ratio.max()
            ratios.append(ratio.max())

    for actual, reference in zip(result, expected, strict=True):
        assert actual.dtype == case['mass'].dtype and actual.shape == reference.shape
        compare(actual, reference)
        np.testing.assert_array_equal(actual[reference == 0], 0)
    compare(result.absorbed_heat + result.unabsorbed_heat, expected[0])
    compare(result.particle_heat.sum(axis=1), expected[1].sum(axis=1))
    before = case['enthalpy'].astype(float)
    balance = (result.particle_enthalpy - before).sum(axis=1) - result.absorbed_heat.astype(float).sum(axis=1)
    compare(balance, np.zeros(len(before)), (abs(before) + abs(expected[5])).sum(axis=1) + abs(expected[1]).sum(axis=1))
    return result


def test_stationary_volume_and_distance(dtype):
    case = _reference_case(dtype, 3)
    case['position'][0, :, 1] = [0, 1, 2]
    case['volume'][0] = [1, 4, 10]
    case['mass'][0] = [4, 1, 2]
    np.testing.assert_array_equal(_reference_check(case).particle_heat, [[2, 6, 0]])


@pytest.mark.parametrize('axis', range(3))
def test_crossing_with_gap(dtype, axis):
    case = _reference_case(dtype, 3)
    case['position'][0, :, axis] = [1, 3, 7]
    case['volume'][0] = [1, 2, 5]
    case['end'][0, 0, axis] = 8
    result = _reference_check(case)
    np.testing.assert_array_equal(result.particle_heat, [[2, 2, 2]])
    np.testing.assert_array_equal(result.unabsorbed_heat, [[2]])


def test_reference_changing_support(dtype):
    case = _reference_case(dtype, 2)
    case['position'][0, :, 0] = [1, 2]
    case['end'][0, 0, 0] = 8
    case['power'].fill(56)
    result = _reference_check(case)
    np.testing.assert_array_equal(result.particle_heat, [[8, 20]])
    np.testing.assert_array_equal(result.unabsorbed_heat, [[28]])


def test_reference_overlap_separate_denominators(dtype):
    case = _reference_case(dtype, 3, 3)
    case['volume'][0] = [1, 2, 1]
    case['material'][0] = [0, 1, 0]
    case['material_mask'][0, 1:] = [[True, False], [False, True]]
    case['power'][0] = [8, 4, 2]
    result = _reference_check(case)
    np.testing.assert_array_equal(result.particle_heat, [[4, 6, 4]])
    np.testing.assert_array_equal(case['enthalpy'], [[4, 4, 4]])


@pytest.mark.parametrize(('kind', 'power', 'temperature', 'fraction'), [
    (0, 2, 4, 0), (0, 6, 6, .5), (0, 10, 8, 1), (0, 12, 10, 1), (1, .5, 3, .5),
])
def test_joint_phase_update(dtype, kind, power, temperature, fraction):
    case = _reference_case(dtype, sources=2)
    case['material'].fill(kind)
    case['power'].fill(power)
    result = _reference_check(case)
    np.testing.assert_array_equal(result.particle_temperature, [[temperature]])
    np.testing.assert_array_equal(result.liquid_fraction, [[fraction]])
    case['enthalpy'] = result.particle_enthalpy
    case['dt'].fill(0)
    np.testing.assert_array_equal(_reference_check(case).particle_enthalpy, result.particle_enthalpy)


def test_inactive_and_excluded(dtype):
    case = _reference_case(dtype, 5, 2)
    case['valid'][0, 0] = False
    case['mass'][0, 1] = 0
    case['volume'][0, 2] = 0
    case['material'][0] = [-1, 99, -3, 1, 0]
    case['position'][0, :3] = np.nan
    case['material_mask'][0] = [[True, False], [False, False]]
    case['enthalpy'][0, 0] = -0.0
    result = _reference_check(case)
    assert np.signbit(result.particle_enthalpy[0, 0])
    np.testing.assert_array_equal(result.unabsorbed_heat, [[0, 8]])


@pytest.mark.parametrize(('particles', 'sources'), [(0, 2), (3, 0)])
def test_reference_empty_axis(dtype, particles, sources):
    _reference_check(_reference_case(dtype, particles, sources))


def test_batch_isolation(dtype):
    case = _reference_case(dtype, 4, 3, 129)
    row = np.arange(129)
    case['position'][:, :, 0] = [1, 3, 5, 7]
    case['material'][:] = [0, 1, 0, 1]
    case['end'][:, 0, 0] = 8
    case['start'][:, 1, 0] = 8
    case['material_mask'][:, 1, 1] = False
    case['enabled'][:, 2] = False
    case['power'][:, 2] = np.nan
    case['start'][:, 2] = np.nan
    case['valid'][row, row % 4] = False
    case['dt'] = row.astype(dtype) / 128
    _reference_check(case)


def test_rounded_float32_paths():
    rng = np.random.default_rng(62)
    case = _reference_case(np.float32, 7, 3, 129)
    for name in ('position', 'start', 'end'):
        case[name][:] = rng.uniform(-.5, .5, case[name].shape)
    for name in ('volume', 'mass', 'radius', 'dt'):
        case[name][:] = rng.uniform(.75, 1.5, case[name].shape)
    case['material'][:] = rng.integers(2, size=case['mass'].shape)
    case['material_mask'][:, 1:, :] = [[True, False], [False, True]]
    _reference_check(case, exact=False)


@pytest.mark.parametrize(('name', 'value', 'error'), [
    ('material', -1, IndexError), ('radius', 0, ValueError), ('latent_heat', -1, ValueError),
    ('liquidus', 1, ValueError), ('dt', -1, ValueError), ('power', np.inf, ValueError),
])
def test_invalid_input(dtype, name, value, error):
    case = _reference_case(dtype)
    case[name].fill(value)
    with pytest.raises(error):
        run(**case)


@pytest.fixture(params=["nki", pytest.param("trn2", marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    from tests.support.kernel_contract_checks import simulator_only

    if request.param == "nki":
        def simulate(kernel, args):
            with simulator_only():
                return kernel.simulate_batch(*args)
        return simulate

    from tests.support.compiled import compile_trn2

    def compiled(kernel, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    return compiled


def _kernel_case(rows=1, particles=4, sources=2):
    slots, beams = (rows, particles), (rows, sources)
    return dict(position=np.zeros((*slots, 3), np.float32), mass=np.ones(slots, np.float32),
                volume=np.ones(slots, np.float32), material=np.zeros(slots, np.int32), valid=np.ones(slots, bool),
                enthalpy=np.full(slots, 4, np.float32), specific_heat=np.array([2, 1, 4], np.float32),
                solidus=np.array([4, 3, 2], np.float32), liquidus=np.array([8, 3, 2], np.float32),
                latent_heat=np.array([8, 4, 0], np.float32), start=np.zeros((*beams, 3), np.float32),
                end=np.zeros((*beams, 3), np.float32), radius=np.full(beams, 2, np.float32),
                power=np.full(beams, 8, np.float32), material_mask=np.ones((*beams, 3), bool),
                dt=np.ones(rows, np.float32), enabled=np.ones(beams, bool))


def _kernel_check(launch, case, kernel=None, reference=None):
    from neuron_sim.mpm.thermal.mpm_moving_heat.kernel import build
    from neuron_sim.runtime.conv import CAPACITY

    rows, particles = case["mass"].shape
    sources = case["power"].shape[1]
    if kernel is None:
        kernel = build(nparticle=particles, nsource=sources, nmaterial=len(case["solidus"]))
    assert kernel.writes == MovingHeat._fields
    assert 0 < kernel.sbuf_peak <= CAPACITY
    expected = run(**(case if reference is None else reference))
    data = SimpleNamespace(nenv=rows, **case)
    for name in ("specific_heat", "solidus", "liquidus", "latent_heat"):
        setattr(data, name, np.broadcast_to(case[name], (rows, len(case[name]))))
    batches = [launch(kernel, args) for args in kernel.batches(data)]
    size = 128 * kernel.G
    assert len(batches) == (rows + size - 1) // size
    outputs = []
    results = dict(zip(kernel.output_names, zip(*batches, strict=True), strict=True))
    for name, ref in zip(kernel.writes, expected, strict=True):
        if not ref.size:
            assert name not in results
            outputs.append(np.empty_like(ref))
            continue
        chunks = results[name]
        physical = np.concatenate(chunks).reshape(len(batches) * size, *ref.shape[1:])
        assert physical.dtype == ref.dtype == np.float32
        padding = physical[rows:]
        np.testing.assert_array_equal(padding, np.broadcast_to(physical[0], padding.shape), strict=True)
        actual = physical[:rows]
        outputs.append(actual)
        error = np.abs(actual.astype(float) - ref)
        ratio = error / ((np.abs(ref.astype(float)) + 1) * (16 * np.finfo(np.float32).eps))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, actual[worst], ref[worst])
        if name == "particle_enthalpy":
            unchanged = expected.particle_heat == 0
            original = case["enthalpy"][unchanged].view(np.uint32)
            np.testing.assert_array_equal(actual[unchanged].view(np.uint32), original)
        else:
            np.testing.assert_array_equal(actual[ref == 0], ref[ref == 0])
    return MovingHeat(*outputs)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(("particles", "sources"), [(0, 2), (3, 0)])
def test_kernel_empty_axis(launch, particles, sources):
    _kernel_check(launch, _kernel_case(particles=particles, sources=sources))


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_kernel_overlap_separate_denominators(launch):
    case = _kernel_case(particles=3, sources=3)
    case["volume"][:] = [1, 2, 1]
    case["material"][:] = [0, 1, 0]
    case["material_mask"][:, 1:] = [[True, False, False], [False, True, False]]
    case["power"][:] = [8, 4, 2]
    result = _kernel_check(launch, case)
    np.testing.assert_array_equal(result.source_particle_heat, [[[2, 4, 2], [2, 0, 2], [0, 2, 0]]])
    np.testing.assert_array_equal(result.particle_heat, [[4, 6, 4]])


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_kernel_changing_support(launch):
    case = _kernel_case(particles=2, sources=1)
    case["position"][0, :, 2] = [1, 2]
    case["end"][0, 0, 2] = 8
    case["power"].fill(56)
    result = _kernel_check(launch, case)
    np.testing.assert_array_equal(result.particle_heat, [[8, 20]])
    np.testing.assert_array_equal(result.unabsorbed_heat, [[28]])


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_empty_and_disabled(launch):
    case = _kernel_case(rows=7)
    case["enabled"][:, 0] = False
    for field in ("start", "end", "power", "radius"):
        case[field][:, 0] = np.nan
    case["start"][:, 1, 1] = case["end"][:, 1, 1] = 2
    case["power"][:, 1] = -4
    result = _kernel_check(launch, case)
    np.testing.assert_array_equal(result.supplied_heat, result.unabsorbed_heat)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_inactive(launch):
    case = _kernel_case(particles=5)
    case["valid"][0, 0] = False
    case["mass"][0, 1] = 0
    case["volume"][0, 2] = -1
    case["position"][0, :3] = np.nan
    case["material"][0] = [-1, 99, -3, 1, 0]
    case["enthalpy"][0, 0] = -0.
    case["material_mask"][:] = [[True, False, False], [False, False, False]]
    _kernel_check(launch, case)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_joint_phase(launch):
    case = _kernel_case(rows=6, particles=1)
    case["material"][:, 0] = [0, 0, 0, 1, 2, 2]
    case["power"][:] = np.array([2, 6, 12, .5, 2, 3], np.float32)[:, None]
    result = _kernel_check(launch, case)
    np.testing.assert_array_equal(result.particle_temperature[:, 0], [4, 6, 10, 3, 2, 2.5])
    np.testing.assert_array_equal(result.liquid_fraction[:, 0], [0, .5, 1, .5, 0, 1])


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_material_switch_and_feedback(launch):
    from neuron_sim.mpm.thermal.mpm_moving_heat.kernel import build

    case = _kernel_case(rows=7)
    kernel = build(nparticle=4, nsource=2, nmaterial=3)
    case["material"][:] = [0, 1, 2, 0]
    case["position"][:, :, 0] = [1, 2, 5, 7]
    case["end"][:, 0, 0] = 8
    case["material_mask"][:, 1, 0] = False
    reference = run(**case)
    first = _kernel_check(launch, case, kernel)
    case["enthalpy"] = first.particle_enthalpy
    case["start"][:, :, 0] = [8, 3]
    case["end"][:, :, 0] = [1, 7]
    case["material"][:] = [1, 0, 0, 2]
    case["material_mask"][:] = ~case["material_mask"]
    case["specific_heat"][0] = 3
    case["dt"][:] = np.arange(7) / 8
    _kernel_check(launch, case, kernel, dict(case, enthalpy=reference.particle_enthalpy))


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_environment_tail(launch):
    case = _kernel_case(rows=129)
    env = np.arange(129)
    case["material"][:] = (env[:, None] + np.arange(4)) % 3
    case["position"][:, :, 1] = [1, 3, 5, 7]
    case["end"][:, 0, 1] = 8
    case["start"][:, 1, 1] = 8
    case["dt"][:] = env / 128
    case["enabled"][:, 1] = env % 2 == 0
    case["material_mask"][:, 1, 0] = False
    case["power"][-1] = [32, -4]
    _kernel_check(launch, case)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_fractional_trajectories(launch):
    from neuron_sim.mpm.thermal.mpm_moving_heat.kernel import build

    case = _kernel_case(rows=23, particles=9, sources=3)
    rng = np.random.default_rng(162)
    for name in ("position", "start", "end"):
        case[name][:] = rng.uniform(-1, 1, case[name].shape)
    for name in ("mass", "volume", "radius", "dt"):
        case[name][:] = rng.uniform(.5, 2, case[name].shape)
    case["material"][:] = rng.integers(3, size=case["material"].shape)
    case["material_mask"][:] = rng.random(case["material_mask"].shape) > .3
    case["power"][:] = rng.uniform(1, 9, case["power"].shape)
    _kernel_check(launch, case, build(G=2, nparticle=9, nsource=3, nmaterial=3))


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


@pytest.mark.parametrize('field,bad', [('enthalpy', np.nan), ('enthalpy', np.inf), ('position', np.nan),
                                       ('position', np.inf)])
def test_non_finite_particle_leaves_only_itself_out(dtype, field, bad):
    """It takes no heat and no share of a source; its temperature is recovered from its kept enthalpy."""
    case = _reference_case(dtype, particles=2, rows=2)
    poisoned, dropped = _poison(case, field, (0, 1), bad)
    clean, result, left_out = run(**case), run(**poisoned), run(**dropped)
    _left_out_matches(result, clean, left_out, dict.fromkeys(
        ('particle_enthalpy', 'particle_temperature', 'liquid_fraction'), (1,)))
    np.testing.assert_array_equal(result.particle_enthalpy[0, 1], poisoned['enthalpy'][0, 1])
    assert result.particle_heat[0, 1] == 0 and result.particle_heat[0, 0] != 0
    if field == 'position':
        still = run(**(case | {'enabled': np.zeros_like(case['enabled'])}))
        np.testing.assert_array_equal(result.particle_temperature[0, 1], still.particle_temperature[0, 1])
        np.testing.assert_array_equal(result.liquid_fraction[0, 1], still.liquid_fraction[0, 1])
    else:
        assert not np.isfinite(result.particle_temperature[0, 1])


def _subnormal_capacity():
    """Particle 1 of normal mass (2**-40 kg) in material 2, whose specific heat is 2**-90 J/kg/K: a heat capacity of
    2**-130 J/K, below the smallest normal float32, liquid at 4 J and heated by the beam; material 2 has no latent
    heat and coincident phase lines, so its span is 0. Particle 0 is the usual one."""
    case = _kernel_case(particles=2, sources=1)
    case["specific_heat"][2] = 2.**-90
    case["material"][0, 1] = 2
    case["mass"][0, 1] = 2.**-40
    case["position"][0, :, 2] = [0, 1]
    return case


def test_reference_subnormal_capacity():
    """A heat capacity at or below the smallest normal float32 has no reciprocal (``mpm_grid_update.static.held``,
    ``mpm_phase_enthalpy._phase``): temperature 0 off the phase interval. The kernel's reciprocal overflowed: an
    infinite temperature (test_kernel_subnormal_capacity checks the device, 2026-12-28)."""
    result = run(**_subnormal_capacity())
    for field in result:
        assert np.isfinite(field).all()
    assert result.particle_heat[0, 1] > 0
    np.testing.assert_array_equal(result.particle_temperature[0, 1], 0)
    np.testing.assert_array_equal(result.liquid_fraction[0, 1], 1)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_kernel_subnormal_capacity(launch):
    result = _kernel_check(launch, _subnormal_capacity())
    np.testing.assert_array_equal(result.particle_temperature[0, 1], 0)
