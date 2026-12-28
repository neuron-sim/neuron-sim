"""Independent calorimetry, spatial traction and solidification checks.

The kernel cases compare both device paths with the reference, including feedback of device history.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.material.mpm_phase_stress import reference as numpy_ref
from neuron_sim.mpm.thermal.mpm_phase_enthalpy.reference import run as transfer
from neuron_sim.mpm.material.mpm_phase_stress.reference import run


def _case(dtype=np.float64, environments=1, count=1):
    shape = (environments, count)
    unit = np.ones(shape, dtype=dtype)
    tensor = unit[..., None, None] * np.eye(3, dtype=dtype)
    slots = shape + (4,)
    return dict(mass=unit, specific_heat=2 * unit, solidus=4 * unit, liquidus=8 * unit,
                latent_heat=8 * unit, enthalpy=6 * unit, deformation_gradient=tensor.copy(),
                velocity_gradient=np.zeros_like(tensor), reference_gradient=tensor,
                has_reference=unit.astype(bool), reference_volume=2 * unit, solid_bulk=8 * unit,
                shear_modulus=3 * unit, liquid_bulk=12 * unit, viscosity=1.5 * unit,
                node_index=np.broadcast_to([0, 1, 0, 2], slots).copy(),
                weight_gradient=np.broadcast_to(np.array([[1, 0, 0], [0, 1, .5], [.5, 0, -1],
                                                          [-1.5, -1, .5]], dtype=dtype), slots + (3,)).copy(),
                particle_valid=unit.astype(bool), neighbor_valid=np.ones(slots, bool), nnode=4)


def _calorimetry(energy, mass, heat, lower, upper, latent):
    specific = energy / mass
    if specific <= heat * lower:
        return specific / heat, 0.
    if specific >= heat * upper + latent:
        return (specific - latent) / heat, 1.
    if lower == upper:
        return lower, (specific - heat * lower) / latent
    slope = latent / (upper - lower)
    temperature = (specific + slope * lower) / (heat + slope)
    return temperature, (temperature - lower) / (upper - lower)


@pytest.mark.parametrize('upper,latent,energy', [
    (8, 8, -2), (8, 8, 8), (8, 8, 12), (8, 8, 24), (8, 8, 30),
    (4, 8, 10), (4, 8, 16), (8, 0, 14), (4, 0, 8), (4, 0, 9),
])
def test_phase_limits(upper, latent, energy):
    case = _case()
    case.update(liquidus=upper, latent_heat=latent, enthalpy=energy)
    case['deformation_gradient'][0, 0, 0, 1] = .5
    case['velocity_gradient'][0, 0, 1, 0] = -2
    result = run(**case)
    temperature, fraction = _calorimetry(energy, 1, 2, 4, upper, latent)
    assert result.particle_temperature.item() == temperature
    assert result.liquid_fraction.item() == fraction
    assert result.has_reference.item() == (fraction < 1)
    assert result.stress[0, 0, 0, 1] == 1.5 * (1 - fraction) - 3 * fraction


def _reference(case):
    shape = case['mass'].shape
    matrix = shape + (3, 3)
    expected = dict(particle_temperature=np.zeros(shape), liquid_fraction=np.zeros(shape),
                    reference_gradient=case['reference_gradient'].astype(float), has_reference=np.ones(shape, bool),
                    volume=np.zeros(shape), deviatoric_stress=np.zeros(matrix), pressure=np.zeros(shape),
                    stress=np.zeros(matrix), slot_force=np.zeros(case['weight_gradient'].shape),
                    grid_force=np.zeros((shape[0], case['nnode'], 3)), valid=np.ones(shape, bool))
    magnitude = np.zeros_like(expected['grid_force'])
    for env, particle in np.ndindex(shape):
        index = (env, particle)
        values = {key: value[index].astype(float) for key, value in case.items() if key != 'nnode'}
        temperature, fraction = _calorimetry(*(values[key] for key in (
            'enthalpy', 'mass', 'specific_heat', 'solidus', 'liquidus', 'latent_heat')))
        expected['particle_temperature'][index] = temperature
        expected['liquid_fraction'][index] = fraction
        current = values['deformation_gradient']
        reference = values['reference_gradient']
        if fraction == 1:
            expected['has_reference'][index] = False
            expected['reference_gradient'][index] = 0
        elif not values['has_reference']:
            reference = current
            expected['reference_gradient'][index] = current
        relative = np.linalg.solve(reference.T, current.T).T
        ratio = np.dot(current[:, 0], np.cross(current[:, 1], current[:, 2]))
        elastic_ratio = ratio / np.dot(reference[:, 0], np.cross(reference[:, 1], reference[:, 2]))
        volume = values['reference_volume'] * ratio
        expected['volume'][index] = volume
        solid = values['shear_modulus'] / elastic_ratio * np.einsum('ik,jk->ij', relative, relative)
        flow = values['velocity_gradient']
        liquid = values['viscosity'] * (flow + flow.T)
        for tensor in (solid, liquid):
            tensor -= np.eye(3) * (np.trace(tensor) / 3)
        pressure = ((1 - fraction) * values['solid_bulk'] * (1 - elastic_ratio)
                    + fraction * values['liquid_bulk'] * (1 - ratio))
        deviator = (1 - fraction) * solid + fraction * liquid
        stress = deviator - pressure * np.eye(3)
        expected['pressure'][index] = pressure
        expected['deviatoric_stress'][index] = deviator
        expected['stress'][index] = stress
        for slot, node in enumerate(case['node_index'][index]):
            if not case['neighbor_valid'][index][slot]:
                continue
            force = -volume * stress.dot(values['weight_gradient'][slot])
            expected['slot_force'][env, particle, slot] = force
            expected['grid_force'][env, node] += force
            magnitude[env, node] += abs(force)
    return expected, magnitude


@pytest.mark.parametrize('dtype,environments', [(np.float64, 1), (np.float64, 7), (np.float32, 129)])
def test_shared_grid(dtype, environments):
    case = _case(dtype, environments, 5)
    case['mass'][:] = [1, 2, 1, 2, 4]
    case['specific_heat'][:] = [2, 1, 4, 2, 1]
    case['solidus'][:] = [4, 2, 3, 4, 1]
    case['liquidus'][:] = [8, 2, 5, 8, 5]
    case['latent_heat'][:] = [8, 4, 8, 0, 4]
    case['enthalpy'][:] = [5, 6, 24, 22, 40]
    case['reference_volume'][:] = [1, 2, .5, 1.5, .25]
    case['shear_modulus'][:] = [3, 6, 1.5, 3, 9]
    case['liquid_bulk'][:] = [4, 8, 5, 7, 6]
    case['reference_gradient'][:, :, 1, 0] = .25
    case['reference_gradient'][:, :, 2, 2] = [2, .5, 1, 1, 1]
    case['has_reference'][:, 3] = False
    case['deformation_gradient'][:, :, 0, 0] = [1, 1, .5, 2, .5]
    case['deformation_gradient'][:, :, 0, 1] = np.arange(environments)[:, None] / 256 + .25
    case['velocity_gradient'][:] = [[.25, -.5, .25], [1, .125, 0], [0, -.25, -.5]]
    if dtype == np.float32:
        case['enthalpy'][:, 1:4] += np.linspace(.1, .9, environments, dtype=dtype)[:, None]
    expected, magnitude = _reference(case)
    result = run(**case)
    peak = 0.
    for name, target in expected.items():
        actual = getattr(result, name)
        assert actual.shape == target.shape
        assert actual.dtype == (bool if target.dtype == bool else dtype)
        if dtype == np.float64 or name in ('has_reference', 'reference_gradient', 'valid'):
            np.testing.assert_array_equal(actual, target)
        else:
            scale = magnitude if name == 'grid_force' else abs(target)
            error = abs(actual.astype(float) - target) / (16 * np.finfo(np.float32).eps * (1 + scale))
            assert np.all(error <= 1), (name, error.max())
            peak = max(peak, error.max())
    if dtype == np.float32:
        boundary = case['mass'] * (case['specific_heat'] * case['liquidus'] + case['latent_heat'])
        near = abs(case['enthalpy'] - boundary) < 16 * np.finfo(dtype).eps * (abs(boundary) + 1)
        assert not near.any()
    else:
        np.testing.assert_array_equal(result.grid_force.sum(axis=1), 0)


def test_heat_melt_and_refreeze():
    case = _case()
    case['neighbor_valid'].fill(False)
    case['node_index'].fill(-1)
    case['deformation_gradient'][0, 0, 0, 1] = 1
    for power, shear, expected, present in [(0, 1, 3, True), (10, 1, 1.5, True), (8, 1, 0, False),
                                            (2, 3, 0, False), (-10, 2, 0, True), (-10, 2, 0, True),
                                            (0, 2.5, 1.5, True)]:
        case['deformation_gradient'][0, 0, 0, 1] = shear
        thermal = transfer(*(case[key] for key in ('mass', 'specific_heat', 'solidus', 'liquidus', 'latent_heat',
                                                   'enthalpy', 'particle_valid')), np.zeros((1, 1, 1), int),
                           np.ones((1, 1, 1)), np.ones((1, 1, 1), bool), (1, 1, 1), 0, 1, boundary_power=power)
        case['enthalpy'] = thermal.particle_enthalpy
        before = {key: value.copy() for key, value in case.items() if key != 'nnode'}
        result = run(**case)
        for key, value in before.items():
            np.testing.assert_array_equal(case[key], value)
        assert result.has_reference.item() == present
        assert result.stress[0, 0, 0, 1] == expected
        if not present:
            np.testing.assert_array_equal(result.reference_gradient, 0)
        if not expected:
            np.testing.assert_array_equal(result.stress, 0)
        np.testing.assert_array_equal(result.grid_force, 0)
        case.update(reference_gradient=result.reference_gradient, has_reference=result.has_reference)


def test_freezing_resets_only_solid_volume():
    case = _case()
    case['has_reference'].fill(False)
    case['reference_gradient'].fill(np.nan)
    case['deformation_gradient'][0, 0, 2, 2] = .5
    case['enthalpy'].fill(16)
    result = run(**case)
    assert result.pressure.item() == 3
    np.testing.assert_array_equal(result.stress[0, 0], -3 * np.eye(3))
    np.testing.assert_array_equal(result.reference_gradient, case['deformation_gradient'])
    case.update(reference_gradient=result.reference_gradient, has_reference=result.has_reference, enthalpy=4)
    np.testing.assert_array_equal(run(**case).stress, 0)
    case['deformation_gradient'][0, 0, 2, 2] = 1
    assert run(**case).pressure.item() == -8


def test_invalid_isolation():
    case = _case(count=9)
    case['particle_valid'][0, 0] = False
    case['mass'][0, 1] = 0
    case['enthalpy'][0, 2] = np.nan
    case['deformation_gradient'][0, 3, 1, 1] = -1
    case['reference_gradient'][0, 4] = 0
    case['solidus'][0, 5] = 10
    case['viscosity'][0, 6] = -1
    case['node_index'][0, :7] = -1
    case['weight_gradient'][0, :7] = np.nan
    case['enthalpy'][0, 7] = 32
    case['reference_gradient'][0, 7] = np.nan
    case['velocity_gradient'][0, 8] = np.nan
    case['deformation_gradient'][0, 8, 0, 1] = 1
    case['neighbor_valid'][0, 8, 1] = False
    case['node_index'][0, 8, 1] = 99
    case['weight_gradient'][0, 8, 1] = np.nan
    with np.errstate(all='raise'):
        result = run(**case)
    np.testing.assert_array_equal(result.valid, [[False] * 7 + [True, True]])
    np.testing.assert_array_equal(result.reference_gradient[~result.valid], case['reference_gradient'][~result.valid])
    np.testing.assert_array_equal(result.has_reference, [[True] * 7 + [False, True]])
    np.testing.assert_array_equal(result.reference_gradient[0, 7], 0)
    for name in ('particle_temperature', 'liquid_fraction', 'stress', 'pressure', 'deviatoric_stress',
                 'volume', 'slot_force'):
        np.testing.assert_array_equal(getattr(result, name)[~result.valid], 0)
    np.testing.assert_array_equal(result.grid_force[0, 1], 0)
    np.testing.assert_array_equal(result.grid_force[0, 0], [-6, -9, -2])


@pytest.mark.parametrize('node', [-1, 4])
def test_node_bounds(node):
    case = _case()
    case['node_index'][0, 0, 0] = node
    with pytest.raises(IndexError):
        run(**case)
    case['weight_gradient'][0, 0, 0] = 0
    assert run(**case).valid.item()


def _inputs(nenv):
    """The kernel's inputs (its reads: the reference's parameters but ``nnode``), without importing the kernel."""
    import inspect

    rng = np.random.default_rng(136)
    shape = (nenv, 6)
    values = {name: np.ones(shape, np.float32) for name in inspect.signature(run).parameters if name != 'nnode'}
    for name, row in dict(mass=[1, 2, 1, 2, 1, 1], specific_heat=[2, 1, 2, 1, 2, 2],
                          solidus=2, liquidus=[4, 2, 4, 4, 2, 4], latent_heat=[4, 4, 4, 0, 0, 4],
                          enthalpy=[1, 6, 8, 7, 4, 15], shear_modulus=2.5, solid_bulk=4.,
                          liquid_bulk=3., viscosity=.75, reference_volume=[1, .5, .25, 1, .75, 1]).items():
        values[name][:] = row
    matrix = (*shape, 3, 3)
    values['deformation_gradient'] = np.eye(3, dtype=np.float32) + rng.uniform(-.15, .15, matrix).astype(np.float32)
    values['velocity_gradient'] = rng.uniform(-1, 1, matrix).astype(np.float32)
    reference = values['reference_gradient'] = np.broadcast_to(np.eye(3, dtype=np.float32), matrix).copy()
    reference[..., 1, 0] = .25
    reference[..., 0, 2] = -.125
    reference[..., 2, 2] = [1, .75, 1.25, 1, 1, .5]
    values['has_reference'] = np.ones(shape, bool)
    values['particle_valid'] = np.ones(shape, bool)
    values['neighbor_valid'] = np.ones((*shape, 2), bool)
    values['node_index'] = rng.integers(0, 3, (*shape, 2), np.int32)
    values['weight_gradient'] = rng.uniform(-1, 1, (*shape, 2, 3)).astype(np.float32)
    return values


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    from neuron_sim.mpm.material.mpm_phase_stress import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    program = device.build(nparticle=6, nneighbor=2, nnode=3)
    assert 0 < program.sbuf_peak <= CAPACITY
    assert program.writes == numpy_ref.PhaseStress._fields
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support.compiled import compile_trn2

    def execute(values, frame):
        nenv = len(values['mass'])
        batches = []
        for batch, args in enumerate(program.batches(SimpleNamespace(nenv=nenv, **values))):
            if request.param == 'nki':
                result = program.simulate_batch(*args)
            else:
                folder = tmp_path / f'{frame}-{batch}'
                folder.mkdir()
                neff, result = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            batches.append(result)
        assert len(batches) == (nenv + 127) // 128
        return [np.concatenate(parts)[:nenv] for parts in zip(*batches, strict=True)]

    return execute


def _check(launch, values, frame=0):
    expected = numpy_ref.run(**values, nnode=3)
    actual = launch(values, frame)
    maximum = 0.
    for name, raw, reference in zip(expected._fields, actual, expected, strict=True):
        assert raw.dtype == (np.int32 if reference.dtype == bool else np.float32)
        observed = raw.reshape(reference.shape)
        if name in ('valid', 'has_reference', 'reference_gradient'):
            np.testing.assert_array_equal(observed, reference, err_msg=name)
            continue
        assert np.isfinite(observed).all(), name
        exact = reference == 0
        if name == 'liquid_fraction':
            exact |= reference == 1
        np.testing.assert_array_equal(observed[exact], reference[exact], err_msg=name)
        scale = np.abs(reference.astype(np.float64))
        if name == 'grid_force':
            scale.fill(0)
            env, particle, slot = np.nonzero(expected.valid[..., None] & values['neighbor_valid'])
            nodes = values['node_index'][env, particle, slot]
            np.add.at(scale, (env, nodes), np.abs(expected.slot_force[env, particle, slot]))
        error = np.abs(observed.astype(np.float64) - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (scale + 1))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        maximum = max(maximum, float(ratio.max()))
    return numpy_ref.PhaseStress(*(raw.reshape(ref.shape).astype(ref.dtype, copy=False)
                                   for raw, ref in zip(actual, expected, strict=True)))


@pytest.mark.simulator
@pytest.mark.filterwarnings('error::RuntimeWarning')
def test_mixed(launch):
    values = _inputs(7)
    values['has_reference'][:, 2] = False
    values['reference_gradient'][:, 2] = np.nan
    values['neighbor_valid'][:, 2] = False
    values['enthalpy'][:, 3] = np.linspace(3, 9, 7)
    result = _check(launch, values)
    np.testing.assert_array_equal(result.liquid_fraction[0], [0, .25, .5, 0, 0, 1])
    np.testing.assert_array_equal(result.slot_force[:, 2], 0)


@pytest.mark.simulator
@pytest.mark.filterwarnings('error::RuntimeWarning')
def test_shared_tail(launch):
    values = _inputs(129)
    values['node_index'][:, :4] = 1
    values['enthalpy'][:, 2] = np.linspace(1, 15, 129)
    values['weight_gradient'][:, 0, 1] = -values['weight_gradient'][:, 0, 0]
    values['neighbor_valid'][::2, 5, 1] = False
    result = _check(launch, values)
    assert not np.array_equal(result.grid_force[0], result.grid_force[128])


@pytest.mark.simulator
@pytest.mark.filterwarnings('error::RuntimeWarning')
def test_liquid_shear(launch):
    values = _inputs(1)
    values['enthalpy'].fill(20)
    values['deformation_gradient'][:] = np.eye(3)
    values['velocity_gradient'].fill(0)
    values['velocity_gradient'][..., 0, 1] = 2
    values['reference_gradient'].fill(np.nan)
    result = _check(launch, values)
    np.testing.assert_array_equal(result.stress[..., 1, 0], 1.5)
    assert not result.has_reference.any()


@pytest.mark.simulator
@pytest.mark.filterwarnings('error::RuntimeWarning')
def test_invalid(launch):
    values = _inputs(7)
    values['particle_valid'][:, 0] = False
    values['mass'][:, 1] = 0
    values['enthalpy'][:, 2] = np.nan
    values['reference_gradient'][:, 3] = 0
    values['deformation_gradient'][:, 4, 2, 2] = -1
    values['node_index'][:, :5] = -1
    values['weight_gradient'][:, :5] = np.nan
    values['neighbor_valid'][:, 5, 0] = False
    values['node_index'][:, 5, 0] = 99
    values['weight_gradient'][:, 5, 0] = [np.nan, np.inf, -np.inf]
    result = _check(launch, values)
    assert not result.valid[:, :5].any() and result.valid[:, 5].all()


@pytest.mark.simulator
@pytest.mark.filterwarnings('error::RuntimeWarning')
def test_material_masks(launch):
    values = _inputs(7)
    values['viscosity'][:, 0] = -1
    values['solid_bulk'][:, 1] = np.inf
    values['solidus'][:, 2] = 5
    values['velocity_gradient'][:, 3] = np.nan
    values['reference_volume'][:, 4] = 0
    values['has_reference'][:, :3] = False
    values['reference_gradient'][:, :3] = np.nan
    values['reference_gradient'][:, 5] = 0
    result = _check(launch, values)
    assert not result.valid[:, :5].any() and result.valid[:, 5].all()


@pytest.mark.simulator
@pytest.mark.filterwarnings('error::RuntimeWarning')
def test_endpoints(launch):
    values = _inputs(1)
    values['enthalpy'][:] = [4, 12, 12, 8, 5, 0]
    values['velocity_gradient'][:, 0] = np.nan
    values['latent_heat'][:, 2] = 7
    values['enthalpy'][:, 2] = 15
    result = _check(launch, values)
    np.testing.assert_array_equal(result.liquid_fraction[0], [0, 1, 1, 1, 1, 0])


@pytest.mark.simulator
@pytest.mark.filterwarnings('error::RuntimeWarning')
def test_melt_refreeze_reload(launch):
    values = _inputs(7)
    values['deformation_gradient'][:] = np.eye(3)
    values['velocity_gradient'].fill(0)
    for frame, (energy, shear) in enumerate(((8, 0), (20, .25), (7, .5), (1, .5), (1, .75))):
        values['enthalpy'].fill(energy)
        values['deformation_gradient'][..., 0, 1] = shear
        result = _check(launch, values, frame)
        values.update(reference_gradient=result.reference_gradient, has_reference=result.has_reference)
        if frame == 1:
            assert not result.has_reference.any()
        if frame == 2:
            np.testing.assert_array_equal(result.has_reference[0], [True, True, True, True, False, True])
            np.testing.assert_array_equal(result.stress, 0)
        if frame == 3:
            assert result.has_reference.all()
            np.testing.assert_array_equal(result.stress, 0)
    np.testing.assert_array_equal(result.stress[..., 0, 1], .625)


def _subnormal():
    """Particle 3: a heat capacity of 2**-130 J/K (2**-40 kg, 2**-90 J/kg/K), below the smallest normal float32.
    Particle 4: a normal capacity (2**-120 J/K) whose phase span over 2**-10 K without latent heat is 2**-130 J, with
    an enthalpy 2**-131 J above its solidus."""
    values = _inputs(7)
    values['mass'][:, 3], values['specific_heat'][:, 3] = 2.**-40, 2.**-90
    values['mass'][:, 4], values['specific_heat'][:, 4] = 2.**-60, 2.**-60
    values['liquidus'][:, 4] = 2 + 2.**-10
    values['enthalpy'][:, 4] = 2.**-119 + 2.**-131
    return values


def test_reference_subnormal_capacity_and_span():
    """A heat capacity at or below the smallest normal float32 makes the particle invalid, as a capacity of 0; such a
    phase span is 0 (``mpm_grid_update.static.held``, ``mpm_phase_enthalpy._phase``), so particle 4 is liquid at its
    sensible temperature. The kernel's reciprocals of both overflowed: infinite temperature and fraction
    (test_subnormal_capacity_and_span checks the device, 2026-12-28)."""
    result = run(**_subnormal(), nnode=3)
    assert not result.valid[:, 3].any() and result.valid[:, 4].all()
    np.testing.assert_array_equal(result.liquid_fraction[:, 4], 1)
    np.testing.assert_array_equal(result.particle_temperature[:, 4], np.float32(2 + 2.**-11))
    for field in result:
        assert np.isfinite(field).all()


@pytest.mark.simulator
@pytest.mark.filterwarnings('error::RuntimeWarning')
def test_subnormal_capacity_and_span(launch):
    result = _check(launch, _subnormal())
    assert not result.valid[:, 3].any() and result.valid[:, 4].all()
