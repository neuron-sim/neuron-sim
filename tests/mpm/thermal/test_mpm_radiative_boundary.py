"""Independent scalar backward-Euler roots and radiation energy balances.

Compare every device result with the independent reference step.
"""

from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.thermal.mpm_radiative_boundary import reference as numpy_ref
from neuron_sim.mpm.thermal.mpm_radiative_boundary.reference import run


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_case(dtype, environments=1, particles=1, slots=1):
    shape = (environments, particles)
    support = (*shape, slots)
    return dict(mass=np.full(shape, 2, dtype), specific_heat=np.full(shape, 3, dtype),
                temperature=np.full(shape, 400, dtype), valid=np.ones(shape, bool),
                node_index=np.zeros(support, int), weight=np.ones(support, dtype),
                neighbor_valid=np.ones(support, bool), grid_shape=(1, 1, 1), dt=.125,
                area=2, exposure=.5, emissivity=.75, ambient=300)


def _root(capacity, start, area, emissivity, ambient, dt):
    with localcontext() as context:
        context.prec = 50
        capacity, start, area, emissivity, ambient, dt = map(
            lambda value: Decimal(float(value)), (capacity, start, area, emissivity, ambient, dt))
        factor = Decimal('5.670374419e-8') * area * emissivity * dt
        trial = max(start, ambient)
        for _ in range(100):
            residual = capacity * (trial - start) + factor * (trial**4 - ambient**4)
            if abs(residual) < Decimal('1e-30'):
                return float(trial), float(capacity * (trial - start))
            trial -= residual / (capacity + 4 * factor * trial**3)
        raise AssertionError('scalar Newton iteration failed')


def _reference_check(actual, expected, scale=None):
    reference = np.asarray(expected, np.float64)
    assert actual.shape == reference.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(reference) if scale is None else scale))
    ratio = np.max(abs(actual.astype(np.float64) - reference) / bound)
    assert ratio <= 1, (ratio, actual, reference)
    return ratio


@pytest.mark.parametrize('change', [dict(ambient=400), dict(area=0), dict(emissivity=0), dict(exposure=0),
                                    dict(dt=0), dict(weight=0), dict(neighbor_valid=False), dict(valid=False),
                                    dict(mass=0), dict(specific_heat=0)])
def test_no_response(dtype, change):
    case = _reference_case(dtype)
    for name, value in change.items():
        if isinstance(case[name], np.ndarray):
            case[name].fill(value)
        else:
            case[name] = value
    result = run(**case)
    np.testing.assert_array_equal(result.particle_temperature, case['temperature'], strict=True)
    np.testing.assert_array_equal(result.grid_temperature, result.grid_temperature_new, strict=True)
    np.testing.assert_array_equal(result.grid_enthalpy, result.grid_enthalpy_new, strict=True)
    for value in (result.boundary_heat, result.slot_heat, result.particle_heat, result.external_heat,
                  result.grid_error, result.particle_error):
        assert not value.any()
    if set(change) & {'mass', 'specific_heat', 'valid', 'weight', 'neighbor_valid'}:
        assert not result.grid_capacity.any() and not result.grid_area.any()


@pytest.mark.parametrize(('start', 'ambient', 'dt'), [(400, 300, .125), (250, 800, .25), (0, 500, 1),
                                                     (500, 0, 2), (900, 270, 1e6), (280, 900, 1e6),
                                                     (400, 401, 1e-8)])
def test_scalar_balance(dtype, start, ambient, dt):
    case = _reference_case(dtype)
    case['temperature'].fill(start)
    case.update(ambient=ambient, dt=dtype(dt))
    result = run(**case)
    final, heat = _root(6, start, 1, .75, ambient, case['dt'])
    ratios = []
    for value in (result.grid_temperature_new, result.particle_temperature):
        assert min(start, ambient) <= value.item() <= max(start, ambient)
        ratios.append(_reference_check(value, [[final]]))
    for value in (result.boundary_heat, result.particle_heat):
        ratios.append(_reference_check(value, [[heat]]))
    for value in (result.grid_enthalpy_new, result.particle_enthalpy):
        ratios.append(_reference_check(value, [[6 * final]]))


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_shared_nodes(dtype, environments):
    case = _reference_case(dtype, environments, 3, 4)
    case['mass'][:] = [1, 3, 2]
    case['specific_heat'][:] = [4, 4, 1]
    case['temperature'][:] = [300, 500, 600]
    case['node_index'][:] = [[0, 1, 1, 99], [0, 0, 1, -1], [1, 0, 1, -1]]
    case['weight'][:] = [[2, 1, 1, 8], [1, 1, 2, 7], [3, -1, 0, 1]]
    case['neighbor_valid'][..., -1] = False
    rng = np.random.default_rng(50)
    case.update(grid_shape=(1, 1, 3), area=[2, 4, 8], exposure=[.5, .25, 0],
                ambient=rng.uniform(200, 750, (environments, 3)).astype(dtype),
                emissivity=rng.uniform(.1, 1, (environments, 3)).astype(dtype),
                dt=rng.uniform(.01, .2, environments).astype(dtype))
    original = case['temperature'].copy()
    result = run(**case)
    np.testing.assert_array_equal(case['temperature'], original)
    assert not result.particle_error.any() and not result.grid_error.any()
    for field in result[:-2]:
        assert field.dtype == dtype
    capacity = np.tile([8., 10., 0.], (environments, 1))
    initial = np.tile([450., 480., 0.], (environments, 1))
    surface = np.tile([1., 1., 0.], (environments, 1))
    final = np.zeros_like(initial)
    heat = np.zeros_like(initial)
    for env, node in np.ndindex(environments, 2):
        final[env, node], heat[env, node] = _root(
            capacity[env, node], initial[env, node], 1, case['emissivity'][env, node],
            case['ambient'][env, node], case['dt'][env])
    first, second = heat[:, 0] / 8, heat[:, 1] / 10
    slot = np.zeros((environments, 3, 4))
    slot[:, 0, :3] = np.column_stack((2 * first, second, second))
    slot[:, 1, :3] = np.column_stack((3 * first, 3 * first, 6 * second))
    slot[:, 2, 0] = 2 * second
    received = slot.sum(axis=2)
    particle = [1200, 6000, 1200] + received
    expected = (capacity, capacity * initial, initial, surface, heat, heat.sum(axis=1), capacity * final,
                final, slot, received, particle, particle / [4, 12, 2])
    scales = {'particle_heat': abs(slot).sum(axis=2), 'external_heat': abs(heat).sum(axis=1)}
    ratios = [_reference_check(getattr(result, name), value, scales.get(name))
              for name, value in zip(result._fields[:-2], expected, strict=True)]
    balance = result.particle_enthalpy.sum(axis=1) - 8400 - result.external_heat
    ratios.append(_reference_check(balance, np.zeros(environments),
                                   abs(particle).sum(axis=1) + 8400 + abs(heat).sum(axis=1)))


def test_isothermal_fractional_capacity(dtype):
    case = _reference_case(dtype, particles=2)
    case['mass'][:] = np.array([87, 89], dtype) / 101
    case['specific_heat'].fill(1)
    case['temperature'].fill(300)
    case['node_index'][0, 1, 0] = 1
    case.update(grid_shape=(2, 1, 1), area=[3, 7], exposure=[.25, .5])
    result = run(**case)
    np.testing.assert_array_equal(result.grid_area, [[.75, 3.5]])
    np.testing.assert_array_equal(result.grid_temperature_new, case['temperature'], strict=True)
    assert not result.boundary_heat.any()


def test_strong_cooling_mixture(dtype):
    case = _reference_case(dtype, particles=2)
    case['temperature'][:] = [0, 800]
    case.update(ambient=100, dt=20)
    result = run(**case)
    final, heat = _root(12, 400, 2, .75, 100, 20)
    assert final < 400
    max(_reference_check(result.particle_temperature, [[0, 2 * final]]),
        _reference_check(result.particle_heat, [[0, heat]]))


def test_invalid_kelvin_and_surface_data(dtype):
    case = _reference_case(dtype, particles=8)
    case['temperature'][0, :2] = [-400, np.nan]
    case['node_index'][0, :, 0] = np.arange(8)
    case.update(grid_shape=(2, 2, 2), area=[1, 1, -1, 1, 1, 1, 1, 1],
                ambient=[300, 300, 300, -300, np.inf, 300, 300, 300],
                emissivity=[1, 1, 1, 1, 1, 1.1, -1, 1])
    result = run(**case)
    np.testing.assert_array_equal(result.particle_error, [[True] * 3 + [False] * 5])
    np.testing.assert_array_equal(result.grid_error, [[False] * 3 + [True] * 4 + [False]])
    np.testing.assert_array_equal(result.particle_temperature[:, :7], case['temperature'][:, :7])
    assert not result.boundary_heat[:, :7].any()
    assert result.external_heat[0] == result.boundary_heat[0, 7] < 0


def test_invalid_slot_and_time(dtype):
    case = _reference_case(dtype)
    case['node_index'].fill(-1)
    with pytest.raises(IndexError, match='outside grid'):
        run(**case)
    case['node_index'].fill(0)
    case['dt'] = -1
    with pytest.raises(ValueError, match='dt'):
        run(**case)


LIMIT = 16 * np.finfo(np.float32).eps


def _kernel_case(count, case, frame):
    def batch(values, dtype=np.float32):
        return np.repeat(np.array([values], dtype), count, axis=0)

    rng = np.random.default_rng(150 + frame)
    data = dict(mass=batch([1, 3, 2, 1]), specific_heat=batch([4, 4, 1, 3]),
                temperature=batch([300, 500, 600, 210]), valid=batch([1, 1, 1, 1], bool),
                node_index=batch([[0, 1, 1], [0, 0, 1], [1, 0, 2], [2, 3, -1]], np.int32),
                weight=batch([[2, 1, 1], [1, 1, 2], [3, -1, 0], [1, 1, 7]]),
                neighbor_valid=batch([[1]*3]*3 + [[1, 1, 0]], bool), grid_shape=(2, 1, 2),
                dt=rng.uniform(.01, .2, count).astype(np.float32), area=[2, 4, 8, 1],
                exposure=[.5, .25, 0, .75], emissivity=rng.uniform(.1, 1, (count, 4)).astype(np.float32),
                ambient=rng.uniform(100, 800, (count, 4)).astype(np.float32))
    if case == 'reverse':
        data.update(ambient=100 if frame else 900, exposure=.125 if frame else .5, emissivity=.8 if frame else .3)
        if frame:
            data['specific_heat'][:] = [2, 3, 5, 7]
            data['mass'][:, 1] = 2
            data['node_index'][:, 0, 1] = 2
            data['weight'][:, 0, 0] = 5
    elif case == 'inactive':
        data['mass'][:, 0] = 0
        data['specific_heat'][:, 1] = 0
        data['valid'][:, 2] = False
        data['weight'][:, 3] = 0
        data['node_index'].fill(99)
    elif case == 'limited':
        data['node_index'].fill(0)
        data['temperature'][:] = [0, 800, 300, 100]
        data.update(dt=20, ambient=100, emissivity=.75)
    elif case == 'invalid':
        data['temperature'][0, 0] = np.nan
        data['weight'][1, 1, 0] = np.inf
        data['weight'][:, 3, 2] = np.nan
        data['ambient'][2, 0] = -300
        data['ambient'][3, 2] = np.inf
        data['emissivity'][4, 1] = 1.1
        data['emissivity'][5, 3] = np.nan
        data['mass'][6, 0] = -1
    elif case == 'disabled':
        data['dt'][0] = 0
        data['emissivity'][1] = 0
        data['ambient'][2] = [450, 480, 210, 210]
        data['exposure'] = batch([1, .5, .5, 1])
        data['exposure'][3] = 0
        data['exposure'][4, 2] = 1.5
        data['area'] = batch([1, 2, 3, 4])
        data['area'][5, 3] = np.nan
        data['temperature'][6, 2] = -1
    elif case == 'tail':
        shift = np.arange(count)[:, None, None] % 4
        data['node_index'][:] = (data['node_index'] + shift) % 4
        data['mass'][:, 1] = rng.uniform(.5, 4, count)
        data['exposure'] = rng.uniform(0, 1, (count, 4)).astype(np.float32)
        data['ambient'][-1] = 1200
    elif case == 'subnormal':
        # particle 3 reaches node 3 through a weight of 2**-140 only: a subnormal node capacity, with a coupling that
        # underflows to 0
        data['weight'][:, 3, 1] = 2.**-140
    elif case == 'subnormal_particle':
        # particle 3, of 2**-136 kg, alone on node 3: a subnormal particle capacity
        data['node_index'][:, 3] = [3, 3, -1]
        data['mass'][:, 3] = 2.**-136
    elif case == 'weak':
        data.update(dt=1e-8, ambient=401, area=1, emissivity=.5)
        data['temperature'].fill(400)
    return data


def _compiled(kernel, data, folder):
    from neuron_sim.mpm.thermal.mpm_radiative_boundary import kernel as radiation
    from tests.support import compiled

    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert len(outputs) == len(kernel.writes)
        for mask in outputs[-2:]:
            assert mask.dtype == np.int32 and np.isin(mask, [0, 1]).all()
        chunks.append(outputs)
    assert len(chunks) == (data.nenv + 127) // 128
    arrays = []
    for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
        host = getattr(data, name)
        raw = np.concatenate(parts).reshape(128 * len(chunks), *host.shape[1:])[:data.nenv]
        arrays.append(raw.astype(bool) if host.dtype == bool else raw)
    return radiation.RadiativeBoundary(*arrays)


def _kernel_check(actual, expected, inputs):
    assert actual._fields == expected._fields
    scales = {'external_heat': abs(expected.boundary_heat.astype(float)).sum(axis=1),
              'particle_heat': abs(expected.slot_heat.astype(float)).sum(axis=2),
              'grid_enthalpy_new': abs(expected.grid_enthalpy.astype(float)) + abs(expected.boundary_heat),
              'particle_enthalpy': abs(expected.particle_enthalpy.astype(float) - expected.particle_heat)
              + abs(expected.particle_heat)}
    worst = (0., '')
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.dtype == ref.dtype and got.shape == ref.shape, name
        if ref.dtype == bool:
            np.testing.assert_array_equal(got, ref, err_msg=name)
            continue
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(got[~finite], ref[~finite], err_msg=name)
        assert np.isfinite(got[finite]).all(), name
        scale = scales.get(name, abs(ref.astype(float)))
        rounds = 32 if name in ('boundary_heat', 'slot_heat', 'particle_heat', 'external_heat') else 1
        ratio = abs(got[finite].astype(float) - ref[finite]) / (LIMIT * rounds * (scale[finite] + 1))
        worst = max(worst, (float(ratio.max(initial=0)), name))
        assert worst[0] <= 1, worst
        if name == 'particle_temperature':
            fixed = expected.particle_heat == 0
            np.testing.assert_array_equal(got[fixed].view(np.uint32), inputs['temperature'][fixed].view(np.uint32))
        elif name in ('grid_temperature_new', 'grid_enthalpy_new'):
            fixed = expected.boundary_heat == 0
            old = getattr(actual, name.removesuffix('_new'))
            np.testing.assert_array_equal(got[fixed].view(np.uint32), old[fixed].view(np.uint32))
        else:
            zero = ref == 0
            np.testing.assert_array_equal(got[zero].view(np.uint32), ref[zero].view(np.uint32), err_msg=name)


def test_reference_subnormal_particle_capacity():
    """A capacity at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``): the particle of
    2**-136 kg keeps its temperature and scatters nothing. The kernel's reciprocal of that capacity was inf, and so
    was the particle's new temperature; of the node capacity plus coupling (case 'subnormal'), NaN. test_boundary's
    'subnormal' cases check the device (2026-12-28)."""
    inputs = _kernel_case(7, 'subnormal_particle', 0)
    result = numpy_ref.run(**inputs)
    np.testing.assert_array_equal(result.slot_heat[:, 3], 0)
    np.testing.assert_array_equal(result.particle_temperature[:, 3], inputs['temperature'][:, 3])
    np.testing.assert_array_equal(result.grid_capacity[:, 3], 0)
    for name, field in zip(result._fields, result, strict=True):
        assert np.isfinite(field).all(), name


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'count'), [('shared', 1), ('inactive', 7), ('limited', 1), ('invalid', 7),
                                            ('disabled', 7), ('weak', 1), ('reverse', 7), ('tail', 129),
                                            ('subnormal', 7), ('subnormal_particle', 7)])
def test_boundary(level, case, count, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.thermal.mpm_radiative_boundary import kernel as radiation

    previous = None
    for frame in range(2 if case == 'reverse' else 1):
        inputs = _kernel_case(count, case, frame)
        if previous is not None:
            inputs['temperature'] = previous.particle_temperature
        expected = numpy_ref.run(**inputs)
        with monkeypatch.context() as guard:
            guard.setattr(numpy_ref, 'run', lambda *args, **kwargs: pytest.fail('device invoked the NumPy reference'))
            model, data = radiation.prepare(**inputs)
            if not frame:
                program = radiation.build(model)
                assert program.sbuf_peak <= _conv.CAPACITY
            if level == 'trn2':
                actual = _compiled(program, data, tmp_path / str(frame))
            elif case == 'reverse':
                result = program.simulate(data)
                actual = radiation.RadiativeBoundary(*(getattr(result, name) for name in program.writes))
            elif case == 'tail':
                result, info = _conv.run_segment(model, data, radiation.BINDING.segment)
                assert info['executed'] == 'simulator'
                assert info['instructions']['DMA'] == 2 * program.instructions['DMA']
                actual = radiation.RadiativeBoundary(*(getattr(result, name) for name in program.writes))
            else:
                actual = radiation.run(**inputs)
        _kernel_check(actual, expected, inputs)
        previous = actual
        if case == 'reverse':
            assert (actual.external_heat < 0).all() if frame else (actual.external_heat > 0).all()
        elif case == 'limited':
            assert actual.particle_heat[0, 0] == 0 and actual.external_heat[0] < 0
        elif case == 'weak':
            assert (actual.boundary_heat > 0).all()
        elif case == 'shared':
            np.testing.assert_array_equal(actual.grid_capacity, [[8, 10, 1.5, 1.5]])
            np.testing.assert_array_equal(actual.grid_temperature, [[450, 480, 210, 210]])
