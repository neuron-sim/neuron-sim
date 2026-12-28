"""Closed two-capacity balances and an independent nodal backward Euler solve.

Exercise the same raw interface states in both NKI execution modes.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.thermal.mpm_gap_conductance import reference as numpy_ref
from neuron_sim.mpm.thermal.mpm_gap_conductance.reference import run


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.fixture(scope='module', autouse=True)
def ratios():
    maxima = {np.float32: 0., np.float64: 0.}
    yield maxima


def check(ratios, actual, reference, scale=None):
    kind = actual.dtype.type
    expected = np.broadcast_to(np.asarray(reference, dtype=np.float64), actual.shape)
    np.testing.assert_array_equal(np.isposinf(actual), np.isposinf(expected))
    finite = np.isfinite(expected)
    magnitude = abs(expected) if scale is None else np.broadcast_to(scale, actual.shape)
    bound = 16 * float(np.finfo(kind).eps) * (magnitude[finite] + 1)
    ratio = abs(actual[finite].astype(np.float64) - expected[finite]) / bound
    ratios[kind] = max(ratios[kind], float(ratio.max(initial=0)))
    assert np.all(ratio <= 1), ratio.max()


def pair(dtype):
    return dict(mass=np.array([[2, 1]], dtype), specific_heat=np.array([[1, 4]], dtype),
                temperature=np.array([[40, 10]], dtype), material=np.array([[0, 1]]),
                valid=np.ones((1, 2), bool), node_index=np.zeros((1, 2, 1), int),
                weight=np.ones((1, 2, 1), dtype), neighbor_valid=np.ones((1, 2, 1), bool),
                grid_shape=(1, 1, 1), nmaterial=2, interface=np.array([[[[0, 0], [0, 1]]]]),
                gap=2, area=2, gap_conductivity=4, contact_coefficient=8,
                thickness=[1, 3], conductivity=[2, 4], dt=0.5)


@pytest.mark.parametrize('gap, surface', [(2, 0.25), (1, 0.125), (0, 0.0625), (-3, 0.0625)])
@pytest.mark.parametrize('reverse', [False, True])
def test_two_capacities(dtype, ratios, gap, surface, reverse):
    data = pair(dtype)
    data['gap'] = gap
    if reverse:
        data['temperature'] = data['temperature'][:, ::-1]
    result = run(**data)
    assert all(field.dtype == dtype for field in result)
    np.testing.assert_array_equal(result.interface_resistance, surface)
    np.testing.assert_array_equal(result.material_resistance, [[[0.25, 0.375]]])
    resistance = surface + 0.625
    check(ratios, result.conductance, 1 / resistance)
    hot, cold = data['temperature'][0].astype(float)
    heat = (hot - cold) / (resistance / 0.5 + 1 / 2 + 1 / 4)
    check(ratios, result.interface_heat, heat)
    check(ratios, result.grid_enthalpy_new, [2 * hot - heat, 4 * cold + heat])
    check(ratios, result.particle_temperature, [hot - heat / 2, cold + heat / 4])
    check(ratios, result.particle_enthalpy, [2 * hot - heat, 4 * cold + heat])


@pytest.mark.parametrize('changes', [dict(area=0), dict(gap_conductivity=0), dict(gap=0, contact_coefficient=0),
                                     dict(conductivity=[2, 0]), dict(dt=0), dict(interface_valid=False),
                                     dict(valid=np.array([[False, True]])), dict(material=np.array([[0, 0]])),
                                     dict(interface=np.zeros((1, 1, 2, 2), int)),
                                     dict(interface=np.empty((1, 0, 2, 2), int))])
def test_no_transfer(dtype, changes):
    data = pair(dtype) | changes
    result = run(**data)
    np.testing.assert_array_equal(result.interface_heat, 0)
    if data['dt']:
        np.testing.assert_array_equal(result.conductance, 0)
    np.testing.assert_array_equal(result.grid_enthalpy, result.grid_enthalpy_new)
    np.testing.assert_array_equal(result.grid_temperature, result.grid_temperature_new)
    np.testing.assert_array_equal(result.particle_temperature, data['temperature'])


def test_isothermal(dtype):
    data = pair(dtype)
    data['temperature'].fill(12)
    result = run(**data)
    assert result.conductance.item() > 0
    np.testing.assert_array_equal(result.interface_heat, 0)
    np.testing.assert_array_equal(result.particle_temperature, 12)


def test_open_close_cycle(dtype, ratios):
    data = pair(dtype) | dict(thickness=0, conductivity=0, gap_conductivity=0)
    for gap in (1, 0, -1, 2, -2, 1):
        data['gap'] = gap
        before = data['temperature'].astype(float)
        result = run(**data)
        if gap > 0:
            np.testing.assert_array_equal(result.particle_temperature, before)
            np.testing.assert_array_equal(result.interface_heat, 0)
        else:
            heat = (before[0, 0] - before[0, 1]) / (1 / 8 + 0.75)
            check(ratios, result.interface_heat, heat)
            check(ratios, result.particle_temperature, before + [-heat / 2, heat / 4])
        check(ratios, result.particle_enthalpy.sum(axis=1), 120)
        data['temperature'] = result.particle_temperature


def test_masked_slots(dtype):
    data = pair(dtype)
    data['interface'].fill(-99)
    data['node_index'].fill(99)
    data['material'].fill(-1)
    data['mass'][0, 0] = 0
    data['specific_heat'][0, 1] = 0
    result = run(**data, interface_valid=False)
    np.testing.assert_array_equal(result.grid_capacity, 0)
    np.testing.assert_array_equal(result.grid_temperature_new, 0)
    np.testing.assert_array_equal(result.particle_temperature, data['temperature'])


def test_missing_material(dtype):
    data = pair(dtype)
    data['valid'].fill(False)
    with np.errstate(all='raise'):
        result = run(**(data | dict(area=np.inf, conductivity=0, gap=np.nan)))
    np.testing.assert_array_equal(result.interface_resistance, np.inf)
    np.testing.assert_array_equal(result.material_resistance, np.inf)
    np.testing.assert_array_equal(result.conductance, 0)
    np.testing.assert_array_equal(result.grid_enthalpy_new, 0)
    np.testing.assert_array_equal(result.particle_temperature, data['temperature'])


@pytest.mark.parametrize('field', ['node_index', 'material', 'interface'])
def test_bad_address(dtype, field):
    data = pair(dtype)
    data[field].flat[0] = -1
    with pytest.raises(IndexError):
        run(**data)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_network(dtype, ratios, count):
    rng = np.random.default_rng(56)

    def sample(width):
        return rng.uniform(0.5, 2, (count, width)).astype(dtype)

    def repeat(values):
        return np.repeat(np.array(values)[None], count, axis=0)

    mass, specific, temperature = sample(5), sample(5), sample(5)
    slots = repeat([[0, 1, 0], [0, 1, 99], [1, 1, 0], [0, 0, 1], [99, 99, 99]])
    weights = repeat([[1, 2, 1], [3, 1, 8], [1, 2, -1], [1, 0, 0], [0, 0, 0]]).astype(dtype)
    interface = repeat([[[0, 0], [0, 1]], [[0, 1], [1, 0]], [[1, 0], [1, 1]],
                        [[1, 1], [0, 0]], [[0, 1], [0, 0]]])
    gap = sample(5) * [1., -1., 1., -1., 1.]
    gap = gap.astype(dtype)
    area, gas, contact, dt = sample(5), sample(5), sample(5), sample(1).ravel()
    result = run(mass, specific, temperature, repeat([0, 1, 0, 1, -1]), np.ones_like(mass, bool),
                 slots, weights, slots != 99, (2, 1, 1), 2, interface, gap, area, gas, contact,
                 [0.5, 1], [2, 2], dt)
    assert all(field.dtype == dtype for field in result)
    mapping = np.array([[0.5, 0, 0.5, 0], [0, 0.75, 0, 0.25], [0, 0, 1, 0],
                        [0, 1, 0, 0], [0, 0, 0, 0]])
    for env in range(count):
        particle = mass[env].astype(float) * specific[env]
        start = temperature[env].astype(float)
        capacity = mapping.T @ particle
        enthalpy = mapping.T @ (particle * start)
        initial = enthalpy / capacity
        distance, size, medium, film = (field[env].astype(float) for field in (gap, area, gas, contact))
        surface = np.where(distance > 0, distance / medium, 1 / film)
        conductance = size / (surface + 0.75)
        step = float(dt[env])
        matrix = np.diag(capacity)
        pairs = [(0, 1), (1, 2), (2, 3), (3, 0), (1, 0)]
        for (left, right), value in zip(pairs, conductance, strict=True):
            matrix[left, left] += step * value
            matrix[right, right] += step * value
            matrix[left, right] -= step * value
            matrix[right, left] -= step * value
        final = np.linalg.solve(matrix, enthalpy)
        updated = start + mapping @ (final - initial)
        differences = np.array([final[left] - final[right] for left, right in pairs])
        check(ratios, result.interface_heat[env], step * conductance * differences)
        check(ratios, result.interface_resistance[env], surface / size)
        check(ratios, result.material_resistance[env], [0.25, 0.5] / size[:, None])
        check(ratios, result.conductance[env], conductance)
        for field, expected in ((result.grid_capacity, capacity), (result.grid_enthalpy, enthalpy),
                                (result.grid_temperature, initial), (result.grid_temperature_new, final),
                                (result.grid_enthalpy_new, capacity * final)):
            check(ratios, field[env].ravel(), expected)
        check(ratios, result.particle_temperature[env], updated)
        check(ratios, result.particle_enthalpy[env], particle * updated)
        assert result.particle_temperature[env, -1] == start[-1]
        for actual, before in ((result.particle_enthalpy, particle * start), (result.grid_enthalpy_new, enthalpy)):
            residual = actual[env].astype(float).sum() - before.sum()
            check(ratios, np.asarray(residual, dtype=dtype), 0, 2 * abs(before).sum())


LIMIT = 16 * np.finfo(np.float32).eps
CASES = [('pair', 1), ('mixed', 7), ('parallel', 7), ('insulated', 7), ('missing', 7),
         ('isothermal', 1), ('zero_step', 7), ('masked', 7), ('empty', 1), ('tail', 129), ('subnormal', 7)]


def _case(case, count):
    def batch(values, dtype=np.float32):
        return np.repeat(np.asarray(values, dtype)[None], count, axis=0)

    if case == 'subnormal':
        # material 1 at the node holds only a particle of 2**-135 kg: a subnormal endpoint capacity (2**-133 J/K)
        data = _case('pair', count)
        data['mass'][:, 1] = 2.**-135
        return data
    if case == 'pair':
        return dict(mass=batch([2, 1]), specific_heat=batch([1, 4]), temperature=batch([40, 10]),
                    material=batch([0, 1], int), valid=batch([1, 1], bool), node_index=batch([[0], [0]], int),
                    weight=batch([[1], [1]]), neighbor_valid=batch([[1], [1]], bool), grid_shape=(1, 1, 1),
                    nmaterial=2, interface=batch([[[0, 0], [0, 1]]], int), gap=2, area=2, gap_conductivity=4,
                    contact_coefficient=8, thickness=[1, 3], conductivity=[2, 4], dt=.5)
    rng = np.random.default_rng(156)
    nodes = batch([[0, 1, 0], [0, 1, -1], [1, 0, 1], [0, 0, 1], [-1, -1, -1]], np.int32)
    data = dict(mass=batch([2, 1, 3, 1, 4]), specific_heat=batch([2, 4, 1, 2, 1]),
                temperature=batch([16, 4, 9, 7, -0.]), material=batch([0, 1, 0, 1, -1], int),
                valid=batch([1, 1, 1, 1, 0], bool), node_index=nodes, neighbor_valid=nodes >= 0,
                weight=batch([[1, 2, 1], [1, 3, 9], [2, -1, 1], [1, 1, 0], [1, 1, 1]]),
                grid_shape=(1, 2, 1), nmaterial=2, interface=batch([[[0, 0], [0, 1]], [[0, 1], [1, 0]],
                                                                  [[1, 0], [1, 1]], [[1, 1], [0, 0]]], int),
                gap=batch([.5, 0, -1, 1]), area=batch([1, 2, 1, 2]), gap_conductivity=batch([2, 0, 0, 1]),
                contact_coefficient=batch([0, 2, 4, 0]), thickness=[.5, 1], conductivity=[1, 2],
                interface_valid=batch([1, 1, 1, 1], bool), dt=rng.uniform(.05, .5, count).astype(np.float32))
    if case in ('mixed', 'tail'):
        data['mass'][:, :4] = rng.uniform(.75, 3, (count, 4))
        data['gap'][1::2] *= -1
        data['interface'][::3, 1] = [[1, 1], [0, 1]]
        data['interface_valid'][2::5, 3] = False
        data['material'][::4, :4] ^= 1
        data['node_index'][1::3, 0, 1] = 0
        data['dt'][0] = 0
    elif case == 'parallel':
        data['interface'][:, 2:] = [[[0, 1], [0, 0]], [[0, 0], [0, 1]]]
        data.update(thickness=[0, 1], conductivity=[0, 2])
    elif case == 'insulated':
        data['area'][:, 0] = 0
        data['contact_coefficient'][:, 1] = 0
        data['gap_conductivity'][:, 3] = 0
        data['conductivity'] = [[1, 2], [1, 2], [1, 0], [1, 2]]
    elif case == 'missing':
        data['mass'][:, 1] = 0
        data['specific_heat'][:, 3] = 0
        data.update(gap=np.nan, area=np.inf)
    elif case == 'isothermal':
        data['temperature'].fill(8)
    elif case == 'zero_step':
        data['dt'].fill(0)
    elif case == 'empty':
        for name in ('interface', 'interface_valid', 'gap', 'area', 'gap_conductivity', 'contact_coefficient'):
            data[name] = data[name][:, :0]
    elif case == 'masked':
        data['interface_valid'][:, 0] = False
        data['interface'][:, 0] = -1
        data['interface'][:, 1, 0] = data['interface'][:, 1, 1]
        data['neighbor_valid'][:, 2] = False
        data['weight'][:, 1, 2] = np.nan
    return data


def _compiled(kernel, state, folder):
    from neuron_sim.mpm.thermal.mpm_gap_conductance import kernel as heat
    from tests.support import compiled

    batches = []
    for index, args in enumerate(kernel.batches(state)):
        artifacts = folder / str(index)
        artifacts.mkdir()
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    assert len(batches) == (state.nenv + 127) // 128
    result = []
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        tail = getattr(state, name).shape[1:]
        result.append(np.concatenate(parts).reshape(-1, *tail)[:state.nenv])
    return heat.GapHeat(*result)


def _check(actual, expected, data):
    assert actual._fields == expected._fields
    np.testing.assert_array_equal(actual.conductance > 0, expected.conductance > 0)
    worst = (0., '')
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(got[~finite], ref[~finite])
        reference = ref[finite].astype(np.float64)
        ratio = abs(got[finite].astype(np.float64) - reference) / (LIMIT * (abs(reference) + 1))
        assert np.all(ratio <= 1), (name, ratio.max())
        worst = max(worst, (float(ratio.max(initial=0)), name))
        unchanged = ref == 0
        if name == 'particle_temperature':
            unchanged |= ref == data['temperature']
        if name == 'particle_enthalpy':
            unchanged |= expected.particle_temperature == data['temperature']
        np.testing.assert_array_equal(got[unchanged].view(np.uint32), ref[unchanged].view(np.uint32), err_msg=name)
    for name in ('enthalpy', 'temperature'):
        old, new = (getattr(actual, 'grid_' + name + suffix) for suffix in ('', '_new'))
        idle = getattr(expected, 'grid_' + name) == getattr(expected, 'grid_' + name + '_new')
        np.testing.assert_array_equal(old[idle].view(np.uint32), new[idle].view(np.uint32))
    original = data['mass'] * data['specific_heat'] * data['temperature']
    for before, after in ((expected.grid_enthalpy, actual.grid_enthalpy_new), (original, actual.particle_enthalpy)):
        terms = before.astype(np.float64).reshape(len(before), -1)
        residual = after.astype(np.float64).reshape(len(before), -1).sum(1) - terms.sum(1)
        assert np.all(abs(residual) <= LIMIT * (1 + 2 * abs(terms).sum(1)))


def test_reference_subnormal_node_capacity():
    """A capacity at or below the smallest normal float32 is missing (``mpm_grid_update.static.held``): the
    interface is inactive and both particles keep their temperatures. The kernel's reciprocal of it was inf, and its
    edge solve returned NaN; test_exchange's 'subnormal' case checks the device (2026-12-28)."""
    data = _case('subnormal', 7)
    result = numpy_ref.run(**data)
    endpoint = result.grid_capacity[..., 1]
    assert (0 < endpoint).all() and (endpoint <= np.finfo(np.float32).tiny).all()
    np.testing.assert_array_equal(result.conductance, 0)
    np.testing.assert_array_equal(result.interface_heat, 0)
    np.testing.assert_array_equal(result.particle_temperature, data['temperature'])
    for field in result:
        assert not np.isnan(field).any()


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'count'), CASES)
def test_exchange(level, case, count, tmp_path, monkeypatch):
    from neuron_sim.mpm.thermal.mpm_gap_conductance import kernel as heat

    data = _case(case, count)
    expected = numpy_ref.run(**data)
    monkeypatch.setattr(numpy_ref, 'run', lambda *args, **kwargs: pytest.fail('kernel invoked the NumPy reference'))
    model, state = heat.prepare(**data)
    kernel = heat.build(model)
    assert kernel.sbuf_peak <= 212984
    if level == 'nki':
        actual = heat.run(**data)
    else:
        output = _compiled(kernel, state, tmp_path)
        actual = heat.unpack(output, data['grid_shape'], data['nmaterial'], data['mass'].shape[1],
                             data['interface'].shape[1])
    _check(actual, expected, data)
    if case == 'pair':
        np.testing.assert_allclose(actual.interface_heat, 12, rtol=LIMIT, atol=LIMIT)
        np.testing.assert_allclose(actual.grid_enthalpy_new, [[[68, 52]]], rtol=LIMIT, atol=LIMIT)


@pytest.mark.simulator
@pytest.mark.parametrize('changes', [dict(area=-1), dict(conductivity=[0, np.inf]), dict(gap=np.nan)])
def test_nki_invalid_parameters(changes):
    from neuron_sim.mpm.thermal.mpm_gap_conductance import kernel as heat

    with pytest.raises(ValueError, match='thermal parameters'):
        heat.run(**(_case('pair', 1) | changes))
