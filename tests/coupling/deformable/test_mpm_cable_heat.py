"""Independent dense transfer matrices for particle/grid/cable thermal contact.

Validate every particle/cable heat output in NKI and in the lowered trn2 program.
"""

from math import dist, prod
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.deformable.mpm_cable_heat.reference import CableHeat, exchange
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_case(dtype, batch=1):
    def rows(values, kind=dtype):
        return np.repeat(np.array([values], kind), batch, axis=0)

    return dict(
        mass=rows([2, 1, 2, 4, 0, 1]), specific_heat=rows([2, 4, 1, 1, 2, 0]),
        temperature=rows([8, 24, 12, 35, 48, -0.]), valid=rows([1, 1, 1, 0, 1, 1], bool),
        node_index=rows([[0, 1, 1], [1, 2, -1], [3, 4, 3], [99]*3, [-1]*3, [-1]*3], int),
        weight=rows([[2, 1, 1], [1, 1, 9], [1, -1, 1], [1]*3, [1]*3, [1]*3]),
        neighbor_valid=rows([[1]*3, [1, 1, 0], [1]*3, [1]*3, [1]*3, [1]*3], bool),
        grid_shape=(5, 1, 1), position=rows([[0, 0, 0], [2, 0, 0], [2, 1, 0], [5, 5, 5]]),
        cable_capacity=rows([1, 4, 2, 0]), cable_temperature=rows([4, 12, 32, -0.]),
        edges=np.array([[0, 1], [1, 2]]), sample_edge=np.array([0, 0, 1]),
        coordinate=rows([.25, .75, .5]), length_fraction=rows([.5, .5, .75]),
        sample_index=rows([[0, 1, 4], [1, 2, 2], [1, 3, -1]], int),
        sample_weight=rows([[1, 1, 4], [2, 1, 1], [1, 3, 9]]),
        sample_neighbor_valid=rows([[1]*3, [1]*3, [1, 1, 0]], bool), sample_valid=rows([1, 1, 1], bool),
        resistance=rows([1, 2, 4]), dt=np.full(batch, .25, dtype),
    )


def _matrix(case, env):
    def field(name):
        return case[name][env].astype(float)

    count = prod(case['grid_shape'])

    def interpolation(indices, weights, masks, enabled, occupied):
        matrix = np.zeros((len(enabled), count))
        for row in np.flatnonzero(enabled):
            for col in np.flatnonzero(occupied):
                slots = masks[row] & (indices[row] == col)
                matrix[row, col] = np.maximum(weights[row, slots], 0).sum()
            if matrix[row].sum():
                matrix[row] /= matrix[row].sum()
        return matrix

    capacity = field('mass') * field('specific_heat')
    particles = field('temperature')
    scatter = interpolation(case['node_index'][env], field('weight'), case['neighbor_valid'][env],
                            case['valid'][env] & (capacity > 0), np.ones(count, bool)).T
    grid = scatter @ capacity
    inverse = np.diag([1 / value if value else 0 for value in grid])
    initial = inverse @ scatter @ (capacity * particles)
    cable = field('cable_temperature')
    nodes = field('cable_capacity')
    endpoint = np.zeros((len(case['sample_edge']), len(nodes)))
    lengths = np.zeros(len(endpoint))
    position = field('position')
    for row, edge in enumerate(case['sample_edge']):
        first, last = case['edges'][edge]
        ratio = float(case['coordinate'][env, row])
        endpoint[row, first] += 1 - ratio
        endpoint[row, last] += ratio
        lengths[row] = dist(position[first], position[last])
    lengths *= field('length_fraction')
    enabled = case['sample_valid'][env] & (lengths > 0) & ~np.any(endpoint[:, nodes <= 0] > 0, axis=1)
    gather = interpolation(case['sample_index'][env], field('sample_weight'), case['sample_neighbor_valid'][env],
                           enabled, grid > 0)
    difference = np.column_stack((gather, -endpoint))
    gain = np.diag(lengths * float(case['dt'][env]) / field('resistance') * (gather.sum(axis=1) > 0))
    state = np.concatenate((initial, cable))
    flow = gain @ difference @ state
    change = -difference.T @ gain @ difference @ state
    updated = particles + scatter.T @ inverse @ change[:count]
    final = cable + np.diag([1 / value if value else 0 for value in nodes]) @ change[count:]
    return (endpoint @ position, gather @ grid, gather @ initial, flow, grid, initial, change[:count],
            change[count:], updated, final)


def _check(case, exact=True):
    batch = len(case['mass'])
    expected = tuple(map(np.stack, zip(*(_matrix(case, env) for env in range(batch)), strict=True)))
    for value in case.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    result = exchange(**case)
    ratios = []
    for actual, reference in zip(result, expected, strict=True):
        assert actual.dtype == case['mass'].dtype
        assert actual.shape == reference.shape
        if exact:
            np.testing.assert_array_equal(actual, reference)
        else:
            ratios.append(np.max(abs(actual - reference) / (abs(reference) + 1)))
    capacities = np.column_stack((case['mass'].astype(float) * case['specific_heat'], case['cable_capacity']))
    before = np.column_stack((case['temperature'], case['cable_temperature'])).astype(float)
    after = np.column_stack((result.particle_temperature, result.cable_temperature)).astype(float)
    residual = abs(((after - before) * capacities).sum(axis=1))
    if exact:
        np.testing.assert_array_equal(residual, 0)
    else:
        final = np.column_stack(expected[-2:])
        scale = ((abs(final) + abs(before)) * capacities).sum(axis=1) + 1
        ratios.append(np.max(residual / scale))
        maximum = max(ratios) / (16 * np.finfo(np.float32).eps)
        assert maximum <= 1
    return result


@pytest.mark.parametrize('batch', [1, 7, 129])
def test_shared_contacts(dtype, batch):
    case = _reference_case(dtype, batch)
    case['temperature'][:, 1] += np.arange(batch) % 13
    case['sample_valid'][1::3, 1] = False
    case['resistance'][2::5, 2] = np.inf
    result = _check(case)
    np.testing.assert_array_equal(result.sample_heat[0], [1.5, 1.25, -0.421875])
    assert result.node_heat[0, 1] != 0
    assert result.grid_heat_change[0, 1] != 0


def test_nondyadic_float32():
    rng = np.random.default_rng(31)
    case = _reference_case(np.float32, 129)
    for key in ('mass', 'specific_heat', 'weight', 'sample_weight', 'resistance', 'position', 'cable_capacity'):
        case[key] *= rng.uniform(.75, 1.25, case[key].shape)
    case['coordinate'][:] = rng.random(case['coordinate'].shape)
    case['dt'][:] = rng.uniform(.01, .15, 129)
    _check(case, exact=False)


def test_uniform_temperature_with_fractional_weights(dtype):
    case = _reference_case(dtype, 129)
    rng = np.random.default_rng(31)
    for key in ('mass', 'specific_heat', 'weight', 'sample_weight', 'coordinate'):
        case[key] *= rng.uniform(.75, 1.25, case[key].shape)
    case['temperature'][:] = case['cable_temperature'][:] = 37
    result = exchange(**case)
    np.testing.assert_array_equal(result.sample_temperature, 37)
    np.testing.assert_array_equal(result.sample_heat, 0)
    np.testing.assert_array_equal(result.particle_temperature, 37)
    np.testing.assert_array_equal(result.cable_temperature, 37)


def test_endpoint_and_inactive_material(dtype):
    case = _reference_case(dtype)
    case['coordinate'][:] = [0, 1, 1]
    case['cable_capacity'][:, 1] = 0
    case['valid'][:, 1] = False
    result = _check(case)
    np.testing.assert_array_equal(result.sample_heat, [[1, 0, (11 - 32) * .75 * .25 / 4]])
    np.testing.assert_array_equal(result.particle_temperature[:, 1], 24)


@pytest.mark.parametrize('mode', ['empty', 'inactive', 'insulated', 'disabled', 'collapsed', 'zero_dt',
                                  'detached', 'unsupported', 'isothermal', 'no_capacity'])
def test_reference_no_exchange(dtype, mode):
    case = _reference_case(dtype)
    if mode == 'empty':
        case['grid_shape'] = (0, 1, 1)
        case['neighbor_valid'][:] = case['sample_neighbor_valid'][:] = False
    elif mode == 'inactive':
        case['valid'][:] = False
    elif mode == 'insulated':
        case['resistance'][:] = np.inf
    elif mode == 'disabled':
        case['sample_valid'][:] = False
        case['sample_index'][:] = -1
    elif mode == 'collapsed':
        case['position'][:] = 0
    elif mode == 'zero_dt':
        case['dt'][:] = 0
    elif mode == 'detached':
        case['length_fraction'][:] = 0
    elif mode == 'unsupported':
        case['sample_index'][:] = 4
    elif mode == 'isothermal':
        case['temperature'][:] = case['cable_temperature'][:] = 7
    else:
        case['cable_capacity'][:, 1] = 0
    result = _check(case)
    np.testing.assert_array_equal(result.sample_heat, 0)
    assert result.particle_temperature.tobytes() == case['temperature'].tobytes()
    assert result.cable_temperature.tobytes() == case['cable_temperature'].tobytes()


def test_reference_cross_cells(dtype):
    case = _reference_case(dtype)
    case['sample_valid'][:, 1:] = False
    case['coordinate'][:, 0] = .5
    for offset, length in [(0, 1), (1, 2), (2, 1)]:
        case['position'] = np.array([[[offset, 0, 0], [offset + length, 0, 0], [3, 1, 0], [0, 0, 0]]], dtype)
        location = offset + length / 2
        left = int(location)
        case['sample_index'] = np.array([[[left, left + 1, -1]] * 3])
        case['sample_weight'] = np.array([[[left + 1 - location, location - left, 0]] * 3], dtype)
        result = _check(case)
        assert result.sample_position[0, 0, 0] == location
        assert result.sample_heat[0, 0] != 0
        case['temperature'] = result.particle_temperature
        case['cable_temperature'] = result.cable_temperature


@pytest.mark.parametrize('key', ['node_index', 'sample_index'])
def test_bad_live_address(dtype, key):
    case = _reference_case(dtype)
    case[key][0, 0, 0] = -1
    with pytest.raises(IndexError, match='outside grid'):
        exchange(**case)


def _kernel_case(nenv):
    def rows(values, dtype=np.float32):
        return np.repeat(np.array([values], dtype), nenv, axis=0)

    env = np.arange(nenv)
    temperature = rows([10, 26, 14, -0., 47, 0])
    temperature[:, 1] += env % 11
    return dict(
        mass=rows([2, 1, 2, 4, 0, 1]), specific_heat=rows([2, 4, 1, 1, 2, 0]),
        temperature=temperature, valid=rows([1, 1, 1, 0, 1, 1], bool), grid_shape=(5, 1, 1),
        node_index=rows([[0, 1, 1], [1, 2, -1], [3, 4, 3], [99]*3, [-1]*3, [-1]*3], np.int32),
        weight=rows([[2, 1, 1], [1, 1, 9], [1, -1, 1], [1]*3, [1]*3, [1]*3]),
        neighbor_valid=rows([[1]*3, [1, 1, 0], [1]*3, [1]*3, [1]*3, [1]*3], bool),
        position=rows([[0, 0, 0], [2, 0, 0], [2, 1, 0], [5, 5, 5]]),
        cable_capacity=rows([1, 4, 2, 0]), cable_temperature=rows([4, 12, 32, -0.]),
        edges=np.array([[0, 1], [1, 2]]), sample_edge=np.array([0, 0, 1]),
        coordinate=rows([.25, .75, .5]), length_fraction=rows([.5, .5, .75]),
        sample_index=rows([[0, 1, 4], [1, 2, 2], [1, 3, -1]], np.int32),
        sample_weight=rows([[1, 1, 4], [2, 1, 1], [1, 3, 9]]),
        sample_neighbor_valid=rows([[1]*3, [1]*3, [1, 1, 0]], bool), sample_valid=rows([1]*3, bool),
        resistance=rows([1, 2, 4]), dt=np.full(nenv, .125, np.float32))


def _compiled(kernel, data, folder):
    from nki import _config

    from tests.support.compiled import compile_trn2

    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        path = folder / str(batch)
        path.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (path / 'log-neuron-cc.txt').read_text()
        stats = resources(path)
        assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
        chunks.append(dict(zip(kernel.output_names, outputs, strict=True)))
    width = 128 * kernel.G
    assert len(chunks) == (data.nenv + width - 1) // width
    result = {}
    for name in kernel.writes:
        host = getattr(data, name)
        if not host.size:
            assert name not in kernel.output_names
            result[name] = host.copy()
            continue
        physical = np.concatenate([chunk[name] for chunk in chunks]).reshape(-1, *host.shape[1:])
        padding = physical[data.nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(physical[0], padding.shape))
        result[name] = physical[:data.nenv]
    return data.replace(**result)


def _compare(result, expected, inputs):
    errors = {}
    for name in CableHeat._fields:
        actual, reference = getattr(result, name), getattr(expected, name)
        assert actual.dtype == reference.dtype == np.float32
        assert actual.shape == reference.shape
        assert np.isfinite(actual).all()
        diff = np.abs(actual.astype(np.float64) - reference)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(reference.astype(float)))
        errors[name] = float(np.max(diff / bound, initial=0))
        if name in ('grid_capacity', 'sample_capacity'):
            np.testing.assert_array_equal(actual > 0, reference > 0)
        if name in ('particle_temperature', 'cable_temperature'):
            initial = inputs['temperature' if name == 'particle_temperature' else name]
            unchanged = reference == initial
            assert actual[unchanged].tobytes() == initial[unchanged].tobytes()
    assert max(errors.values()) <= 1, errors
    for prefix in ('grid', 'sample'):
        empty = getattr(expected, prefix + '_capacity') == 0
        for suffix in ('_capacity', '_temperature', '_heat_change' if prefix == 'grid' else '_heat'):
            name = prefix + suffix
            assert getattr(result, name)[empty].tobytes() == getattr(expected, name)[empty].tobytes()


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.coupling.deformable.mpm_cable_heat import kernel as mpm_cable_heat
    from neuron_sim.runtime import conv as _conv

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    programs = {}

    def check(case, frame=0, groups=1):
        model, data = mpm_cable_heat.prepare(**case)
        if (model, groups) not in programs:
            programs[model, groups] = mpm_cable_heat.build(model, G=groups)
        kernel = programs[model, groups]
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        assert kernel.writes == CableHeat._fields
        expected = exchange(**case)
        if request.param == 'nki':
            actual = kernel.simulate(data)
        else:
            actual = _compiled(kernel, data, tmp_path / str(frame))
        _compare(actual, expected, case)
        return actual

    return check


def _subnormal_case():
    """Particle 2, of 2**-136 kg, alone on node 3: a subnormal node capacity that sample 2 reaches."""
    case = _kernel_case(7)
    case['mass'][:, 2] = 2.**-136
    return case


def test_reference_subnormal_node_capacity():
    """A node whose capacity is at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``):
    samples skip it, and its particle keeps its temperature. The kernel's reciprocal of that capacity was inf, and the
    node's temperature NaN; test_subnormal_node_capacity checks the device (2026-12-28)."""
    case = _subnormal_case()
    result = exchange(**case)
    assert (0 < result.grid_capacity[:, 3]).all() and (result.grid_capacity[:, 3] <= np.finfo(np.float32).tiny).all()
    np.testing.assert_array_equal(result.grid_temperature[:, 3], 0)
    np.testing.assert_array_equal(result.particle_temperature[:, 2], case['temperature'][:, 2])
    assert (result.sample_heat[:, 2] != 0).all()
    for name in CableHeat._fields:
        assert np.isfinite(getattr(result, name)).all(), name


@pytest.mark.simulator
def test_subnormal_node_capacity(run):
    case = _subnormal_case()
    result = run(case)
    np.testing.assert_array_equal(result.particle_temperature[:, 2], case['temperature'][:, 2])


@pytest.mark.simulator
def test_shared_endpoints(run):
    result = run(_kernel_case(1))
    assert result.sample_heat[0, 0] > 0 > result.sample_heat[0, 2]
    assert result.node_heat[0, 1] != 0 and result.grid_heat_change[0, 1] != 0


@pytest.mark.simulator
def test_single_contact_energy(run):
    case = _kernel_case(1)
    for name in ('mass', 'specific_heat', 'temperature', 'valid'):
        case[name] = case[name][:, :1]
    for name in ('node_index', 'weight', 'neighbor_valid', 'sample_index', 'sample_weight', 'sample_neighbor_valid'):
        case[name] = case[name][:, :1, :1]
    case.update(grid_shape=(1, 1, 1), sample_edge=np.array([0]), coordinate=.25, length_fraction=1.,
                resistance=1., sample_valid=True, dt=.25)
    result = run(case)
    tolerance = 16 * np.finfo(np.float32).eps
    np.testing.assert_allclose(result.sample_heat, [[2.]], rtol=0, atol=tolerance)
    np.testing.assert_allclose(result.node_heat, [[1.5, .5, 0, 0]], rtol=0, atol=tolerance)
    np.testing.assert_allclose(result.particle_temperature, [[9.5]], rtol=0, atol=tolerance)
    np.testing.assert_allclose(result.cable_temperature, [[5.5, 12.125, 32, 0]], rtol=0, atol=tolerance)


@pytest.mark.simulator
def test_reversed_edge_and_distinct_widths(run):
    case = _kernel_case(7)
    case['edges'] = np.array([[2, 0], [1, 0], [0, 2]])
    case['sample_edge'] = np.array([1, 2, 0])
    for name in ('sample_index', 'sample_weight', 'sample_neighbor_valid'):
        case[name] = case[name][:, :, :2]
    case['coordinate'] = [.5, .25, .75]
    case['dt'] = .0625
    case.pop('sample_valid')
    case['specific_heat'][::2, 1] = -1
    result = run(case)
    assert np.all(result.node_heat[:, 0] != 0)


@pytest.mark.simulator
def test_tail_and_moving_stencils(run):
    case = _kernel_case(129)
    env = np.arange(129)
    case['sample_valid'][1::3, 1] = False
    case['resistance'][2::5, 2] = np.inf
    case['node_index'][:, 0, 0] = env % 4
    case['sample_index'][:, 0, 0] = env % 5
    case['position'][:, 1, 0] += env / 128
    case['dt'][::7] = 0
    result = run(case)
    assert result.sample_heat[128, 0] != result.sample_heat[0, 0]


@pytest.mark.simulator
def test_fractional_geometry(run):
    case = _kernel_case(17)
    rng = np.random.default_rng(131)
    for name in ('mass', 'specific_heat', 'weight', 'sample_weight', 'resistance', 'cable_capacity'):
        case[name] *= rng.uniform(.75, 1.25, case[name].shape)
    case['position'] += rng.uniform(-.4, .4, case['position'].shape)
    case['coordinate'][:] = rng.random(case['coordinate'].shape)
    case['dt'][:] = rng.uniform(.01, .12, 17)
    run(case, groups=2)


@pytest.mark.simulator
def test_kernel_cross_cells(run):
    case = _kernel_case(7)
    case['sample_valid'][:, 1:] = False
    case['coordinate'][:, 0] = .5
    for frame, (offset, length) in enumerate([(0, 1), (1, 2), (2, 1)]):
        case['position'][:, :2, 0] = [offset, offset + length]
        location = offset + length / 2
        left = int(location)
        case['sample_index'][:, 0] = [left, left + 1, -1]
        case['sample_weight'][:, 0] = [left + 1 - location, location - left, 0]
        result = run(case, frame)
        assert np.all(result.sample_heat[:, 0] != 0)
        case.update(temperature=result.particle_temperature, cable_temperature=result.cable_temperature)


@pytest.mark.simulator
def test_endpoint_exemptions(run):
    case = _kernel_case(7)
    case['coordinate'][:] = [0, 1, 1]
    case['cable_capacity'][:, 1] = 0
    case['valid'][:, 1] = False
    case['weight'][:, 3] = np.nan
    case['sample_index'][:, 1] = -1
    result = run(case)
    np.testing.assert_array_equal(result.sample_capacity[0] > 0, [True, False, True])


@pytest.mark.simulator
@pytest.mark.parametrize('mode', ['empty', 'unsupported', 'insulated', 'collapsed', 'isothermal'])
def test_kernel_no_exchange(run, mode):
    case = _kernel_case(7)
    if mode == 'empty':
        case['grid_shape'] = (0, 1, 1)
        case['neighbor_valid'][:] = case['sample_neighbor_valid'][:] = False
    elif mode == 'unsupported':
        case['sample_index'][:] = 4
    elif mode == 'insulated':
        case['resistance'] = np.inf
    elif mode == 'collapsed':
        case['position'][:, 1] = case['position'][:, 0]
        case['length_fraction'][:, 2] = 0
    else:
        case['temperature'][:] = case['cable_temperature'][:] = 37
        case['weight'][:, 0, 0] = .7
    result = run(case)
    np.testing.assert_array_equal(result.sample_heat, 0)
    assert result.grid_heat_change.tobytes() == np.zeros_like(result.grid_heat_change).tobytes()
    assert result.node_heat.tobytes() == np.zeros_like(result.node_heat).tobytes()
    assert result.particle_temperature.tobytes() == case['temperature'].tobytes()
    assert result.cable_temperature.tobytes() == case['cable_temperature'].tobytes()
