"""Dense transfer matrices and contact compliance for small thermal interfaces.

Exercise the same thermal program through NKI and trn2 instruction simulation.
"""

from itertools import count as counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.coupling.deformable.mpm_fem_heat_exchange.reference import MpmFemHeatExchange, mpm_fem_heat_exchange


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, batch=1):
    def field(values, kind=dtype):
        return np.repeat(np.array([values], kind), batch, axis=0)

    return dict(
        mass=field([1, 2, 3]), specific_heat=field([2, 3, 1]), temperature=field([2, 8, 5]),
        valid=field([True, True, True], bool), node_index=field([[0, 1, -1], [1, 1, 2], [2, 0, 1]], int),
        weight=field([[3, 1, 7], [1, 2, 1], [2, 0, -1]]),
        neighbor_valid=field([[1, 1, 0], [1, 1, 1], [1, 1, 1]], bool),
        grid_position=field([[0, 0, 0], [1, 0, 0], [2, 0, 0]]),
        faces=np.array([[0, 1, 2], [3, 2, 1]]), face_index=field([0, 1, -1], int),
        barycentric=field([[.25, .5, .25], [.5, .25, .25], [0, 0, 0]]),
        fem_position=field([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0]]),
        fem_temperature=field([10, 12, 6, 0]), fem_capacity=field([4, 1, 3, 2]),
        fixed=field([False] * 4, bool), spacing=1, conductance=field([1, 2, 1]), dt=field(.25),
    )


def _inverse(values, floor=0):
    return np.diag([1 / value if value > floor else 0 for value in values])


def _dense(case, env):
    def field(name):
        return case[name][env].astype(float)

    grid = field('grid_position')
    coords = field('fem_position')
    temp = field('temperature')
    solid = field('fem_temperature')
    capacity = field('fem_capacity')
    fixed = case['fixed'][env]
    particle_capacity = field('mass') * field('specific_heat')
    scatter = np.zeros((len(grid), len(temp)))
    for particle, indices in enumerate(case['node_index'][env]):
        if not case['valid'][env, particle] or particle_capacity[particle] <= 0:
            continue
        for slot, node in enumerate(indices):
            if case['neighbor_valid'][env, particle, slot]:
                scatter[node, particle] += max(0, field('weight')[particle, slot])
        total = sum(scatter[:, particle])
        if total:
            scatter[:, particle] /= total
    lumped = scatter @ particle_capacity
    heat = scatter @ (particle_capacity * temp)
    # a node capacity at or below the smallest normal number of the case's dtype is empty
    tiny = np.finfo(case['mass'].dtype).tiny
    initial = _inverse(lumped, tiny) @ heat
    indices = case['face_index'][env]
    binding = np.zeros((len(indices), len(coords)))
    coverage = np.zeros((len(indices), len(grid)))
    for sample, face in enumerate(indices):
        if face == -1:
            continue
        vertices = case['faces'][face]
        binding[sample, vertices] = field('barycentric')[sample]
        if np.any((binding[sample] > 0) & ~fixed & (capacity <= 0)):
            continue
        if np.linalg.matrix_rank(np.diff(coords[vertices], axis=0)) < 2:
            continue
        point = binding[sample] @ coords
        for node, center in enumerate(grid):
            distance = abs(point - center) / case['spacing']
            if lumped[node] > tiny and max(distance) < 1:
                coverage[sample, node] = np.prod(1 - distance)
    strength = coverage * field('conductance')[:, None] * field('dt')
    samples, nodes = np.nonzero(strength)
    incidence = np.hstack((np.eye(len(grid))[nodes], -binding[samples]))
    inverse = _inverse(np.r_[np.where(lumped > tiny, lumped, 0), np.where(fixed, 0, capacity)])
    response = incidence @ inverse @ incidence.T
    difference = -incidence @ np.r_[initial, solid]
    flow = difference * np.minimum(strength[samples, nodes], 1 / response.sum(axis=1))
    exchange = np.zeros_like(coverage)
    exchange[samples, nodes] = flow
    change = incidence.T @ flow
    delta = inverse @ change
    grid_change, fem_heat = np.split(change, [len(grid)])
    grid_delta, fem_delta = np.split(delta, [len(grid)])
    return (lumped, heat, initial, binding @ coords, binding @ solid, coverage, exchange,
            grid_change, heat + grid_change, initial + grid_delta, fem_heat, -fixed.astype(float) * fem_heat,
            solid + fem_delta, temp + scatter.T @ grid_delta)


def _reference_check(actual, expected, scale=None):
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(float) - expected) / bound
    assert np.max(ratio, initial=0) <= 1, ratio


def _verify(case):
    result = mpm_fem_heat_exchange(**case)
    reference = [_dense(case, env) for env in range(len(case['mass']))]
    for actual, values in zip(result, zip(*reference, strict=True), strict=True):
        assert actual.dtype == case['mass'].dtype
        _reference_check(actual, np.stack(values))
    fixed = case['fixed']
    np.testing.assert_array_equal(result.fem_temperature[fixed], case['fem_temperature'][fixed])
    particle = case['mass'].astype(float) * case['specific_heat']
    capacity = case['fem_capacity'].astype(float)
    before = particle * case['temperature']
    solid = capacity * case['fem_temperature']
    after = particle * result.particle_temperature
    final = capacity * result.fem_temperature
    external = np.stack([row[11] for row in reference])
    expected = before.sum(1) + solid.sum(1) + external.sum(1)
    total = (after.sum(1) + final.sum(1)).astype(case['mass'].dtype)
    _reference_check(total, expected, abs(before).sum(1) + abs(solid).sum(1) + abs(external).sum(1))
    return result


@pytest.mark.parametrize('batch', [1, 7, 129])
def test_dense_shared_grid(dtype, batch):
    case = _case(dtype, batch)
    env = np.arange(batch)
    case['temperature'][:, 0] += (env % 9) / 8
    case['fem_temperature'][:, 2] += (env % 13) / 4
    case['fem_position'][:, :, 2] += (env % 6)[:, None] / 8
    case['fixed'][1::3, 1] = True
    case['dt'][2::3] = 32
    result = _verify(case)
    assert result.exchange_heat[0, 0, 1] > 0 > result.exchange_heat[0, 1, 1]


@pytest.mark.parametrize('mode', ['uniform', 'insulated', 'zero_step', 'collapsed', 'unbound'])
def test_reference_no_response(dtype, mode):
    case = _case(dtype)
    if mode == 'uniform':
        case['temperature'][:] = case['fem_temperature'][:] = 7
    elif mode == 'insulated':
        case['conductance'][:] = 0
    elif mode == 'zero_step':
        case['dt'][:] = 0
    elif mode == 'collapsed':
        case['fem_position'][:, :, 1] = 0
    else:
        case['face_index'][:] = -1
    result = _verify(case)
    np.testing.assert_array_equal(result.exchange_heat, 0)
    for name in ('fem_temperature', 'particle_temperature'):
        np.testing.assert_array_equal(getattr(result, name), case[name.removeprefix('particle_')])


def test_truncated_and_zero_capacity(dtype):
    case = _case(dtype, 4)
    case['mass'][0, 0] = 0
    case['specific_heat'][1, 0] = 0
    case['neighbor_valid'][2, 0] = False
    case['valid'][3, 0] = False
    case['node_index'][:, 0] = -7
    case['fem_capacity'][:, 0] = 0
    result = _verify(case)
    np.testing.assert_array_equal(result.grid_capacity[:, 0], 0)
    np.testing.assert_array_equal(result.particle_temperature[:, 0], case['temperature'][:, 0])
    np.testing.assert_array_equal(result.exchange_heat[:, 0], 0)
    np.testing.assert_array_equal(result.fem_temperature[:, 0], case['fem_temperature'][:, 0])
    assert np.all(result.exchange_heat[:, 1, 1] < 0)


def _subnormal_case():
    """Particle 0 reaches node 0 through a weight of 2**-140 only: a subnormal node capacity (about 2**-139 J/K)
    that sample 0 covers."""
    case = _case(np.float32, 7)
    case['weight'][:, 0, 0] = 2.**-140
    return case


def test_reference_subnormal_node_capacity():
    """A node whose capacity is at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``):
    no coverage, no exchange. The kernel's reciprocal of that capacity was inf, and so were the node's temperature and
    exchange; test_subnormal_node_capacity checks the device (2026-12-28)."""
    case = _subnormal_case()
    result = _verify(case)
    assert (0 < result.grid_capacity[:, 0]).all() and (result.grid_capacity[:, 0] <= np.finfo(np.float32).tiny).all()
    np.testing.assert_array_equal(result.coverage[..., 0], 0)
    np.testing.assert_array_equal(result.exchange_heat[..., 0], 0)
    assert (result.exchange_heat[..., 1:] != 0).any()


def test_single_pair_equilibrium(dtype):
    case = _case(dtype)
    case['barycentric'][0, 0] = [1, 0, 0]
    case['conductance'][0] = [100, 0, 0]
    case['weight'][0, 0] = [1, 0, 0]
    case['fem_capacity'][0] = [2, 0, 0, 0]
    result = _verify(case)
    assert result.exchange_heat[0, 0, 0] == 8
    assert result.fem_temperature[0, 0] == result.particle_temperature[0, 0] == 6


def test_shared_pair_limit(dtype):
    case = _case(dtype)
    case['face_index'][:] = 0
    case['barycentric'][:] = [1, 0, 0]
    case['conductance'][:] = 100
    case['weight'][0, 0] = [1, 0, 0]
    case['fem_capacity'][0, 0] = 2
    result = _verify(case)
    assert result.fem_temperature[0, 0] == result.particle_temperature[0, 0] == 6
    _reference_check(result.exchange_heat[0, :, 0], np.full(3, 8 / 3))


def test_nonuniform_stencils(dtype):
    case = _case(dtype)
    case['weight'][0, 0] = [2, 5, 1]
    case['specific_heat'][0] = [1.3, .7, 2.1]
    case['barycentric'][0, 0] = [.2, .3, .5]
    case['fixed'][0, 1] = True
    result = _verify(case)
    assert result.fixed_heat[0, 1] != 0
    np.testing.assert_array_equal(result.fixed_heat[~case['fixed']], 0)


def test_motion_and_grid_rebuild(dtype):
    case = _case(dtype)
    first = _verify(case)
    case['temperature'] = first.particle_temperature
    case['fem_temperature'] = first.fem_temperature
    case['fem_position'][:, :, 2] += .5
    case['node_index'][0, 0, 0] = 1
    second = _verify(case)
    for field in second[:3] + second[7:10]:
        assert field[0, 0] == 0
    np.testing.assert_array_equal(second.coverage[:, :, 1:], first.coverage[:, :, 1:] / 2)
    case['temperature'] = second.particle_temperature
    case['fem_temperature'] = second.fem_temperature
    case['fem_position'][:, :, 2] += .75
    third = _verify(case)
    np.testing.assert_array_equal(third.exchange_heat, 0)
    np.testing.assert_array_equal(third.particle_temperature, second.particle_temperature)


def test_thermostat_reversal(dtype):
    case = _case(dtype)
    case['fixed'][:] = True
    case['fem_capacity'][:] = 0
    for target in [16, 0, 16, 0]:
        case['fem_temperature'][:] = target
        result = _verify(case)
        assert np.sign(result.fixed_heat.sum()) == (1 if target else -1)
        np.testing.assert_array_equal(result.fixed_heat, -result.fem_heat)
        case['temperature'] = result.particle_temperature


def test_wrong_gather_weights(dtype):
    case = _case(dtype)
    result = _verify(case)
    delta = result.grid_change[0] / result.grid_capacity[0]
    wrong = case['temperature'][0, 0] + (delta[0] + 3 * delta[1]) / 4
    with pytest.raises(AssertionError):
        _reference_check(np.array([wrong], dtype), _dense(case, 0)[-1][:1])


@pytest.fixture(scope='module')
def program(request):
    from neuron_sim.coupling.deformable.mpm_fem_heat_exchange import kernel as thermal

    nodes, samples = getattr(request, 'param', (3, 3))
    kernel = thermal.build(faces=_case(np.float32)['faces'], nparticle=3, nneighbor=3,
                           ngrid=nodes, nsample=samples, nfem=4)
    assert kernel.writes == MpmFemHeatExchange._fields
    assert kernel.sbuf_peak <= 212984
    return kernel


def _kernel_check(actual, expected, scale=None):
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    error = abs(actual.astype(float) - expected)
    bound = 16 * np.finfo(np.float32).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = np.max(error / bound)
    assert ratio <= 1, (ratio, actual, expected)
    return float(ratio)


def _balance(case, result, reference):
    particle = case['mass'].astype(float) * case['specific_heat']
    solid = case['fem_capacity'].astype(float)
    before = particle * case['temperature']
    after = particle * result.particle_temperature
    old = solid * case['fem_temperature']
    new = solid * result.fem_temperature
    external = result.fixed_heat.astype(float).sum(1)
    grid = result.grid_change.astype(float).sum(1)
    flow = abs(reference.exchange_heat.astype(float)).sum((1, 2))
    return max(
        _kernel_check(grid + result.fem_heat.astype(float).sum(1), np.zeros_like(grid), 2 * flow),
        _kernel_check((after - before).sum(1), grid, abs(before).sum(1) + abs(particle * reference.particle_temperature).sum(1)
                      + abs(reference.grid_change.astype(float)).sum(1)),
        _kernel_check((after - before).sum(1) + (new - old).sum(1), external,
                      abs(before).sum(1) + abs(old).sum(1) + abs(reference.fixed_heat.astype(float)).sum(1)),
    )


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, program, tmp_path, monkeypatch):
    launches = counter()
    if request.param == 'trn2':
        from tests.support.compiled import compile_trn2

    def advance(case):
        count = len(case['mass'])
        data = SimpleNamespace(nenv=count, **case)
        data.spacing = np.broadcast_to(np.asarray(case['spacing'], np.float32), (count, 3))
        expected = mpm_fem_heat_exchange(**case)
        dense = list(zip(*(_dense(case, env) for env in range(count)), strict=True))
        batches = []
        for args in program.batches(data):
            if request.param == 'nki':
                outputs = program.simulate_batch(*args)
            else:
                folder = tmp_path / str(next(launches))
                folder.mkdir()
                neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                size = Path(neff).stat().st_size
                assert size > 0
            for output, target in zip(outputs, expected, strict=True):
                tail = target.shape[1:] if target.ndim == 3 else (*target.shape[1:], 1)
                assert output.shape == (128, 1, *tail) and output.dtype == np.float32
            batches.append(outputs)
        assert len(batches) == (count + 127) // 128
        actual = []
        ratios = []
        for parts, target, matrix in zip(zip(*batches, strict=True), expected, dense, strict=True):
            physical = np.concatenate(parts).reshape(-1, *target.shape[1:])
            padding = physical[count:]
            np.testing.assert_array_equal(padding, np.broadcast_to(physical[0], padding.shape))
            values = physical[:count]
            ratios.append(_kernel_check(values, target.astype(float)))
            _kernel_check(values, np.stack(matrix))
            actual.append(values)
        result = MpmFemHeatExchange(*actual)
        for name, source in [('particle_temperature', 'temperature'), ('fem_temperature', 'fem_temperature')]:
            unchanged = getattr(expected, name) == case[source]
            np.testing.assert_array_equal(getattr(result, name)[unchanged].view(np.uint32),
                                          case[source][unchanged].view(np.uint32))
        np.testing.assert_array_equal(result.fixed_heat[~case['fixed']], 0)
        np.testing.assert_array_equal(result.fixed_heat[case['fixed']], -result.fem_heat[case['fixed']])
        np.testing.assert_array_equal(result.coverage[expected.coverage == 0], 0)
        np.testing.assert_array_equal(result.exchange_heat[expected.exchange_heat == 0], 0)
        _balance(case, result, expected)
        return result

    return advance


def _advance(case, result):
    case['temperature'] = result.particle_temperature
    case['fem_temperature'] = result.fem_temperature


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 129])
def test_rebuild_and_motion(run, count):
    case = _case(np.float32, count)
    env = np.arange(count)
    case['temperature'][:, 0] += (env % 9) / 8
    case['fem_temperature'][:, 2] += (env % 13) / 4
    case['fixed'][1::3, 1] = True
    case['dt'][2::3] = 32
    case['face_index'][1::4, :2] = [1, 0]
    case['node_index'][2::4, 1, 2] = 1
    first = run(case)
    assert first.exchange_heat[0, 0, 1] > 0 > first.exchange_heat[0, 1, 1]
    assert np.all(first.grid_capacity[:, 0] > 0)
    _advance(case, first)
    case['fem_position'][:, :, 2] += .5
    case['node_index'][:, 0, 0] = 1
    second = run(case)
    for field in second[:3] + second[7:10]:
        np.testing.assert_array_equal(field[:, 0], 0)
    np.testing.assert_array_equal(second.coverage[:, :, 1:], first.coverage[:, :, 1:] / 2)
    assert np.any(second.exchange_heat)
    _advance(case, second)
    case['fem_position'][:, :, 2] += .5
    third = run(case)
    np.testing.assert_array_equal(third.coverage, 0)
    np.testing.assert_array_equal(third.exchange_heat, 0)


@pytest.mark.simulator
def test_fixed_reversal(run):
    case = _case(np.float32)
    case['fixed'][:] = True
    case['fem_capacity'][:] = 0
    for target in (16, 0, 16):
        case['fem_temperature'][:] = target
        result = run(case)
        assert np.sign(result.fixed_heat.sum()) == (1 if target else -1)
        _advance(case, result)


@pytest.mark.simulator
@pytest.mark.parametrize('mode', ['uniform', 'insulated', 'zero_step', 'collapsed', 'unbound'])
def test_kernel_no_response(run, mode):
    case = _case(np.float32, 7)
    if mode == 'uniform':
        case['temperature'][:] = case['fem_temperature'][:] = 7
    elif mode == 'insulated':
        case['conductance'][:] = 0
    elif mode == 'zero_step':
        case['dt'][:] = 0
    elif mode == 'collapsed':
        case['fem_position'][:, :, 1] = 0
    else:
        case['face_index'][:] = -1
    result = run(case)
    np.testing.assert_array_equal(result.exchange_heat, 0)
    np.testing.assert_array_equal(result.fixed_heat, 0)


@pytest.mark.simulator
def test_shared_limit(run):
    case = _case(np.float32)
    case['face_index'][:] = 0
    case['barycentric'][:] = [1, 0, 0]
    case['conductance'][:] = 100
    case['weight'][0, 0] = [1, 0, 0]
    case['fem_capacity'][0] = [2, 0, 0, 0]
    result = run(case)
    _kernel_check(result.exchange_heat[0, :, 0], np.full(3, 8 / 3))
    assert result.fem_temperature[0, 0] == result.particle_temperature[0, 0] == 6


@pytest.mark.simulator
def test_masked_stencil(run):
    case = _case(np.float32, 7)
    case['mass'][0, 0] = 0
    case['specific_heat'][1, 0] = 0
    case['neighbor_valid'][2, 0] = False
    case['valid'][3:, 0] = False
    case['node_index'][:, 0] = -7
    case['fem_capacity'][:, 0] = 0
    result = run(case)
    np.testing.assert_array_equal(result.grid_capacity[:, 0], 0)
    np.testing.assert_array_equal(result.exchange_heat[:, 0], 0)
    assert np.all(result.exchange_heat[:, 1, 1] < 0)


@pytest.mark.simulator
def test_subnormal_node_capacity(run):
    result = run(_subnormal_case())
    np.testing.assert_array_equal(result.exchange_heat[..., 0], 0)


@pytest.mark.simulator
def test_nonuniform(run):
    case = _case(np.float32)
    case['weight'][0, 0] = [2, 5, 1]
    case['specific_heat'][0] = [1.3, .7, 2.1]
    case['barycentric'][0, 0] = [.2, .3, .5]
    case['spacing'] = np.array([1.25, 1.5, .75], np.float32)
    case['fixed'][0, 1] = True
    result = run(case)
    assert result.fixed_heat[0, 1] != 0
    with pytest.raises(AssertionError):
        _balance(case, result._replace(fem_heat=-result.fem_heat), mpm_fem_heat_exchange(**case))


@pytest.mark.simulator
@pytest.mark.parametrize('program', [(5, 2)], indirect=True)
def test_rebind_rectangular(run, program):
    case = _case(np.float32, 7)
    for name in ('face_index', 'barycentric', 'conductance'):
        case[name] = case[name][:, :2].copy()
    extra = np.broadcast_to(np.array([[.5, 0, 0], [1.5, 0, 0]], np.float32), (7, 2, 3))
    case['grid_position'] = np.concatenate((case['grid_position'], extra), axis=1)
    case['node_index'][:, 2, 0] = 4
    first = run(case)
    assert np.all(first.coverage[:, 1, 4] > 0)
    _advance(case, first)
    case['face_index'][:, :] = [1, -1]
    case['node_index'][:, 2, 0] = 3
    second = run(case)
    assert np.all(second.grid_capacity[:, 3] > 0)
    np.testing.assert_array_equal(second.grid_capacity[:, 4], 0)
    np.testing.assert_array_equal(second.surface_position[:, 1], 0)
    assert np.all(second.surface_position[:, 0, 0] != first.surface_position[:, 0, 0])
