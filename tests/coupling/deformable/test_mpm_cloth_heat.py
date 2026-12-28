"""Independent caloric integration and particle/triangle quadrature for the direct cloth enthalpy exchange.

Closed-form and dense heat-balance checks for MPM/cloth exchange.
Direct, simultaneous particle/cloth exchange against the float32 reference enthalpy step.
Compare every physical output with the standalone float32 NumPy heat reference.
"""

import inspect
import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.deformable.mpm_cloth_heat import reference as heat
from neuron_sim.coupling.deformable.mpm_cloth_heat import reference as numpy_ref
from neuron_sim.coupling.deformable.mpm_cloth_heat import static as schema
from neuron_sim.coupling.deformable.mpm_cloth_heat.reference import mpm_cloth_heat
from neuron_sim.coupling.deformable.mpm_cloth_heat.static import BINDING


def _reference_case(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array(values, dtype=kind)[None], count, axis=0)

    return dict(
        position=batch([[1, 1, 0], [2, 1, .5], [2, 2, 0], [0, 0, 0]]),
        mass=batch([2, 1, 3, 0]), specific_enthalpy=batch([27, 5, 12, 101]),
        material=batch([0, 1, 0, -1], np.int32), valid=batch([1, 1, 1, 0], bool),
        particle_fixed=batch([0, 1, 0, 0], bool),
        cloth_position=batch([[0, 0, 0], [3, 0, 0], [0, 3, 0], [3, 3, 0]]),
        cloth_capacity=batch([1, 2, 4, 3]), cloth_temperature=batch([1, 4, 7, 10]),
        cloth_fixed=batch([0, 0, 1, 0], bool), face=batch([[0, 1, 2], [1, 3, 2]], np.int32),
        face_active=batch([1, 1], bool), radius=batch([2, 2.5]), conductance=batch([1, .5]),
        dt=np.full(count, .125, dtype), knot_temperature=np.array([[0, 4, 8], [0, 4, 8]], dtype),
        specific_heat=np.array([[2, 4, 2], [4, 2, 2]], dtype),
        reference_temperature=np.array([4, 0], dtype), reference_enthalpy=np.array([12, -2], dtype))


def _temperature(data, material, target):
    knots = data['knot_temperature'][material].astype(float)
    capacity = data['specific_heat'][material].astype(float)
    origin = float(data['reference_temperature'][material])
    start = float(data['reference_enthalpy'][material])
    lower, upper = -100., 100.
    for _ in range(60):
        trial = (lower + upper) / 2
        left, right = sorted((origin, trial))
        points = [left, *(value for value in knots if left < value < right), right]
        integral = np.trapezoid(np.interp(points, knots, capacity), points)
        if start + math.copysign(integral, trial - origin) < target:
            lower = trial
        else:
            upper = trial
    return (lower + upper) / 2


def _enthalpy_reference(data, row):
    def field(name):
        return data[name][row].astype(float)

    mass = field('mass')
    enthalpy = field('specific_enthalpy')
    position = field('position')
    vertices = field('cloth_position')
    cloth = field('cloth_temperature')
    faces = data['face'][row]
    live = np.flatnonzero(data['valid'][row] & (mass > 0))
    initial = np.zeros_like(mass)
    for particle in live:
        initial[particle] = _temperature(data, data['material'][row, particle], enthalpy[particle])
    points = np.zeros((len(faces), 3))
    area = np.zeros(len(faces))
    sample = np.zeros_like(area)
    weight = np.zeros((len(mass), len(faces)))
    pair = np.zeros_like(weight)
    node_heat = np.zeros_like(cloth)
    particle_heat = np.zeros_like(mass)
    for index, nodes in enumerate(faces):
        if not data['face_active'][row, index]:
            continue
        first, second, third = vertices[nodes]
        points[index] = (first + second + third) / 3
        edges = np.array([second - first, third - first])
        area[index] = math.sqrt(max(0, np.linalg.det(edges @ edges.T))) / 2
        sample[index] = sum(cloth[nodes]) / 3
        if not area[index]:
            continue
        for particle in live:
            distance = math.dist(position[particle], points[index])
            weight[particle, index] = max(0, 1 - distance / float(data['radius'][row, index]))
        total = sum(weight[:, index])
        if not total:
            continue
        for particle in live:
            weight[particle, index] /= total
            flow = (area[index] * float(data['dt'][row]) * data['conductance'][row, index]
                    * weight[particle, index] * (initial[particle] - sample[index]))
            pair[particle, index] = flow
            particle_heat[particle] -= flow
            for node in nodes:
                node_heat[node] += flow / 3
    fixed_particle = -particle_heat * data['particle_fixed'][row]
    fixed_node = -node_heat * data['cloth_fixed'][row]
    final = initial.copy()
    for particle in live:
        enthalpy[particle] += (particle_heat[particle] + fixed_particle[particle]) / mass[particle]
        final[particle] = _temperature(data, data['material'][row, particle], enthalpy[particle])
    cloth += (node_heat + fixed_node) / field('cloth_capacity')
    return dict(initial_temperature=initial, sample_position=points, sample_area=area, sample_temperature=sample,
                weight=weight, pair_heat=pair, particle_heat=particle_heat, node_heat=node_heat,
                particle_fixed_heat=fixed_particle, cloth_fixed_heat=fixed_node, specific_enthalpy=enthalpy,
                particle_temperature=final, cloth_temperature=cloth)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_pair_integral(dtype, count):
    data = _reference_case(dtype, count)
    data['cloth_position'][:, 3, 2] = np.arange(count) / 64
    data['position'][:, 1, 0] += np.arange(count, dtype=dtype) / 128
    data['material'][1::2, :3] = [1, 0, 1]
    data['face'][2::3, 1] = [0, 3, 2]
    data['face_active'][3::4, 0] = False
    data['particle_fixed'][::3, 1] = False
    data['dt'][-1] = .25
    expected = [_enthalpy_reference(data, row) for row in range(count)]
    result = heat.run(**data)
    ratios = {}

    def check(name, actual, target, scale):
        error = abs(actual.astype(float) - target)
        ratio = error / (16 * np.finfo(dtype).eps * (scale + 1))
        ratios[name] = ratio.max().item()
        assert ratios[name] <= 1, (name, ratios[name])

    assert result._fields == tuple(expected[0])
    for name, actual in result._asdict().items():
        assert actual.dtype == dtype
        target = np.stack([reference[name] for reference in expected])
        check(name, actual, target, abs(target))
    external = np.zeros(count)
    inventory = np.zeros(count)
    magnitude = np.zeros(count)
    for side, state, factor, reaction in (
            ('particle', 'specific_enthalpy', 'mass', 'particle_fixed_heat'),
            ('node', 'cloth_temperature', 'cloth_capacity', 'cloth_fixed_heat')):
        before = data[state].astype(float) * data[factor]
        after = getattr(result, state).astype(float) * data[factor]
        reference_after = np.stack([ref[state] for ref in expected]) * data[factor]
        raw = getattr(result, side + '_heat').astype(float)
        fixed = getattr(result, reaction).astype(float)
        scale = abs(before) + abs(reference_after)
        check(side, after - before - raw - fixed, 0, scale)
        inventory += (after - before).sum(axis=1)
        external += fixed.sum(axis=1)
        magnitude += scale.sum(axis=1)
    check('closure', inventory - external, 0, magnitude)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_fixed_and_shared(dtype):
    data = _reference_case(dtype)
    result = heat.run(**data)
    assert result.pair_heat[0, 0, 0] > 0 > result.pair_heat[0, 1, 0]
    assert result.particle_fixed_heat[0, 1] != 0 and result.cloth_fixed_heat[0, 2] != 0
    assert result.specific_enthalpy[0, 1] == 5 and result.particle_temperature[0, 1] == 2
    assert result.cloth_temperature[0, 2] == 7
    assert result.node_heat[0, 1] == result.node_heat[0, 0] + result.node_heat[0, 3]
    assert result.node_heat[0, 1] == result.node_heat[0, 2]


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_closed_cross_knot(dtype):
    data = _reference_case(dtype)
    data['valid'][0, 1:] = False
    data['mass'][0, 0] = 2.25
    data['specific_enthalpy'][0, 0] = 5
    data['face_active'][0, 1] = False
    data['cloth_fixed'].fill(False)
    data['cloth_temperature'].fill(9)
    data['cloth_capacity'].fill(4)
    data['dt'].fill(1)
    result = heat.run(**data)
    assert result.initial_temperature[0, 0] == 2
    assert result.particle_heat[0, 0] == 31.5
    assert result.specific_enthalpy[0, 0] == 19
    assert result.particle_temperature[0, 0] == 6
    np.testing.assert_array_equal(result.node_heat, [[-10.5, -10.5, -10.5, 0]])
    np.testing.assert_array_equal(result.particle_fixed_heat, 0)
    np.testing.assert_array_equal(result.cloth_fixed_heat, 0)
    stored = (result.specific_enthalpy - data['specific_enthalpy']) * data['mass']
    released = (data['cloth_temperature'] - result.cloth_temperature) * data['cloth_capacity']
    assert stored.sum() == released.sum() == 31.5


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('mode', ['uniform', 'remote', 'collapsed', 'inactive', 'zero_step', 'empty'])
def test_enthalpy_no_exchange(dtype, mode):
    data = _reference_case(dtype)
    if mode == 'uniform':
        data['specific_enthalpy'][0, :3] = [12, 10, 12]
        data['cloth_temperature'].fill(4)
    elif mode == 'remote':
        data['position'] += 20
    elif mode == 'collapsed':
        data['cloth_position'][:, :, 1] = 0
    elif mode == 'inactive':
        data['face_active'].fill(False)
        data['face'].fill(-1)
    elif mode == 'zero_step':
        data['dt'].fill(0)
    else:
        data['valid'].fill(False)
    result = heat.run(**data)
    for field in (result.pair_heat, result.node_heat, result.particle_heat,
                  result.particle_fixed_heat, result.cloth_fixed_heat):
        np.testing.assert_array_equal(field, 0)
    for name in ('specific_enthalpy', 'cloth_temperature'):
        assert getattr(result, name).tobytes() == data[name].tobytes()
    np.testing.assert_array_equal(result.initial_temperature, result.particle_temperature)
    if mode not in ('uniform', 'zero_step'):
        np.testing.assert_array_equal(result.weight, 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_refresh_geometry(dtype):
    data = _reference_case(dtype)
    data['face'] = data['face'][0]
    data['face_active'][0, 1] = False
    data['radius'].fill(.75)
    data['particle_fixed'].fill(False)
    data['cloth_fixed'].fill(False)
    first = heat.run(**data)
    assert first.sample_area[0, 0] == 4.5
    np.testing.assert_array_equal(first.weight[0, :, 0], [1, 0, 0, 0])
    data.update(specific_enthalpy=first.specific_enthalpy, cloth_temperature=first.cloth_temperature)
    data['cloth_position'][0, 1, 0] = 6
    second = heat.run(**data)
    np.testing.assert_array_equal(second.initial_temperature, first.particle_temperature)
    assert second.sample_area[0, 0] == 9
    np.testing.assert_array_equal(second.weight[0, :, 0], [0, 1, 0, 0])
    assert second.pair_heat[0, 1, 0] < 0


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_binding_and_address(dtype):
    data = _reference_case(dtype)
    assert heat.BINDING is schema.BINDING
    assert tuple(inspect.signature(heat.run).parameters)[:len(schema.BINDING.reads)] == schema.BINDING.reads
    assert heat.run(**data)._fields == schema.BINDING.writes
    data['material'][0, 1] = -1
    with pytest.raises(ValueError, match='material'):
        heat.run(**data)


def _check(actual, expected, dtype):
    assert actual.dtype == dtype
    expected = np.asarray(expected, dtype=np.float64)
    ratio = abs(actual.astype(np.float64) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
    assert np.all(ratio <= 1), ratio.max()


def _single(dtype):
    return dict(
        position=np.ones((1, 1, 3), dtype), mass=np.array([[2]], dtype), specific_heat=np.array([[3]], dtype),
        temperature=np.array([[14]], dtype), valid=np.array([[True]]), origin=(0, 0, 0), spacing=1,
        grid_shape=(3, 3, 3), cloth_position=np.array([[[0, 0, 1], [2, 1, 1], [1, 2, 1]]], dtype),
        cloth_capacity=np.full((1, 3), 2, dtype), cloth_temperature=np.full((1, 3), 2, dtype),
        face=np.array([[0, 1, 2]]), face_active=True, conductance=1, dt=0.25,
    )


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('stretch', [1, 2])
@pytest.mark.parametrize('rate', [1, 100, 0])
def test_current_area_uniform(dtype, stretch, rate):
    data = _single(dtype)
    vertices = data['cloth_position']
    vertices[..., 0] = 1 + stretch * (vertices[..., 0] - 1)
    data['conductance'] = rate
    result = mpm_cloth_heat(**data)
    area = 1.5 * stretch
    heat = min(12 * rate * area / 4, 36)
    axis = np.array([1, 6, 1]) / 8
    fraction = np.einsum('i,j,k->ijk', axis, axis, axis).reshape(1, -1)
    _check(result.sample_heat, heat, dtype)
    _check(result.sample_area, area, dtype)
    _check(result.sample_position, 1, dtype)
    _check(result.grid_capacity, 6 * fraction, dtype)
    _check(result.grid_heat, 84 * fraction, dtype)
    _check(result.grid_heat_change, -heat * fraction, dtype)
    _check(result.node_heat, heat / 3, dtype)
    _check(result.grid_temperature_new, 14 - heat / 6, dtype)
    _check(result.particle_temperature, 14 - heat / 6, dtype)
    _check(result.cloth_temperature, 2 + heat / 6, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_small_vertex_capacity(dtype):
    data = _single(dtype)
    data.update(grid_shape=(1, 1, 1), barycentric=[0.5, 0.25, 0.25], conductance=100)
    data['cloth_capacity'][0, 0] = 0.125
    result = mpm_cloth_heat(**data)
    _check(result.sample_heat, 3, dtype)
    _check(result.node_heat, [[1.5, 0.75, 0.75]], dtype)
    _check(result.cloth_temperature, [[14, 2.375, 2.375]], dtype)
    _check(result.particle_temperature, 13.5, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', ['inactive', 'collapsed', 'empty', 'outside', 'invalid', 'zero_capacity', 'equal'])
def test_grid_no_exchange(dtype, case):
    data = _single(dtype)
    if case == 'inactive':
        data['face_active'] = False
    elif case == 'collapsed':
        data['cloth_position'][:, 1] = data['cloth_position'][:, 0]
    elif case == 'empty':
        data['grid_shape'] = (0, 2, 3)
    elif case == 'outside':
        data['cloth_position'] += 10
    elif case == 'invalid':
        data['valid'][:] = False
    elif case == 'zero_capacity':
        data['cloth_capacity'][0, 1] = 0
    else:
        data['temperature'][:] = 2
    if case != 'equal':
        data['cloth_temperature'][0, 0] = -0.0
    result = mpm_cloth_heat(**data)
    for field in (result.sample_heat, result.node_heat, result.grid_heat_change):
        np.testing.assert_array_equal(field, 0)
    assert result.cloth_temperature.tobytes() == data['cloth_temperature'].tobytes()
    assert result.particle_temperature.tobytes() == data['temperature'].tobytes()
    np.testing.assert_array_equal(result.grid_temperature_new, result.grid_temperature)


def _dense(coords, grid_shape, occupied):
    nodes = np.indices(grid_shape).reshape(3, -1).T
    location = coords[..., None, :]
    distance = abs(location - nodes)
    margin = np.minimum(location - (nodes - 1.5), (nodes + 1.5) - location)
    axis = np.where(distance < 0.5, 0.75 - distance**2, 0.5 * np.maximum(margin, 0)**2)
    weights = axis.prod(axis=-1) * occupied
    sums = weights.sum(axis=-1, keepdims=True)
    return np.divide(weights, sums, out=np.zeros_like(weights), where=sums > 0)


def _grid_reference(data):
    coords = (data['position'] - data['origin']) / data['spacing']
    particle = _dense(coords, data['grid_shape'], True) * data['valid'][..., None]
    amount = particle * (data['mass'] * data['specific_heat'])[..., None]
    capacity = amount.sum(axis=1)
    heat = (amount * data['temperature'][..., None]).sum(axis=1)
    initial = np.divide(heat, capacity, out=np.zeros_like(heat), where=capacity > 0)
    corners = data['cloth_position'][:, data['face']]
    points = np.einsum('fi,efij->efj', data['barycentric'], corners)
    edges = corners[:, :, 1:] - corners[:, :, :1]
    gram = edges @ edges.swapaxes(-1, -2)
    area = np.sqrt(np.linalg.det(gram)) / 2 * data['face_active']
    local = (corners - data['origin']) / data['spacing']
    samples_in_grid = np.einsum('fi,efij->efj', data['barycentric'], local)
    grid = _dense(samples_in_grid, data['grid_shape'], (capacity > 0)[:, None])
    vertex = np.eye(data['cloth_capacity'].shape[1])[data['face']]
    cloth = np.einsum('fi,fiv->fv', data['barycentric'], vertex)
    capacities = np.concatenate((capacity, data['cloth_capacity']), axis=1)
    state = np.concatenate((initial, data['cloth_temperature']), axis=1)
    size = capacity.shape[1]
    changes = np.zeros_like(state)
    samples = []
    for index, shape in enumerate(cloth):
        basis = grid[:, index]
        operator = np.column_stack((-basis, np.broadcast_to(shape, (len(state), len(shape)))))
        response = np.divide(operator, capacities, out=np.zeros_like(state), where=capacities > 0)
        gap = -(operator * state).sum(axis=1)
        trial = gap * data['dt'] * data['conductance'][index] * area[:, index]
        equilibrium = gap / (operator * response).sum(axis=1)
        nodal_limit = abs(gap) / abs(response).max(axis=1)
        flow = np.sign(gap) * np.minimum(np.minimum(abs(trial), abs(equilibrium)), nodal_limit)
        enabled = data['face_active'][:, index]
        samples.append((enabled * (basis * state[:, :size]).sum(axis=1), enabled * (state[:, size:] @ shape), flow))
        changes += operator * flow[:, None]
        state += response * flow[:, None]
    recovered = data['temperature'] + np.einsum('epg,eg->ep', particle, state[:, :size] - initial)
    return (capacity, heat, initial, points, area, *np.array(samples).transpose(1, 2, 0),
            changes[:, :size], changes[:, size:], state[:, :size], state[:, size:], recovered)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_truncated_balance(dtype, nenv):
    rng = np.random.default_rng(428)
    origin = (-1, 0, 1)
    spacing = (0.5, 1, 2)
    coords = np.array([[-0.75, 0, 0], [0.5, 0.5, 1], [1.25, 1, 0], [8, 0, 1], [1, 1, 1]])
    patch = np.array([[-0.5, 0, 0], [1, 0, 0], [0, 1, 0.5], [1.5, 1, 1]])
    data = dict(
        position=origin + spacing * (coords + rng.uniform(-0.1, 0.1, (nenv, 5, 3))),
        mass=rng.uniform(1, 3, (nenv, 5)), specific_heat=rng.uniform(1, 2, (nenv, 5)),
        temperature=rng.uniform(3, 6, (nenv, 5)), valid=np.broadcast_to([True] * 4 + [False], (nenv, 5)),
        origin=origin, spacing=spacing, grid_shape=(4, 3, 3),
        cloth_position=origin + spacing * (patch + rng.uniform(-0.1, 0.1, (nenv, 4, 3))),
        cloth_capacity=rng.uniform(1, 4, (nenv, 4)), cloth_temperature=rng.uniform(8, 10, (nenv, 4)),
        face=np.array([[0, 1, 2], [2, 1, 3]]),
        face_active=np.column_stack((np.arange(nenv) % 3 != 1, np.arange(nenv) % 3 != 2)),
        barycentric=np.array([[0.5, 0.25, 0.25], [0.125, 0.375, 0.5]]),
        conductance=np.array([1.5, 50]), dt=rng.uniform(0.1, 0.25, nenv),
    )
    for key, value in data.items():
        if isinstance(value, np.ndarray) and value.dtype.kind == 'f':
            data[key] = value.astype(dtype)
            data[key].flags.writeable = False
    ref = {key: value.astype(float) if isinstance(value, np.ndarray) and value.dtype.kind == 'f' else value
           for key, value in data.items()}
    expected = _grid_reference(ref)
    result = mpm_cloth_heat(**data)
    for actual, answer in zip(result, expected, strict=True):
        assert actual.shape == answer.shape
        _check(actual, answer, dtype)
    assert result.particle_temperature[:, 3:].tobytes() == data['temperature'][:, 3:].tobytes()
    total = expected[7].sum(axis=1)
    _check(result.grid_heat_change.sum(axis=1), -total, dtype)
    _check(result.node_heat.sum(axis=1), total, dtype)
    for before, after, capacity, net in (
        (ref['temperature'], result.particle_temperature, ref['mass'] * ref['specific_heat'], -total),
        (ref['cloth_temperature'], result.cloth_temperature, ref['cloth_capacity'], total),
    ):
        initial = (before * capacity).sum(axis=1)
        _check((after.astype(float) * capacity).sum(axis=1).astype(dtype), initial + net, dtype)


ENTHALPY_CASES = ('shared', 'reverse', 'stretched', 'collapsed', 'capacity', 'inactive', 'unsupported',
                  'invalid', 'fixed', 'knots', 'two_frames', 'tail')


def _inputs(case):
    count = 129 if case == 'tail' else 1 if case in ('shared', 'knots') else 7
    env = np.arange(count, dtype='f')

    def batch(values, dtype='f'):
        return np.repeat(np.array(values, dtype=dtype)[None], count, axis=0)

    data = dict(position=batch([[1, 1, 0], [2, 1, .5], [2, 2, 0], [1, 2, 0]]),
                mass=batch([2, 1, 3, 0]), specific_enthalpy=batch([27, 5, 12, 101]),
                material=batch([0, 1, 0, -1], 'i'), valid=batch([1, 1, 1, 0], bool),
                particle_fixed=batch([0, 1, 0, 0], bool), cloth_fixed=batch([0, 0, 1, 0], bool),
                cloth_position=batch([[0, 0, 0], [3, 0, 0], [0, 3, 0], [3, 3, 0]]),
                cloth_capacity=batch([1, 2, 4, 3]), cloth_temperature=batch([1, 4, 7, 10]),
                face=batch([[0, 1, 2], [1, 3, 2]], 'i'), face_active=batch([1, 1], bool),
                radius=batch([2, 2.5]), conductance=batch([1, .5]), dt=np.full(count, .125, 'f'),
                knot_temperature=np.array([[0, 4, 8], [0, 4, 8]], 'f'),
                specific_heat=np.array([[2, 4, 2], [4, 2, 2]], 'f'),
                reference_temperature=np.array([4, 0], 'f'), reference_enthalpy=np.array([12, -2], 'f'))
    if case == 'shared':
        data['face'] = data['face'][0]
        data['dt'] = .125
    elif case == 'reverse':
        data['cloth_temperature'] += 12
        data['particle_fixed'][:] = False
    elif case == 'stretched':
        data['cloth_position'][:, 1, 0] += 1 + env / 4
        data['radius'][:, 0] = 1.25
    elif case == 'collapsed':
        data['cloth_position'][:, 0] = data['cloth_position'][:, 2]
        data['face'][1::2, 1] = [3, 3, 1]
    elif case == 'capacity':
        data['cloth_capacity'][::2, 0] = 0
        data['cloth_capacity'][1::2, 2] = -1
    elif case == 'inactive':
        data['face'][:, 0] = [-1, 99, 0]
        data['face_active'][:, 0] = False
        data['face_active'][::2, 1] = False
    elif case == 'unsupported':
        data['position'][::2] += 100
        data['mass'][1::2] = 0
    elif case == 'invalid':
        data['valid'][:, 0] = False
        data['position'][:, 0] = np.nan
        data['material'][:, 0] = 77
        data['mass'][:, 2] = -1
    elif case == 'fixed':
        data['particle_fixed'][::2] = True
        data['cloth_fixed'][1::2] = True
        data['dt'][0] = 0
    elif case == 'knots':
        data['specific_enthalpy'][:] = [-2, 10, 24, 0]
        data['particle_fixed'][:] = False
        data['cloth_temperature'][:] = 9
    elif case == 'tail':
        data['cloth_position'][:, 3, 2] = env / 64
        data['position'][:, 1, 0] += env / 128
        data['material'][1::2, :3] = [1, 0, 1]
        data['face'][2::3, 1] = [0, 3, 2]
        data['face_active'][3::4, 0] = False
        data['particle_fixed'][::3, 1] = False
        data['dt'][-1] = .25
    return data


@pytest.fixture(scope='module')
def program():
    from neuron_sim.coupling.deformable.mpm_cloth_heat import kernel as heat
    from neuron_sim.runtime import conv as _conv

    model, _ = heat.prepare_enthalpy(**_inputs('shared'))
    kernel = heat.build(model)
    assert heat.BINDING is BINDING
    assert (kernel.segment, kernel.reads, kernel.writes) == (BINDING.segment, BINDING.reads, BINDING.writes)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    return kernel


def _execute(program, inputs, level, folder, monkeypatch):
    from neuron_sim.coupling.deformable.mpm_cloth_heat import kernel as heat

    _, data = heat.prepare_enthalpy(**inputs)
    if level == 'nki':
        output = program.simulate(data)
        return {name: getattr(output, name) for name in BINDING.writes}
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2, instruction_counts

    chunks = {name: [] for name in BINDING.writes}
    for index, args in enumerate(program.batches(data)):
        path = folder / str(index)
        path.mkdir(parents=True)
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        instruction_counts(path)
        for name, array in zip(BINDING.writes, outputs, strict=True):
            chunks[name].append(array.reshape(128 * program.G, *getattr(data, name).shape[1:]))
    return {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}


def _enthalpy_compare(actual, expected, inputs):
    ratios = {}
    for name, target in expected._asdict().items():
        result = actual[name]
        assert result.shape == target.shape and result.dtype == target.dtype == np.float32
        error = abs(result.astype(float) - target)
        ratios[name] = np.max(error / (16 * np.finfo('f').eps * (abs(target.astype(float)) + 1))).item()
        assert ratios[name] <= 1, (name, ratios[name])
        zero = target == 0
        np.testing.assert_array_equal(result[zero], 0, err_msg=name)
    for name, fixed, raw in (('specific_enthalpy', 'particle_fixed', 'particle_heat'),
                             ('cloth_temperature', 'cloth_fixed', 'node_heat')):
        stationary = inputs[fixed] | (getattr(expected, raw) == 0)
        np.testing.assert_array_equal(actual[name][stationary].view('u4'), inputs[name][stationary].view('u4'))


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ENTHALPY_CASES)
def test_exchange(program, case, level, tmp_path, monkeypatch):
    inputs = _inputs(case)
    expected = numpy_ref.run(**inputs)
    actual = _execute(program, inputs, level, tmp_path, monkeypatch)
    _enthalpy_compare(actual, expected, inputs)
    if case == 'shared':
        assert actual['pair_heat'][0, 0, 0] > 0 > actual['pair_heat'][0, 1, 0]
        assert actual['particle_fixed_heat'][0, 1] != 0 and actual['cloth_fixed_heat'][0, 2] != 0
    if case == 'reverse':
        assert np.all(actual['particle_heat'][:, :3] > 0)
    if case == 'two_frames':
        inputs['cloth_position'][:, 3, 2] = 2
        inputs['position'][:, 0, 0] = 7
        inputs['material'][:, 1] = 0
        inputs['face'][::2, 0] = [0, 3, 2]
        inputs['particle_fixed'][:] = [1, 0, 0, 0]
        inputs['cloth_fixed'][:] = [0, 1, 0, 0]
        reference = inputs.copy()
        for name in ('specific_enthalpy', 'cloth_temperature'):
            inputs[name] = actual[name]
            reference[name] = getattr(expected, name)
        second = _execute(program, inputs, level, tmp_path / 'second', monkeypatch)
        _enthalpy_compare(second, numpy_ref.run(**reference), inputs)
        assert np.any(second['sample_area'] != actual['sample_area'])
        assert np.any(second['weight'] != actual['weight'])


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_single_face_interior_reference(level, tmp_path, monkeypatch):
    from neuron_sim.coupling.deformable.mpm_cloth_heat import kernel as heat
    from neuron_sim.runtime import conv as _conv

    inputs = _inputs('tail')
    for name in ('face', 'radius', 'conductance', 'face_active'):
        inputs[name] = inputs[name][:, :1]
    inputs['knot_temperature'] = np.array([[-1, 1, 3, 7], [0, 3, 5, 9]], 'f')
    inputs['specific_heat'] = np.array([[1, 3, 2, 2], [2, 2, 3, 2]], 'f')
    inputs['reference_temperature'][:] = [2.5, 3.5]
    model, _ = heat.prepare_enthalpy(**inputs)
    kernel = heat.build(model, G=2)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    actual = _execute(kernel, inputs, level, tmp_path, monkeypatch)
    _enthalpy_compare(actual, numpy_ref.run(**inputs), inputs)


GRID_CASES = ('shared', 'stretched', 'limited', 'empty', 'disabled', 'unsupported', 'tail', 'jitter', 'subnormal')


def _kernel_case(case):
    nenv = 129 if case in ('tail', 'jitter') else 1 if case in ('shared', 'limited') else 7
    env = np.arange(nenv, dtype=np.float32)

    def batch(values):
        return np.tile(np.asarray(values, np.float32), (nenv, *([1] * np.ndim(values))))

    position = batch([[-.25, .25, 1.], [.125, .75, 1.25], [-.625, .5, .75]])
    cloth = batch([[-.5, 0., .5], [.25, 0., 1.], [-.25, 1., 1.], [.25, 1., 1.5]])
    cloth[:, 3, 2] += env / 128
    temperature = batch([12, 6, 8])
    temperature[:, 1] += env / 64
    active = np.ones((nenv, 2), bool)
    valid = np.ones((nenv, 3), bool)
    capacity = batch([1., 1.5, 2., 3.])
    shape = (3, 3, 3)
    bary = [[.25, .5, .25], [.375, .25, .375]]
    rate = [1.5, 2.]
    if case == 'stretched':
        cloth[:, 1, 0] += .25 + env / 16
        bary = None
    elif case == 'limited':
        shape = (1, 1, 1)
        rate = 1000.
        capacity[:, 0] = .015625
    elif case == 'empty':
        shape = (0, 3, 2)
    elif case == 'disabled':
        active[::2] = False
        cloth[1::2, 1] = cloth[1::2, 2]
    elif case == 'unsupported':
        valid[::2] = False
        position[1::2] += 12
    elif case in ('tail', 'jitter'):
        active[:, 1] = env % 3 != 1
        valid[:, 2] = env % 5 != 0
        capacity[::7, 0] = 0
        position[:, 0, 1] += env / 1024
        if case == 'jitter':
            rng = np.random.default_rng(547)
            for points in (cloth, position):
                points += rng.uniform(-.1, .1, points.shape).astype('f')
    mass = batch([1., 2., 1.5])
    if case == 'subnormal':
        # particle 1, of 2**-136 kg, alone on ten nodes the samples reach: subnormal node capacities
        mass[:, 1] = 2.**-136
    return dict(position=position, mass=mass, specific_heat=batch([2., 1.5, .75]),
                temperature=temperature, valid=valid, origin=(-.5, 0., .5), spacing=(.5, 1., .5), grid_shape=shape,
                cloth_position=cloth, cloth_capacity=capacity, cloth_temperature=batch([1., 3., 2., 4.]),
                face=np.array([[0, 1, 2], [2, 1, 3]]), face_active=active, conductance=rate,
                dt=.125 + env / 2048, barycentric=bary)


def test_reference_subnormal_node_capacity():
    """A node whose capacity is at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``):
    samples skip it, and its temperature is 0. The kernel's reciprocal of that capacity was inf, and the samples
    NaN; test_heat's 'subnormal' case checks the device (2026-12-28)."""
    result = mpm_cloth_heat(**_kernel_case('subnormal'))
    small = (result.grid_capacity > 0) & (result.grid_capacity <= np.finfo(np.float32).tiny)
    assert small.sum(axis=1).min() >= 10
    np.testing.assert_array_equal(result.grid_temperature[small], 0)
    np.testing.assert_array_equal(result.grid_heat_change[small], 0)
    assert np.all(result.sample_heat != 0)
    for name in result._fields:
        assert np.isfinite(getattr(result, name)).all(), name


def _grid_compare(actual, expected, inputs):
    assert actual._fields == expected._fields
    worst = (0., '', 0)
    for name in expected._fields:
        got, ref = getattr(actual, name), getattr(expected, name)
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        assert np.isfinite(got).all()
        scale = abs(ref.astype(float))
        if name == 'grid_temperature_new':
            delta = np.divide(expected.grid_heat_change, expected.grid_capacity, out=np.zeros_like(ref),
                              where=expected.grid_capacity > 0)
            scale = abs(expected.grid_temperature.astype(float)) + abs(delta.astype(float))
        ratio = abs(got.astype(float) - ref) / (16 * np.finfo('f').eps * (1 + scale))
        if ratio.size:
            index = np.unravel_index(ratio.argmax(), ratio.shape)
            worst = max(worst, (float(ratio[index]), name, int(index[0])))
            assert ratio[index] <= 1, (name, index, got[index], ref[index], ratio[index])
    for name, source in [('particle_temperature', 'temperature'), ('cloth_temperature', 'cloth_temperature')]:
        unchanged = getattr(expected, name) == inputs[source]
        np.testing.assert_array_equal(getattr(actual, name)[unchanged].view('u4'), inputs[source][unchanged].view('u4'))
    for name in ('sample_area', 'sample_grid_temperature', 'sample_cloth_temperature', 'sample_heat',
                 'grid_capacity', 'grid_heat', 'grid_temperature', 'grid_heat_change', 'node_heat'):
        zero = getattr(expected, name) == 0
        np.testing.assert_array_equal(getattr(actual, name)[zero], 0.)
    stationary = expected.grid_heat_change == 0
    np.testing.assert_array_equal(actual.grid_temperature_new[stationary], actual.grid_temperature[stationary])


@pytest.mark.simulator
@pytest.mark.parametrize('case', GRID_CASES)
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_heat(case, level, tmp_path, monkeypatch):
    from neuron_sim.coupling.deformable.mpm_cloth_heat import kernel as heat
    from neuron_sim.runtime import conv as _conv

    inputs = _kernel_case(case)
    expected = mpm_cloth_heat(**inputs)
    model, data = heat.prepare(**inputs)
    program = heat.build(model)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    if case in ('shared', 'limited', 'stretched', 'tail'):
        assert np.all(np.any(expected.sample_heat != 0, axis=0))
        assert np.any(expected.particle_temperature != inputs['temperature'])
    if level == 'nki':
        result = program.simulate(data)
        actual = heat.ClothHeat(*(getattr(result, name) for name in program.writes))
    else:
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support.compiled import compile_trn2, instruction_counts

        batches = []
        for index, args in enumerate(program.batches(data)):
            folder = tmp_path / str(index)
            folder.mkdir()
            neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            instruction_counts(folder)
            physical = dict(zip(program.output_names, outputs, strict=True))
            batch = []
            for name in program.writes:
                shape = (128, *getattr(data, name).shape[1:])
                values = physical[name].reshape(shape) if name in physical else np.empty(shape, np.float32)
                if name not in physical:
                    assert not values.size
                batch.append(values)
            batches.append(batch)
        actual = heat.ClothHeat(*(np.concatenate(parts)[:data.nenv] for parts in zip(*batches, strict=True)))
    _grid_compare(actual, expected, inputs)
