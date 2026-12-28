"""Independent calorimetry and one-sweep mechanics for direct attachments.

Dense, per-environment heat balance checks for MPM/PBD coupling.
Direct attachment exchange and ordered projection on both NKI paths.
Run the same dynamic heat budgets through NKI and compiled trn2 simulation.
"""

import inspect
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.deformable.mpm_pbd_heat import reference as heat
from neuron_sim.coupling.deformable.mpm_pbd_heat import reference as mpm_pbd_heat
from neuron_sim.coupling.deformable.mpm_pbd_heat import reference as numpy_ref
from neuron_sim.coupling.deformable.mpm_pbd_heat.static import BINDING
from neuron_sim.mpm.core.mpm_quadratic_transfer import reference as mpm_quadratic_transfer
from tests.support import compiled
from tests.support.chip_probe import resources

CASES = ('fixed_position', 'thermostat', 'detached', 'isothermal', 'shared', 'curve', 'swap', 'missing',
         'disabled', 'negative', 'coincident', 'pinned', 'reservoirs', 'wide_ids', 'zero_mass', 'same_end',
         'zero_rate', 'unknown', 'oblique', 'tail')

LIMIT = 16 * np.finfo(np.float32).eps
KERNEL_CASES = [('shared', 1), ('truncated', 7), ('empty', 7), ('disabled', 7), ('return', 1),
                ('moving', 7), ('tail', 129), ('quadratic', 129), ('subnormal', 7)]


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], kind), count, axis=0)

    return dict(
        timestep=dtype(.5), particle_id=batch([41, 11], int), particle_valid=batch([1, 1], bool),
        mass=batch([2, 1]), specific_enthalpy=batch([53, 5]), material=batch([0, 0], int),
        knot_temperature=np.array([[0, 8, 16], [0, 8, 16]], dtype),
        specific_heat=np.array([[2, 2, 2], [1, 3, 3]], dtype), reference_enthalpy=np.array([5, -3], dtype),
        node_id=batch([90, 20, 60], int), node_valid=batch([1, 1, 1], bool), node_temperature=batch([8, 8, 8]),
        capacity=batch([2, 4, 1]), fixed_temperature=batch([0, 0, 0], bool),
        position=batch([[0, 0, 0], [2, 0, 0], [4, 0, 0]]), inv_mass=batch([0, 1, 1]),
        segment_id=batch([77, 33], int), segment_valid=batch([1, 0], bool),
        endpoint_id=batch([[90, 20], [20, 60]], int), original_length=batch([2, 2]), rest_length=batch([2, 2]),
        reference_temperature=batch([8, 8]), expansion=batch([.125, .125]), compliance=batch([.25, .25]),
        attached=batch([1, 0, 0], bool), attachment_particle_id=batch([41, 41, 11], int),
        attachment_segment_id=batch([77, 33, 77], int), weights=batch([[1, 0], [.5, .5], [.25, .75]]),
        conductance=batch([2, 2, 2]))


def _step(data):
    before = {name: value.copy() for name, value in data.items()}
    result = heat.run_attached(**data)
    for name, value in data.items():
        np.testing.assert_array_equal(value, before[name], strict=True)
    assert result._fields == BINDING.writes
    for name, value in result._asdict().items():
        assert value.dtype == (np.bool_ if name == 'active' else data['mass'].dtype)
    stored = data['mass'].astype(float) * (result.specific_enthalpy.astype(float) - data['specific_enthalpy'])
    sensible = data['capacity'].astype(float) * (result.node_temperature.astype(float) - data['node_temperature'])
    np.testing.assert_array_equal(stored, result.particle_heat)
    np.testing.assert_array_equal(sensible, result.node_heat + result.compensation)
    np.testing.assert_array_equal(stored.sum(1) + sensible.sum(1), result.external_heat)
    return result


def test_binding():
    assert heat.BINDING is BINDING
    assert tuple(inspect.signature(heat.run_attached).parameters) == BINDING.reads
    assert len(set(BINDING.writes)) == len(BINDING.writes)


@pytest.mark.parametrize('source', [24, 0, 8])
def test_two_capacities_and_projection(dtype, source):
    data = _case(dtype)
    data['specific_enthalpy'][0, 0] = 5 + 2 * source
    result = _step(data)
    difference = source - 8
    remaining = difference * (1 - (1 / 4 + 1 / 2))
    total = 4 * source + 2 * 8
    cold = (total - 4 * remaining) / 6
    np.testing.assert_array_equal(result.point_temperature, [[8, 0, 0]])
    np.testing.assert_array_equal(result.exchange, [[difference, 0, 0]])
    np.testing.assert_array_equal(result.particle_temperature, [[cold + remaining, 0]])
    np.testing.assert_array_equal(result.node_temperature, [[cold, 8, 8]])
    target = 2 + (cold - 8) / 8
    correction = (target - 2) / 2
    np.testing.assert_array_equal(result.effective_length, [[target, 2]])
    np.testing.assert_array_equal(result.multiplier, [[correction, 0]])
    np.testing.assert_array_equal(result.position, [[[0, 0, 0], [2 + correction, 0, 0], [4, 0, 0]]])
    np.testing.assert_array_equal(result.reaction, [[[4 * correction, 0, 0], [0, 0, 0], [0, 0, 0]]])


def test_thermostat_moves_and_fixed_position_heats(dtype):
    data = _case(dtype)
    data['weights'][0, 0] = [.25, .75]
    data['fixed_temperature'][0, 1] = True
    data['capacity'][0, 1] = 0
    result = _step(data)
    np.testing.assert_array_equal(result.node_heat, [[4, 12, 0]])
    np.testing.assert_array_equal(result.compensation, [[0, -12, 0]])
    np.testing.assert_array_equal(result.external_heat, [-12])
    np.testing.assert_array_equal(result.node_temperature, [[10, 8, 8]])
    np.testing.assert_array_equal(result.position[0, :, 0], [0, 2.125, 4])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_reservoir_axis_and_tail(dtype, count):
    data = _case(dtype, count)
    data['fixed_temperature'][:] = True
    data['weights'][:, 0] = [.25, .75]
    source = np.arange(count) % 19
    source[-1] = 2
    data['specific_enthalpy'][:, 0] = 5 + 2 * source
    result = _step(data)
    np.testing.assert_array_equal(result.external_heat, 8 - source)
    np.testing.assert_array_equal(result.compensation, (8 - source[:, None]) * [.25, .75, 0])
    np.testing.assert_array_equal(result.node_temperature, data['node_temperature'], strict=True)
    np.testing.assert_array_equal(result.particle_temperature[:, 0], (3 * source + 8) / 4)


@pytest.mark.parametrize('reverse', [False, True])
def test_same_frame_shared_and_ordered_sweep(dtype, reverse):
    data = _case(dtype)
    data['attached'][:] = True
    data['segment_valid'][:] = True
    data['node_temperature'][:] = [4, 12, 4]
    data['weights'][0, 0] = [.5, .5]
    if reverse:
        for name in ('weights', 'attachment_particle_id', 'attachment_segment_id', 'conductance'):
            data[name] = data[name][:, ::-1]
    result = _step(data)
    order = slice(None, None, -1 if reverse else 1)
    np.testing.assert_array_equal(result.point_temperature[0, order], [8, 8, 10])
    np.testing.assert_array_equal(result.exchange[0, order], [16, 16, -10])
    np.testing.assert_array_equal(result.particle_heat, [[-32, 10]])
    np.testing.assert_array_equal(result.node_heat, [[5.5, 8.5, 8]])
    np.testing.assert_array_equal(result.node_temperature, [[6.75, 14.125, 12]])
    np.testing.assert_array_equal(result.effective_length, [[2.609375, 3.265625]])
    first = .609375 / 2
    second = (1.265625 + first) / 3
    _numeric(result.position[0, :, 0], [0, 2 + first - second, 4 + second])


def _numeric(actual, expected):
    reference = np.asarray(expected, float)
    ratio = abs(actual.astype(float) - reference) / ((abs(reference) + 1) * 16 * np.finfo(actual.dtype).eps)
    assert ratio.max() <= 1


def test_material_crossing(dtype):
    data = _case(dtype)
    data['mass'][0, 0] = 1
    data['material'][0, 0] = 1
    data['specific_enthalpy'][0, 0] = 25
    data['node_temperature'][0, 0] = -8
    result = _step(data)
    np.testing.assert_array_equal(result.exchange, [[20, 0, 0]])
    np.testing.assert_array_equal(result.specific_enthalpy, [[5, 5]])
    _numeric(result.particle_temperature, [[4 * (np.sqrt(5) - 1), 0]])


def test_identity_swap(dtype):
    data = _case(dtype, 2)
    data['particle_id'][1] = [11, 41]
    data['node_id'][1] = [20, 90, 60]
    data['segment_id'][1] = [33, 77]
    data['segment_valid'][1] = [False, True]
    data['node_temperature'][1] = [8, 4, 12]
    data['weights'][1, 0] = [.25, .75]
    result = _step(data)
    np.testing.assert_array_equal(result.exchange[:, 0], [16, -11])
    np.testing.assert_array_equal(result.particle_heat[1], [0, 11])
    np.testing.assert_array_equal(result.node_heat[1], [-2.75, 0, -8.25])
    np.testing.assert_array_equal(result.effective_length[1], [2, 1.296875])


@pytest.mark.parametrize(('field', 'value'), [
    ('attached', False), ('particle_valid', False), ('particle_id', -1), ('mass', 0), ('segment_valid', False),
    ('attachment_particle_id', 42), ('attachment_segment_id', -1), ('node_valid', False), ('node_id', 999)])
def test_inactive(dtype, field, value):
    data = _case(dtype)
    data[field][0, 0] = value
    data['weights'][0, 0] = np.nan
    data['conductance'][0, 0] = np.nan
    result = _step(data)
    for name in ('active', 'exchange', 'point_temperature', 'node_heat', 'particle_heat', 'external_heat'):
        assert not getattr(result, name).any()
    for name in ('position', 'node_temperature', 'specific_enthalpy'):
        assert getattr(result, name).tobytes() == data[name].tobytes()


def test_detached_still_projects(dtype):
    data = _case(dtype)
    data['attached'][:] = False
    data['node_temperature'][:] = 12
    result = _step(data)
    np.testing.assert_array_equal(result.effective_length, [[3, 2]])
    np.testing.assert_array_equal(result.position[0, :, 0], [0, 2.5, 4])


def test_missing_endpoint_disables_both_paths(dtype):
    data = _case(dtype)
    data['endpoint_id'][0, 0, 1] = -1
    data['node_temperature'][:] = 12
    data['compliance'][0, 0] = np.nan
    result = _step(data)
    assert not result.active.any()
    assert not result.multiplier.any()
    np.testing.assert_array_equal(result.effective_length, data['rest_length'], strict=True)
    np.testing.assert_array_equal(result.position, data['position'], strict=True)


def test_opposite_reservoirs_and_insulated_point(dtype):
    data = _case(dtype)
    data['attached'][:] = True
    data['attachment_segment_id'][:] = 77
    data['fixed_temperature'][:] = True
    data['conductance'][0, 1] = 0
    result = _step(data)
    assert result.active.all()
    np.testing.assert_array_equal(result.point_temperature, [[8, 8, 8]])
    np.testing.assert_array_equal(result.exchange, [[16, 0, -8]])
    np.testing.assert_array_equal(result.compensation, [[-14, 6, 0]])
    np.testing.assert_array_equal(result.external_heat, [-8])
    np.testing.assert_array_equal(result.node_temperature, data['node_temperature'], strict=True)


@pytest.mark.parametrize(('field', 'value'), [('node_id', 20), ('capacity', 0), ('conductance', -1),
                                             ('weights', [.5, .25]), ('material', -1)])
def test_invalid_inputs(dtype, field, value):
    data = _case(dtype)
    data[field][0, 0] = value
    with pytest.raises(ValueError):
        heat.run_attached(**data)


@pytest.fixture(params=[np.float64, np.float32])
def reference_dtype(request):
    return request.param


def _mpm_pbd_heat_case(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], dtype=kind), count, axis=0)

    return dict(
        mass=batch([2, 1, 0, 3]), specific_heat=batch([3, 2, 4, 1]), temperature=batch([18, 12, 50, 7]),
        valid=batch([1, 1, 1, 0], bool), grid_shape=(2, 1, 2),
        node_index=batch([[0, 1, 1, -1], [1, 2, 0, 2], [3]*4, [-1]*4], int),
        weight=batch([[2, 1, 1, 9], [2, 1, 0, 1], [1]*4, [1]*4]),
        neighbor_valid=batch([[1, 1, 1, 0], [1]*4, [1]*4, [1]*4], bool),
        pbd_capacity=batch([2, 4, 0, 3]), pbd_temperature=batch([2, 6, 24, 11]),
        pbd_valid=batch([1, 1, 1, 1], bool), fixed=batch([0, 0, 1, 0], bool),
        bindings=np.array([[0, 1], [1, 2], [0, 3]]), weights=batch([[.25, .75], [.5, .5], [1, 0]]),
        point_valid=batch([1, 1, 1], bool), point_index=batch([[0, 1, 1, 3], [1, 2, -1, 3], [3]*4], int),
        point_weight=batch([[1, 2, 1, 2], [1, 3, 7, 1], [1]*4]),
        point_neighbor_valid=batch([[1]*4, [1, 1, 0, 1], [1]*4], bool),
        resistance=batch([2, 1, 4]), dt=dtype(.25))


def _matrix(index, weight, mask, active, available):
    matches = index[:, :, None] == np.arange(len(available))
    values = np.where(mask & (weight > 0), weight, 0)
    dense = (matches * values[:, :, None]).sum(axis=1)
    dense *= active[:, None] & available
    total = dense.sum(axis=1, keepdims=True)
    return dense / np.where(total > 0, total, 1)


def _reference(data, batch):
    def field(name):
        value = data[name][batch]
        return value.astype(np.float64) if value.dtype.kind == 'f' else value

    mass, specific = field('mass'), field('specific_heat')
    particle, pbd = field('temperature'), field('pbd_temperature')
    active = field('valid') & (mass > 0) & (specific > 0)
    scatter = _matrix(field('node_index'), field('weight'), field('neighbor_valid'), active,
                      np.ones(np.prod(data['grid_shape']), bool))
    contribution = np.diag(mass * specific) @ scatter
    capacity = contribution.sum(axis=0)
    heat = contribution.T @ particle
    inverse = np.diag(1 / np.where(capacity > 0, capacity, 1))
    initial = inverse @ heat
    ends = data['bindings']
    fixed, storage = field('fixed'), field('pbd_capacity')
    valid = field('pbd_valid') & (fixed | (storage > 0))
    enabled = field('point_valid') & valid[ends].all(axis=1)
    sample = _matrix(field('point_index'), field('point_weight'), field('point_neighbor_valid'),
                     enabled, capacity > 0)
    supported = sample.any(axis=1)
    bind = (np.eye(len(pbd))[ends] * field('weights')[:, :, None]).sum(axis=1)
    bind[~supported] = 0
    local, bound = sample @ initial, bind @ pbd
    dt = float(np.broadcast_to(data['dt'], (len(data['mass']),))[batch])
    flow = np.diag(dt / field('resistance')) @ (local - bound)
    grid_delta = -sample.T @ flow
    returned = contribution @ inverse @ grid_delta
    received = bind.T @ flow
    mobile = np.where(fixed, 0, received)
    return dict(grid_capacity=capacity, grid_heat=heat, grid_temperature=initial, local_temperature=local,
                point_temperature=bound, exchange=flow, grid_delta=grid_delta,
                grid_temperature_new=inverse @ (heat + grid_delta), particle_heat=returned,
                temperature=particle + returned / np.where(active, mass * specific, 1), pbd_heat=mobile,
                pbd_temperature=pbd + mobile / np.where(fixed | (storage <= 0), 1, storage),
                reaction=received - mobile, no_response=~supported)


def _reference_check(data):
    dtype = data['mass'].dtype
    before = {name: value.copy() for name, value in data.items() if isinstance(value, np.ndarray)}
    expected = [_reference(data, batch) for batch in range(len(data['mass']))]
    result = mpm_pbd_heat.run(**data)
    for name, value in before.items():
        np.testing.assert_array_equal(data[name], value)
    unit = 16 * np.finfo(dtype).eps
    peak = 0
    assert set(result._fields) == set(expected[0])
    for name, actual in result._asdict().items():
        target = np.stack([row[name] for row in expected])
        assert actual.shape == target.shape
        if name == 'no_response':
            np.testing.assert_array_equal(actual, target, strict=True)
            continue
        assert actual.dtype == dtype
        scale = abs(target)
        if name == 'grid_temperature_new':
            initial = np.stack([row['grid_temperature'] for row in expected])
            scale = abs(initial) + abs(target - initial)
        ratio = abs(actual.astype(float) - target) / (unit * (1 + scale))
        assert np.all(ratio <= 1), (name, ratio.max())
        peak = max(peak, ratio.max(initial=0))
    for name, delta in [('temperature', 'particle_heat'), ('pbd_temperature', 'pbd_heat')]:
        unchanged = np.stack([row[delta] == 0 for row in expected])
        assert getattr(result, name)[unchanged].tobytes() == data[name][unchanged].tobytes()
    assert not result.exchange[result.no_response].any()
    mp = data['mass'].astype(float) * data['specific_heat']
    pb = data['pbd_capacity'].astype(float)
    start = np.hstack((mp * data['temperature'], pb * data['pbd_temperature']))
    finish = np.hstack((mp * result.temperature, pb * result.pbd_temperature, result.reaction.astype(float)))
    end_ref = np.hstack((mp * np.stack([row['temperature'] for row in expected]),
                         pb * np.stack([row['pbd_temperature'] for row in expected]),
                         np.stack([row['reaction'] for row in expected])))
    balance = abs(finish.sum(axis=1) - start.sum(axis=1))
    ratio = balance / (unit * (1 + abs(start).sum(axis=1) + abs(end_ref).sum(axis=1)))
    assert np.all(ratio <= 1), ratio.max()
    return result


def test_shared_samples(reference_dtype):
    result = _reference_check(_mpm_pbd_heat_case(reference_dtype))
    np.testing.assert_array_equal(result.grid_capacity, [[3, 4, 1, 0]])
    np.testing.assert_array_equal(result.grid_temperature, [[18, 16.5, 12, 0]])
    np.testing.assert_array_equal(result.exchange, [[1.484375, -.46875, 0]])
    np.testing.assert_array_equal(result.reaction, [[0, 0, -.234375, 0]])


def test_total_heat_from_state(reference_dtype):
    data = _mpm_pbd_heat_case(reference_dtype)
    result = mpm_pbd_heat.run(**data)
    lost = (data['mass'] * data['specific_heat'] * (data['temperature'] - result.temperature)).sum()
    gained = (data['pbd_capacity'] * (result.pbd_temperature - data['pbd_temperature'])).sum()
    assert gained + result.reaction.sum() == 1.015625
    initial_heat = 6 * 18 + 2 * 12
    final_heat = initial_heat - 1.015625
    assert abs(float(lost) - 1.015625) <= 16 * np.finfo(reference_dtype).eps * (initial_heat + final_heat + 1)


@pytest.mark.parametrize('fixed', [False, True])
def test_one_node_return(reference_dtype, fixed):
    data = _mpm_pbd_heat_case(reference_dtype)
    data['node_index'].fill(0)
    data['point_index'].fill(0)
    data['point_valid'][:] = [1, 0, 0]
    data['weights'][0, 0] = [1, 0]
    data['fixed'][0, 0] = fixed
    data['pbd_temperature'][0, 0] = .5
    result = _reference_check(data)
    np.testing.assert_array_equal(result.particle_heat, [[-1.5, -.5, 0, 0]])
    np.testing.assert_array_equal(result.temperature, [[17.75, 11.75, 50, 7]])
    assert result.pbd_temperature[0, 0] == (.5 if fixed else 1.5)
    assert result.reaction.sum() == (2 if fixed else 0)


@pytest.mark.parametrize('mode', ['empty_grid', 'empty_support', 'invalid_end', 'disabled', 'zero_dt', 'equal'])
def test_no_flow(reference_dtype, mode):
    data = _mpm_pbd_heat_case(reference_dtype)
    if mode == 'empty_grid':
        data['grid_shape'] = (0, 2, 1)
        data['neighbor_valid'].fill(False)
        data['point_neighbor_valid'].fill(False)
    elif mode == 'empty_support':
        data['mass'].fill(0)
    elif mode == 'invalid_end':
        data['pbd_valid'][0, 1] = False
    elif mode == 'disabled':
        data['point_valid'].fill(False)
    elif mode == 'zero_dt':
        data['dt'] = reference_dtype(0)
    else:
        data['temperature'].fill(8)
        data['pbd_temperature'].fill(8)
    result = _reference_check(data)
    assert not result.grid_delta.any()
    assert not result.particle_heat.any()
    assert not result.pbd_heat.any()
    assert not result.reaction.any()


@pytest.mark.parametrize('count', [1, 7, 129])
def test_cross_cells(reference_dtype, count):
    data = _mpm_pbd_heat_case(reference_dtype, count)
    rng = np.random.default_rng(56)
    data['grid_shape'] = (5, 3, 2)
    data['dt'] = rng.uniform(.01, .12, count).astype(reference_dtype)
    data['mass'][:, :2] = rng.uniform(.8, 3, (count, 2))
    data['temperature'][:, :2] = rng.uniform(15, 22, (count, 2))
    data['pbd_temperature'][:, 2] = rng.uniform(3, 8, count)
    data['point_valid'][1::3, 1] = False
    data['fixed'][2::4, 0] = True
    position = np.broadcast_to([[.25, .6, .5], [1.25, 1, .3], [3, 1, 1], [2, 0, 0]], (count, 4, 3)).astype(
        reference_dtype)
    position[:, :2] += rng.uniform(-.15, .15, (count, 2, 3)).astype(reference_dtype)
    point = np.broadcast_to([[.75, 1, .2], [1.5, .75, .5], [4, 1, 1]], (count, 3, 3)).astype(reference_dtype)
    for step in range(4):
        for coords, names in [(position, ('node_index', 'weight', 'neighbor_valid')),
                              (point, ('point_index', 'point_weight', 'point_neighbor_valid'))]:
            slots = mpm_quadratic_transfer.run(coords, np.ones(coords.shape[:2], reference_dtype),
                                               np.zeros_like(coords), np.ones(coords.shape[:2], bool), [0]*3, 1,
                                               data['grid_shape'], 0)
            data[names[0]], data[names[1]], data[names[2]] = slots.node_index, slots.weight, slots.neighbor_valid
        result = _reference_check(data)
        if step == 0:
            assert result.no_response[:, 2].all()
        if step == 3:
            assert not result.no_response[:, 2].any()
        data['temperature'], data['pbd_temperature'] = result.temperature, result.pbd_temperature
        position[..., 0] += reference_dtype(.875)
        point[:, :2, 0] += reference_dtype(.625)


@pytest.mark.parametrize('name,value,error', [
    ('resistance', 0, ValueError), ('resistance', np.inf, ValueError), ('weights', -.5, ValueError),
    ('node_index', -1, IndexError), ('point_index', 4, IndexError), ('bindings', 4, IndexError)])
def test_bad_input(reference_dtype, name, value, error):
    data = _mpm_pbd_heat_case(reference_dtype)
    data[name].flat[0] = value
    with pytest.raises(error):
        mpm_pbd_heat.run(**data)


def _mixed():
    data = _case(np.float32, 129)
    data['specific_enthalpy'][19:128, 0] = np.arange(109, dtype=np.float32) / 4 + 29
    data['attached'][19:128:3, 0] = False
    data['fixed_temperature'][20:128:4, 0] = True
    data['fixed_temperature'][1, 1] = True
    data['capacity'][1, 1] = 0
    data['weights'][1, 0] = [.25, .75]
    data['attached'][2] = False
    data['node_temperature'][2] = 12
    data['weights'][2] = np.nan
    data['conductance'][2] = np.nan
    data['specific_enthalpy'][3, 0] = 21
    data['attached'][4] = True
    data['segment_valid'][4] = True
    data['node_temperature'][4] = [4, 12, 4]
    data['weights'][4, 0] = [.5, .5]
    data['mass'][5, 0] = 1
    data['material'][5, 0] = 1
    data['specific_enthalpy'][5, 0] = 25
    data['node_temperature'][5, 0] = -8
    data['particle_id'][6] = [11, 41]
    data['node_id'][6] = [20, 90, 60]
    data['segment_id'][6] = [33, 77]
    data['segment_valid'][6] = [False, True]
    data['node_temperature'][6] = [8, 4, 12]
    data['weights'][6, 0] = [.25, .75]
    data['endpoint_id'][7, 0, 1] = -1
    data['compliance'][7, 0] = np.nan
    data['node_valid'][8, 0] = False
    data['particle_id'][9, 0] = data['attachment_particle_id'][9, 0] = -1
    data['position'][10, 1] = 0
    data['inv_mass'][11] = 0
    data['compliance'][11] = 0
    data['attached'][12] = True
    data['attachment_segment_id'][12] = 77
    data['fixed_temperature'][12] = True
    data['conductance'][12, 1] = 0
    data['particle_id'][13] = [2**30, 2**30 + 1]
    data['attachment_particle_id'][13, 0] = 2**30 + 1
    data['mass'][14, 0] = 0
    data['endpoint_id'][15, 0] = 90
    data['conductance'][16] = 0
    data['attachment_segment_id'][17] = 999
    data['position'][18, 1] = [1, -2, 2]
    data['inv_mass'][18, 0] = .5
    data['rest_length'][18, 0] = 1.75
    data['attachment_particle_id'][-1, 0] = 11
    data['fixed_temperature'][-1, 0] = True
    return data


def _exact(actual, expected):
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def _check(actual, expected, data):
    assert actual._fields == expected._fields == BINDING.writes
    for name, got, ref in zip(BINDING.writes, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype, name
        if name == 'active':
            np.testing.assert_array_equal(got, ref)
            continue
        assert np.isfinite(got).all(), name
        error = abs(got.astype(float) - ref)
        ratio = error / ((1 + abs(ref.astype(float))) * 16 * np.finfo(np.float32).eps)
        assert ratio.max() <= 1, name
    for name in ('point_temperature', 'exchange'):
        _exact(getattr(actual, name)[~expected.active], getattr(expected, name)[~expected.active])
    for name, mask in (('position', (data['inv_mass'] == 0) | ~data['node_valid']),
                       ('node_temperature', data['fixed_temperature'] | (expected.node_heat == 0)),
                       ('specific_enthalpy', expected.particle_heat == 0), ('reaction', data['inv_mass'] > 0),
                       ('multiplier', expected.multiplier == 0), ('compensation', expected.compensation == 0)):
        _exact(getattr(actual, name)[mask], getattr(expected, name)[mask])
    _exact(actual.effective_length[~data['segment_valid']], data['rest_length'][~data['segment_valid']])
    stored = (actual.specific_enthalpy.astype(float) - data['specific_enthalpy']) * data['mass']
    nodes = (actual.node_temperature.astype(float) - data['node_temperature']) * data['capacity']
    balance = stored.sum(axis=1) + nodes.sum(axis=1) - actual.external_heat
    scale = abs(expected.particle_heat).sum(axis=1) + abs(expected.node_heat).sum(axis=1)
    assert (abs(balance) <= 16 * np.finfo(np.float32).eps * (1 + scale + abs(expected.external_heat))).all()


def _launch(kernel, packed, level, folder):
    from nki import _config

    from neuron_sim.coupling.deformable.mpm_pbd_heat import kernel as heat

    batches = []
    for index, args in enumerate(kernel.batches(packed)):
        if level == 'nki':
            outputs = kernel.simulate_batch(*args)
        else:
            compile_trn2 = compiled.namespace()['compile_trn2']
            path = folder / str(index)
            path.mkdir(parents=True)
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(path), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (path / 'log-neuron-cc.txt').read_text()
            stats = resources(path)
            assert 0 < stats['sbuf_bytes_per_partition'] <= 212984
            assert stats['instructions']['DMA'] <= kernel.instructions['DMA']
        assert outputs[0].dtype == np.int32 and np.isin(outputs[0], [0, 1]).all()
        assert all(item.shape[:2] == (128, 1) for item in outputs)
        batches.append(outputs)
    assert len(batches) == (packed.nenv + 127) // 128
    arrays = []
    for name, parts in zip(BINDING.writes, zip(*batches, strict=True), strict=True):
        shape = getattr(packed, name).shape
        result = np.concatenate(parts)[:packed.nenv].reshape(shape)
        arrays.append(result.astype(bool) if name == 'active' else result)
    return heat.AttachmentHeat(*arrays)


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.coupling.deformable.mpm_pbd_heat import kernel as heat

    model, _ = heat.prepare_attached(**_case(np.float32))
    kernel = heat.build(model)
    assert heat.BINDING is BINDING
    assert (kernel.segment, kernel.reads, kernel.writes) == (BINDING.segment, BINDING.reads, BINDING.writes)
    assert 0 < kernel.sbuf_peak <= 212984

    def run(data):
        expected = numpy_ref.run_attached(**data)
        with pytest.MonkeyPatch.context() as guard:
            guard.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
            guard.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
            guard.setattr(numpy_ref, 'run_attached',
                          lambda *args, **kwargs: pytest.fail('kernel called the NumPy reference'))
            topology, packed = heat.prepare_attached(**data)
            assert model == topology
            actual = _launch(kernel, packed, request.param, tmp_path_factory.mktemp('attachment'))
        _check(actual, expected, data)
        return actual

    return run


@pytest.fixture(scope='module')
def mixed(execute):
    return execute(_mixed())


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_attachment(mixed, case):
    env = CASES.index(case) if case != 'tail' else 128
    if case == 'fixed_position':
        assert mixed.node_temperature[env, 0] == 16 and mixed.position[env, 1, 0] == 2.5
    elif case == 'thermostat':
        assert mixed.external_heat[env] == -12 and mixed.position[env, 1, 0] > 2
    elif case == 'detached':
        assert not mixed.active[env].any() and mixed.effective_length[env, 0] == 3
    elif case in ('isothermal', 'zero_rate'):
        assert mixed.active[env, 0] and mixed.exchange[env, 0] == 0
    elif case == 'shared':
        np.testing.assert_array_equal(mixed.node_heat[env], [5.5, 8.5, 8])
        np.testing.assert_array_equal(mixed.effective_length[env], [2.609375, 3.265625])
    elif case == 'curve':
        assert mixed.specific_enthalpy[env, 0] == 5 and 4 < mixed.particle_temperature[env, 0] < 5
    elif case == 'swap':
        np.testing.assert_array_equal(mixed.particle_heat[env], [0, 11])
    elif case in ('coincident', 'pinned'):
        assert mixed.active[env, 0] and mixed.multiplier[env, 0] == 0
    elif case == 'reservoirs':
        np.testing.assert_array_equal(mixed.compensation[env], [-14, 6, 0])
    elif case == 'wide_ids':
        np.testing.assert_array_equal(mixed.particle_heat[env], [0, 8])
    elif case == 'oblique':
        assert mixed.effective_length[env, 0] == 2.75 and mixed.position[env, 0, 2] > 0
    elif case == 'tail':
        assert mixed.external_heat[env] == 8 and mixed.specific_enthalpy[env, 1] == 13
    else:
        assert not mixed.active[env].any() and not mixed.exchange[env].any()


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7])
def test_next_frame(execute, count):
    data = _case(np.float32, count)
    data['fixed_temperature'][1::2, 0] = True
    first = execute(data)
    data.update(specific_enthalpy=first.specific_enthalpy, position=first.position,
                node_temperature=first.node_temperature)
    data['attachment_particle_id'][:, 0] = 11
    data['weights'][:, 0] = [.5, .5]
    data['attached'][2::3, 0] = False
    second = execute(data)
    assert second.exchange[0, 0] == -12 and second.effective_length[0, 0] == 2.4375
    np.testing.assert_array_equal(second.specific_enthalpy[:, 0], first.specific_enthalpy[:, 0])


@pytest.mark.simulator
@pytest.mark.parametrize('group', ['particle', 'node', 'segment'])
def test_nki_duplicate_identity(group):
    from neuron_sim.coupling.deformable.mpm_pbd_heat import kernel as heat

    data = _case(np.float32)
    data[group + '_valid'][:] = True
    data[group + '_id'][0, 1] = data[group + '_id'][0, 0]
    with pytest.raises(ValueError, match='duplicate live identity'):
        heat.prepare_attached(**data)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['old_temperature', 'compensation'])
def test_nki_rejects_fault(monkeypatch, fault):
    from neuron_sim.coupling.deformable.mpm_pbd_heat import kernel as heat

    data = _case(np.float32)
    data['weights'][0, 0] = [.5, .5]
    data['fixed_temperature'][0, 1] = True
    if fault == 'old_temperature':
        original = heat._project_edge

        def stale(cx, *args):
            updated = cx.fields['node_temperature']
            cx.fields['node_temperature'] = heat._conv.Tile(BINDING.reads.index('node_temperature'), 0,
                                                          updated.shape[0], 0, 1)
            original(cx, *args)
            cx.fields['node_temperature'] = updated

        monkeypatch.setattr(heat, '_project_edge', stale)
        field = 'effective_length'
    else:
        monkeypatch.setattr(heat, '_compensate', lambda cx, fixed, gross: cx.select(fixed, gross, 0.))
        field = 'compensation'
    with pytest.raises(AssertionError, match=field):
        _check(heat.run_attached(**data), numpy_ref.run_attached(**data), data)


def _quadratic(count):
    data = _kernel_case(count)
    rng = np.random.default_rng(156)
    data.update(grid_shape=(5, 3, 2), dt=np.float32(.25))
    data['mass'][:] = [2, 1, 0, 3, 0]
    data['specific_heat'][:] = [3, 2, 4, 1, 0]
    data['valid'][:] = [1, 1, 1, 0, 0]
    data['temperature'][:] = [18, 12, 50, 7, 0]
    data['pbd_capacity'][:] = [2, 4, 0, 3]
    data['pbd_temperature'][:] = [2, 6, 24, 11]
    data['fixed'][:] = [0, 0, 1, 0]
    data['point_valid'][:] = [1, 1, 1, 0]
    data['bindings'][2] = [0, 3]
    data['weights'][:, 2] = [1, 0]
    data['resistance'][:, 2] = 4
    for prefix, size in [('', 4), ('point_', 3)]:
        position = rng.uniform(0, [4, 2, 1], (count, size, 3)).astype(np.float32)
        slots = mpm_quadratic_transfer.run(position, np.ones(position.shape[:2], np.float32),
                                            np.zeros_like(position), np.ones(position.shape[:2], bool),
                                            [0]*3, 1, data['grid_shape'], 0)
        for key in ('node_index', 'weight', 'neighbor_valid'):
            name = 'point_index' if prefix and key == 'node_index' else prefix + key
            data[name] = np.pad(getattr(slots, key), ((0, 0), (0, 1), (0, 0)))
    return data


def _kernel_case(count):
    def batch(values, dtype=np.float32):
        return np.repeat(np.array([values], dtype), count, axis=0)

    rng = np.random.default_rng(156)
    data = dict(
        mass=batch([2, 1, 3, 0, 1]), specific_heat=batch([3, 2, 1, 2, 0]),
        temperature=batch([18, 13, 8, 44, 31]), valid=batch([1, 1, 1, 1, 1], bool), grid_shape=(2, 2, 2),
        node_index=batch([[0, 1, 1, -1], [1, 2, 3, 0], [2, 3, 4, 4], [6]*4, [7]*4], np.int32),
        weight=batch([[2, 1, 1, 7], [3, 2, 0, -1], [1, 2, 3, 1], [1]*4, [1]*4]),
        neighbor_valid=batch([[1, 1, 1, 0]] + [[1]*4]*4, bool),
        pbd_capacity=batch([2, 4, 0, 0]), pbd_temperature=batch([2, 6, 23, 41]),
        pbd_valid=batch([1, 1, 1, 1], bool), fixed=batch([0, 0, 1, 0], bool),
        bindings=np.array([[0, 1], [1, 2], [1, 1], [0, 3]]),
        weights=batch([[.25, .75], [.5, .5], [.375, .625], [1, 0]]), point_valid=batch([1]*4, bool),
        point_index=batch([[0, 1, 1, 6], [1, 2, -1, 7], [6, 7, 5, 5], [1, 3, 4, 0]], np.int32),
        point_weight=batch([[1, 3, 1, 9], [1, 3, 8, 2], [2, 1, 4, 1], [1]*4]),
        point_neighbor_valid=batch([[1]*4, [1, 1, 0, 1], [1]*4, [1]*4], bool),
        resistance=batch([2, 1, 3, 0]), dt=np.float32(.125))
    if count > 1:
        data['mass'][:, :3] = rng.uniform(.8, 3, (count, 3))
        data['temperature'][:, :3] += rng.uniform(-2, 2, (count, 3)).astype(np.float32)
        data['dt'] = rng.uniform(.01, .12, count).astype(np.float32)
        data['dt'][0] = 0
        data['fixed'][1::4, 0] = True
        data['point_valid'][2::3, 1] = False
        data['valid'][3::5, 2] = False
    return data


def _configure(data, case, step):
    if case == 'truncated':
        data['neighbor_valid'][:, 0, 0] = False
        data['point_neighbor_valid'][:, 0, 1:3] = False
        data['point_weight'][:, 1, 0] = -1
        data['neighbor_valid'][::2, 1] = False
    elif case == 'empty':
        data['mass'].fill(0)
    elif case == 'subnormal':
        # particle 4, of 2**-136 kg, alone on node 7: a subnormal node capacity that points 1 and 2 sample
        data['mass'][:, 4] = 2.**-136
        data['specific_heat'][:, 4] = 1
    elif case == 'disabled':
        data['pbd_valid'][:, 1] = False
        data['resistance'].fill(0)
        data['weights'].fill(np.nan)
    elif case == 'return':
        data['valid'][:, 2:] = False
        data['node_index'].fill(0)
        data['point_index'].fill(0)
        data['point_valid'][:, 1:] = False
        data['weights'][:, 0] = [1, 0]
        data['pbd_temperature'][:, 0] = 0
        data['temperature'][:, :2] = [20, 4]
        data['resistance'][:, 0] = 1
    elif case in ('moving', 'tail'):
        shift = (np.arange(len(data['mass'])) + step) % 8
        for name in ('node_index', 'point_index'):
            index = data[name]
            index[:] = np.where(index < 0, index, (index + shift[:, None, None]) % 8)
        data['point_index'][:, 2, 0] = (shift + 5 - 2 * step) % 8
        data['weight'][:, 0, 1] += step * .375
        data['point_weight'][:, 1, 1] += step * .25


def _compiled(data, kernel, folder):
    from neuron_sim.coupling.deformable.mpm_pbd_heat import kernel as heat

    from tests.support import compiled

    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert len(outputs) == len(kernel.writes)
        assert outputs[-1].dtype == np.int32 and np.isin(outputs[-1], [0, 1]).all()
        chunks.append(outputs)
    assert len(chunks) == (data.nenv + 127) // 128
    arrays = []
    for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
        values = np.concatenate(parts).reshape(128 * len(chunks), -1)[:data.nenv]
        arrays.append(values.astype(bool) if name == 'no_response' else values)
    return heat.HeatExchange(*arrays)


def _kernel_check(actual, expected, data):
    assert actual._fields == expected._fields
    worst = (0., '', 0)
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.dtype == ref.dtype and got.shape == ref.shape, name
        if name == 'no_response':
            np.testing.assert_array_equal(got, ref)
            continue
        assert np.isfinite(got).all(), name
        scale = abs(ref.astype(np.float64))
        if name == 'grid_temperature_new':
            initial = expected.grid_temperature.astype(np.float64)
            scale = abs(initial) + abs(ref - initial)
        ratio = abs(got.astype(np.float64) - ref) / (LIMIT * (scale + 1))
        location = np.unravel_index(ratio.argmax(), ratio.shape)
        worst = max(worst, (float(ratio[location]), name, int(location[0])))
        assert ratio.max() <= 1, (name, location, got[location], ref[location], ratio.max())
        if name in ('local_temperature', 'point_temperature', 'exchange'):
            mask = expected.no_response
        elif name in ('temperature', 'pbd_temperature'):
            mask = getattr(expected, 'particle_heat' if name == 'temperature' else 'pbd_heat') == 0
        else:
            mask = ref == 0
        np.testing.assert_array_equal(got[mask].view(np.uint32), ref[mask].view(np.uint32), err_msg=name)
    fixed = data['fixed']
    np.testing.assert_array_equal(actual.pbd_temperature[fixed], data['pbd_temperature'][fixed])
    terms = np.concatenate((actual.particle_heat, actual.pbd_heat, actual.reaction), axis=1).astype(np.float64)
    budget = np.concatenate((expected.particle_heat, expected.pbd_heat, expected.reaction), axis=1).astype(np.float64)
    assert np.all(abs(terms.sum(axis=1)) <= LIMIT * (1 + abs(budget).sum(axis=1)))


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'count'), KERNEL_CASES)
def test_heat(level, case, count, tmp_path, monkeypatch):
    from neuron_sim.coupling.deformable.mpm_pbd_heat import kernel as heat

    kernel = None
    previous = None
    for step in range(3 if case == 'moving' else 1):
        data = _quadratic(count) if case == 'quadratic' else _kernel_case(count)
        _configure(data, case, step)
        if previous is not None:
            data.update(temperature=previous.temperature, pbd_temperature=previous.pbd_temperature)
        expected = numpy_ref.run(**data)
        with monkeypatch.context() as guard:
            guard.setattr(numpy_ref, 'run', lambda **kwargs: pytest.fail('kernel invoked the NumPy reference'))
            model, state = heat.prepare(**data)
            if kernel is None:
                kernel = heat.build(model)
                assert kernel.sbuf_peak <= 212984
            if level == 'trn2':
                actual = _compiled(state, kernel, tmp_path / str(step))
            elif case == 'moving':
                output = kernel.simulate(state)
                actual = heat.HeatExchange(*(getattr(output, name) for name in kernel.writes))
            else:
                actual = heat.run(**data)
        _kernel_check(actual, expected, data)
        if case == 'return':
            np.testing.assert_allclose(actual.particle_heat[0, :2], [-1.5, -.5], rtol=LIMIT, atol=LIMIT)
        if case == 'moving':
            unavailable = (step == 0) | ((step == 1) & ~data['valid'][:, 2])
            np.testing.assert_array_equal(actual.no_response[:, 2], unavailable)
        previous = actual


def test_reference_subnormal_node_capacity():
    """A node whose capacity is at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``):
    points skip it, and its particle keeps its temperature. The kernel's reciprocal of that capacity was inf, and so
    were the temperatures sampled there; test_heat's 'subnormal' case checks the device (2026-12-28)."""
    data = _kernel_case(7)
    _configure(data, 'subnormal', 0)
    result = numpy_ref.run(**data)
    assert (0 < result.grid_capacity[:, 7]).all() and (result.grid_capacity[:, 7] <= np.finfo(np.float32).tiny).all()
    np.testing.assert_array_equal(result.particle_heat[:, 4], 0)
    np.testing.assert_array_equal(result.temperature[:, 4], data['temperature'][:, 4])
    for name, field in zip(result._fields, result, strict=True):
        assert np.isfinite(field).all(), name


@pytest.mark.simulator
def test_nki_wrong_return_normalization(monkeypatch):
    from neuron_sim.coupling.deformable.mpm_pbd_heat import kernel as heat

    data = _kernel_case(1)
    _configure(data, 'return', 0)
    original = heat._return_heat

    def wrong(cx, contribution, delta):
        return original(cx, heat._positive(cx, contribution), delta)

    monkeypatch.setattr(heat, '_return_heat', wrong)
    with pytest.raises(AssertionError, match='particle_heat'):
        _kernel_check(heat.run(**data), numpy_ref.run(**data), data)
