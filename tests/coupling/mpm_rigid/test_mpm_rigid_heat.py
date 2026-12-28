"""Closed-form exchanges and dense full-grid energy accounting.

Compare every field from both physical launch paths to the float32 NumPy thermal reference.
"""

from itertools import count
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.coupling.mpm_rigid.mpm_rigid_heat.reference import run


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_case(dtype, batch=1):
    return dict(
        position=np.zeros((batch, 1, 3), dtype), mass=np.full((batch, 1), 2, dtype),
        specific_heat=np.full((batch, 1), 3, dtype), temperature=np.full((batch, 1), 4, dtype),
        valid=np.ones((batch, 1), bool), origin=(0, 0, 0), spacing=1, grid_shape=(1, 1, 1),
        dt=np.full(batch, 0.25, dtype), xpos=np.zeros((batch, 1, 3), dtype),
        xquat=np.tile(np.array([1, 0, 0, 0], dtype), (batch, 1, 1)),
        body_capacity=np.full((batch, 1), 4, dtype), body_temperature=np.full((batch, 1), 16, dtype),
        body_id=np.zeros((batch, 1), int), local_point=np.zeros((batch, 1, 3), dtype), conductance=2,
    )


def _exact(result, dtype, values):
    for name, value in zip(result._fields, values, strict=True):
        actual = getattr(result, name)
        assert actual.dtype == (np.bool_ if name == 'bad' else dtype)
        assert_array_equal(actual, value, err_msg=name)


def test_single_node(dtype):
    case = _reference_case(dtype)
    _exact(run(**case), dtype, ([[6]], [[24]], [[4]], [[6]], [[30]], [[5]], [[6]], [[5]],
                                [[-6]], [[14.5]], [False]))
    assert_array_equal(case['temperature'], [[4]])
    assert_array_equal(case['body_temperature'], [[16]])


def test_shared_materials_and_thermostat(dtype):
    case = _reference_case(dtype)
    case.update(position=np.zeros((1, 2, 3), dtype), mass=np.array([[2, 1]], dtype),
                specific_heat=np.array([[1, 6]], dtype), temperature=np.array([[2, 10]], dtype),
                valid=np.ones((1, 2), bool), xpos=np.zeros((1, 2, 3), dtype),
                xquat=np.tile(case['xquat'], (1, 2, 1)), body_capacity=[4, 0], fixed=[False, True],
                body_temperature=np.array([[16, 0]], dtype), body_id=[0, 1, 0], conductance=[3, 1, 2])
    _exact(run(**case), dtype, ([[8]], [[64]], [[8]], [[8]], [[72]], [[9]], [[2, 6]], [[3, 11]],
                                [[-10, 2]], [[13.5, 0]], [False]))


def test_two_steps_reverse(dtype):
    ratios = []

    def check(actual, expected):
        reference = np.asarray(expected, float)
        assert actual.shape == reference.shape and actual.dtype == dtype
        assert_array_equal(actual[reference == 0], 0)
        ratios.append(np.max(abs(actual - reference) / (16 * np.finfo(dtype).eps * (abs(reference) + 1))))

    case = _reference_case(dtype)
    case.update(grid_shape=(5, 1, 1), position=np.array([[[0, 0, 0], [4, 0, 0]]], dtype),
                mass=np.ones((1, 2), dtype), specific_heat=np.full((1, 2), 4, dtype),
                temperature=np.array([[4, 26]], dtype), valid=np.ones((1, 2), bool),
                local_point=[0, 1, 0], xpos=np.array([[[0, -1, 0]]], dtype))
    first = run(**case)
    check(first.boundary_heat, [[36/7, 6/7, 0, 0, 0]])
    check(first.particle_heat, [[6, 0]])
    check(first.particle_temperature, [[5.5, 26]])
    check(first.body_temperature, [[14.5]])
    check(first.body_heat, [[-6]])
    case.update(temperature=first.particle_temperature, body_temperature=first.body_temperature,
                xpos=np.array([[[4, 1, 0]]], dtype), xquat=np.array([[[0, 1, 0, 0]]], dtype))
    second = run(**case)
    check(second.grid_heat, [[132/7, 22/7, 0, 104/7, 624/7]])
    check(second.boundary_heat, [[0, 0, 0, -5.75/7, -34.5/7]])
    check(second.particle_heat, [[0, -5.75]])
    check(second.particle_temperature, [[5.5, 24.5625]])
    check(second.body_heat, [[5.75]])
    check(second.body_temperature, [[15.9375]])
    assert_array_equal(first.particle_temperature[:, 1], [26])
    assert_array_equal(second.particle_temperature[:, 0], [5.5])
    assert np.all(np.array(ratios) <= 1), ratios


@pytest.mark.parametrize('mode', ['empty', 'outside', 'disabled', 'zero_step', 'zero_mass', 'zero_specific'])
def test_no_response(dtype, mode):
    case = _reference_case(dtype)
    if mode == 'empty':
        case['valid'][:] = False
        case['position'][:] = np.nan
    elif mode == 'outside':
        case['xpos'][:] = 10
    elif mode == 'disabled':
        case.update(enabled=False, body_id=[-1], local_point=[np.nan] * 3)
    elif mode == 'zero_step':
        case['dt'][:] = 0
    elif mode == 'zero_mass':
        case['mass'][:] = 0
    else:
        case['specific_heat'][:] = 0
    result = run(**case)
    assert_array_equal(result.bad, [False])
    assert_array_equal(result.grid_capacity, [[6 if mode in ('outside', 'disabled', 'zero_step') else 0]])
    assert_array_equal(result.grid_heat_new, result.grid_heat)
    assert_array_equal(result.grid_temperature_new, result.grid_temperature)
    assert_array_equal(result.particle_temperature, case['temperature'])
    assert_array_equal(result.body_temperature, case['body_temperature'])
    for field in (result.particle_heat, result.body_heat, result.boundary_heat):
        assert_array_equal(field, [[0]])


def test_empty_samples_no_mixing(dtype):
    case = _reference_case(dtype)
    case.update(position=np.zeros((1, 2, 3), dtype), mass=np.ones((1, 2), dtype),
                specific_heat=np.array([[2, 6]], dtype), temperature=np.array([[2, 10]], dtype),
                valid=np.ones((1, 2), bool), body_id=np.empty(0, int), local_point=np.empty((0, 3), dtype))
    _exact(run(**case), dtype, ([[8]], [[64]], [[8]], [[0]], [[64]], [[8]], [[0, 0]], [[2, 10]],
                                [[0]], [[16]], [False]))


def test_empty_particles(dtype):
    case = _reference_case(dtype)
    for name in ('position', 'mass', 'specific_heat', 'temperature', 'valid'):
        case[name] = case[name][:, :0]
    _exact(run(**case), dtype, ([[0]], [[0]], [[0]], [[0]], [[0]], [[0]], [[]], [[]], [[0]], [[16]], [False]))


def test_bad_rows(dtype):
    case = _reference_case(dtype, 7)
    case['position'][1] = np.nan
    case['body_id'][2] = -1
    case['body_capacity'][3] = 0
    case['xquat'][4] = np.inf
    case['mass'][5] = np.finfo(dtype).max
    with np.errstate(all='raise'):
        result = run(**case)
    assert_array_equal(result.bad, [False, True, True, True, True, True, False])
    for field, expected in zip(result[:-1], (6, 24, 4, 6, 30, 5, 6, 5, -6, 14.5), strict=True):
        assert_array_equal(field[~result.bad], expected)
    assert_array_equal(result.particle_temperature[result.bad], 4)
    assert_array_equal(result.body_temperature[result.bad], 16)
    for field in (*result[:7], result.body_heat):
        assert_array_equal(field[result.bad], 0)


def _dense(case):
    nodes = np.array(list(np.ndindex(case['grid_shape'])))

    def basis(points, occupied):
        coords = (points.astype(float) - case['origin']) / case['spacing']
        dist = abs(coords[:, :, None, :] - nodes)
        axis = np.where(dist < 0.5, 0.75 - dist**2, np.maximum(1.5 - dist, 0)**2 / 2)
        raw = axis.prod(-1) * occupied
        total = raw.sum(-1, keepdims=True)
        return raw / np.where(total == 0, 1, total)

    mapping = basis(case['position'], True)
    particle_capacity = case['mass'].astype(float) * case['specific_heat']
    capacity_map = mapping * particle_capacity[..., None]
    capacity = capacity_map.sum(1)
    heat = (capacity_map * case['temperature'][..., None]).sum(1)
    divisor = np.where(capacity > 0, capacity, 1)
    initial = heat / divisor
    ids = case['body_id']
    world = case['xpos'][:, ids].astype(float) + case['local_point'][:, [2, 0, 1]]
    contact = basis(world, (capacity > 0)[:, None])
    difference = case['body_temperature'][:, ids, None] - initial[:, None]
    edges = contact * difference * case['conductance'][None, :, None] * case['dt'][:, None, None]
    change = edges.sum(1)
    reaction = -edges.sum(-1) @ np.eye(2)[ids]
    received = (capacity_map * (change / divisor)[:, None]).sum(-1)
    return (capacity, heat, initial, change, heat + change, (heat + change) / divisor,
            received, case['temperature'] + received / particle_capacity,
            reaction, case['body_temperature'] + reaction / case['body_capacity'])


@pytest.mark.parametrize('batch', [1, 7, 129])
def test_dense_balance(dtype, batch):
    rng = np.random.default_rng(34)
    case = _reference_case(dtype, batch)
    case.update(grid_shape=(4, 3, 5), origin=(-1, 1, 0), spacing=(0.5, 2, 1),
                position=rng.integers([-9, 6, -1], [6, 39, 33], (batch, 6, 3)).astype(dtype) / 8,
                mass=rng.uniform(1, 4, (batch, 6)).astype(dtype), valid=np.ones((batch, 6), bool),
                specific_heat=rng.uniform(1, 3, (batch, 6)).astype(dtype),
                temperature=rng.uniform(2, 8, (batch, 6)).astype(dtype),
                xpos=rng.integers([-6, 10, 6], [3, 32, 25], (batch, 2, 3)).astype(dtype) / 8,
                xquat=np.full((batch, 2, 4), 0.5, dtype), body_capacity=[7, 9],
                body_temperature=rng.uniform(10, 18, (batch, 2)).astype(dtype), body_id=[1, 0, 1],
                local_point=np.array([[1, 0, 0.25], [-0.5, 1, -0.25], [0, 0, 0]], dtype),
                dt=rng.uniform(0.001, 0.01, batch).astype(dtype), conductance=np.array([1, 2, 3], dtype))
    result = run(**case)
    assert_array_equal(result.bad, np.zeros(batch, bool))
    expected = _dense(case)
    limit = 16 * np.finfo(dtype).eps
    ratios = []
    for actual, reference in zip(result[:-1], expected, strict=True):
        assert actual.dtype == dtype and actual.shape == reference.shape
        ratios.append(np.max(abs(actual - reference) / (limit * (abs(reference) + 1))))
        assert_array_equal(actual[reference == 0], 0)
    for index in (3, 6):
        residual = result[index].sum(1, dtype=float) + result.body_heat.sum(1, dtype=float)
        scale = abs(expected[index]).sum(1) + abs(expected[8]).sum(1) + 1
        ratios.append(np.max(abs(residual) / (limit * scale)))
    capacity = case['mass'].astype(float) * case['specific_heat']
    initial = (capacity * case['temperature']).sum(1) + case['body_temperature'] @ np.array([7., 9.])
    final = (capacity * result.particle_temperature).sum(1) + result.body_temperature @ np.array([7., 9.])
    ratios.append(np.max(abs(final - initial) / (limit * (2 * initial + 1))))
    assert np.all(np.array(ratios) <= 1), ratios


CASES = [('empty', 1), ('shared', 7), ('fixed', 1), ('pose', 7), ('materials', 7), ('two_steps', 7),
         ('isolated', 7), ('tail', 129), ('clipped', 3), ('node_mask', 7), ('subnormal', 7)]


def _kernel_case(mode, batch):
    from neuron_sim.coupling.mpm_rigid.mpm_rigid_heat.kernel import BINDING, Grid, HeatData

    model = Grid(3, 2, 2, 3, (3, 2, 2), origin=(-1., 0., 0.), spacing=(1., .5, 2.))

    def repeat(values, dtype=np.float32):
        return np.repeat(np.array([values], dtype=dtype), batch, axis=0)

    values = dict(
        position=repeat([[-1., 0., 0.], [-.25, .25, .5], [.75, .375, 1.75]]),
        mass=repeat([2, 1, 3]), specific_heat=repeat([1, 4]), material_id=repeat([0, 1, 0], np.int32),
        valid=repeat([True, True, True], bool), temperature=repeat([2, 6, 10]), dt=repeat(.0625),
        xpos=repeat([[-.75, .125, 0.], [.75, .25, 1.5]]), xquat=repeat([[1, 0, 0, 0], [1, 0, 0, 0]]),
        body_capacity=repeat([8, 4]), body_temperature=repeat([16, -1]), body_id=repeat([0, 1, 0], np.int32),
        local_point=repeat([[.5, 0., .5], [0., 0., 0.], [.25, .25, 0.]]), conductance=repeat([2, 1, .5]),
        enabled=repeat([True, True, True], bool), fixed=repeat([False, False], bool),
        grid_valid=np.ones((batch, 12), bool),
    )
    for name in BINDING.writes[:6]:
        values[name] = np.zeros((batch, 12), np.float32)
    data = HeatData(batch, np.float32, **values, particle_heat=repeat([0, 0, 0]),
                    particle_temperature=repeat([0, 0, 0]), body_heat=repeat([0, 0]), bad=repeat(False, bool))
    data.temperature[:, 0] += np.arange(batch) % 5 * .25
    if mode == 'empty':
        data.valid[:] = False
        data.position[:] = np.nan
    elif mode == 'shared':
        data.position[:, 1] = data.position[:, 0]
        data.body_id[1::2] = [1, 0, 1]
        data.valid[::2, 2] = False
    elif mode == 'fixed':
        data.fixed[:, 0] = True
        data.body_capacity[:, 0] = 0.
    elif mode == 'pose':
        data.xquat[1:, 0] = [0., 0., 0., 1.]
        data.xpos[2:, 0, 0] += 1.
    elif mode == 'materials':
        data.material_id[1::2] = [1, 0, 1]
        data.specific_heat[2::3, 1] = 0.
    elif mode == 'isolated':
        data.dt[0] = -1.
        data.body_id[1, 1] = -1
        data.mass[2, 0] = np.nan
        data.xquat[3, 0] = 0.
        data.enabled[4, 0] = False
        data.local_point[4, 0] = np.nan
        data.body_capacity[5, 1] = 0.
    elif mode == 'tail':
        data.dt[:] = (1 + np.arange(batch) % 4) / 64
        data.position[::3, 1, 0] += .25
        data.material_id[-1] = [1, 1, 1]
        data.body_temperature[-1] = [8., 18.]
    elif mode == 'clipped':
        data.position[:, 0] = [-2.25, .25, .125]
        data.position[:, 2] = [9., 0., 0.]
        data.xpos[1] = 10.
        data.dt[2] = 0.
    elif mode == 'node_mask':
        data.grid_valid[::2, 8:] = False
    elif mode == 'subnormal':
        # particle 2, of 2**-136 kg, alone on the x = 1 nodes that body 1's sample covers: subnormal node capacities
        data.mass[:, 2] = 2.**-136
        data.valid[:, 1] = False
    return model, data


def test_reference_subnormal_node_capacity():
    """A node whose capacity is at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``):
    samples skip it, and no environment is flagged. Particle 1, of 2**-136 kg, is alone on nodes 2 and 3, which the
    sample at x = 2 reaches with node 1. Their heat change over that capacity overflowed on every device before, so
    every environment was flagged and rolled back; test_nki's 'subnormal' case checks the device (2026-12-28)."""
    case = _reference_case(np.float32, 7)
    case.update(position=np.tile(np.array([[0, 0, 0], [3, 0, 0]], np.float32), (7, 1, 1)),
                mass=np.tile(np.array([2, 2.**-136], np.float32), (7, 1)),
                specific_heat=np.tile(np.array([3, 1], np.float32), (7, 1)),
                temperature=np.tile(np.array([4, 9], np.float32), (7, 1)), valid=np.ones((7, 2), bool),
                grid_shape=(4, 1, 1), xpos=np.tile(np.array([[2, 0, 0]], np.float32), (7, 1, 1)))
    result = run(**case)
    assert not result.bad.any()
    small = (result.grid_capacity > 0) & (result.grid_capacity <= np.finfo(np.float32).tiny)
    assert small[:, 2:].all()
    assert_array_equal(result.grid_temperature[small], 0)
    assert_array_equal(result.boundary_heat[small], 0)
    assert_array_equal(result.particle_temperature[:, 1], case['temperature'][:, 1])
    assert (result.body_heat != 0).all()


def _reference(model, data):
    from neuron_sim.coupling.mpm_rigid.mpm_rigid_heat.kernel import BINDING

    fields = {name: getattr(data, name) for name in BINDING.reads if name not in ('material_id', 'grid_valid')}
    fields['specific_heat'] = np.take_along_axis(data.specific_heat, data.material_id, axis=1)
    result = run(**fields, origin=model.origin, spacing=model.spacing, grid_shape=model.grid_shape)
    cropped = ~data.grid_valid.all(axis=1)
    if cropped.any():
        np.testing.assert_array_equal(data.grid_valid[cropped], np.broadcast_to(np.arange(12) < 8, (cropped.sum(), 12)))
        smaller = run(**{name: value[cropped] for name, value in fields.items()},
                      origin=model.origin, spacing=model.spacing, grid_shape=(2, 2, 2))
        for target, source in zip(result, smaller, strict=True):
            target[cropped] = np.pad(source, ((0, 0), (0, 4))) if source.shape[1:] == (8,) else source
    return result


def _compare(actual, expected, data):
    from neuron_sim.coupling.mpm_rigid.mpm_rigid_heat.kernel import BINDING

    assert BINDING.writes == expected._fields
    maximum = 0.
    for name, reference in expected._asdict().items():
        observed = getattr(actual, name)
        assert observed.shape == reference.shape and observed.dtype == reference.dtype
        if name == 'bad':
            np.testing.assert_array_equal(observed, reference)
            continue
        np.testing.assert_array_equal(np.isnan(observed), np.isnan(reference), err_msg=name)
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(observed[~finite], reference[~finite], err_msg=name)
        target = reference[finite].astype(np.float64)
        ratio = abs(observed[finite] - target) / (16 * np.finfo(np.float32).eps * (abs(target) + 1))
        maximum = max(maximum, ratio.max(initial=0.))
        assert maximum <= 1, (name, maximum, observed, reference)
        if name in ('particle_temperature', 'body_temperature'):
            unchanged = expected.particle_heat == 0 if name == 'particle_temperature' else (
                data.fixed | (expected.body_heat == 0))
            np.testing.assert_array_equal(observed[unchanged].view('u4'), reference[unchanged].view('u4'))
        else:
            np.testing.assert_array_equal(observed[reference == 0], 0., err_msg=name)


def _check(mode, batch, launch):
    model, data = _kernel_case(mode, batch)
    expected = _reference(model, data)
    actual = launch(model, data)
    _compare(actual, expected, data)
    if mode == 'two_steps':
        data.xquat[:, 0] = [0., 0., 1., 0.]
        data.xpos[:, 0] = [.875, .25, 1.75]
        data.material_id[:, 0] = 1
        data.valid[::2, 1] = False
        next_data = data.replace(temperature=actual.particle_temperature, body_temperature=actual.body_temperature)
        next_ref = data.replace(temperature=expected.particle_temperature, body_temperature=expected.body_temperature)
        _compare(launch(model, next_data), _reference(model, next_ref), next_ref)


@pytest.mark.simulator
@pytest.mark.filterwarnings('error::RuntimeWarning')
@pytest.mark.parametrize(('mode', 'batch'), CASES)
def test_nki(mode, batch):
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only
    from neuron_sim.coupling.mpm_rigid.mpm_rigid_heat.kernel import BINDING

    def simulate(model, data):
        with simulator_only():
            result, info = _conv.run_segment(model, data, BINDING.segment)
        assert info['executed'] == 'simulator' and info['sbuf_peak'] <= _conv.CAPACITY
        assert info['instructions']['DMA'] == 28 * ((batch + 127) // 128)
        return result

    _check(mode, batch, simulate)


@pytest.mark.compiled
@pytest.mark.filterwarnings('error::RuntimeWarning')
@pytest.mark.parametrize(('mode', 'batch'), CASES)
def test_trn2(mode, batch, tmp_path, monkeypatch):
    from neuron_sim.coupling.mpm_rigid.mpm_rigid_heat.kernel import build
    from tests.support.compiled import compile_trn2, instruction_counts

    launches = count()

    def compiled(model, data):
        kernel = model.cache('compiled', lambda: build(model))
        chunks = {name: [] for name in kernel.writes}
        for args in kernel.batches(data):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            instruction_counts(folder)
            for name, output in zip(kernel.writes, outputs, strict=True):
                host = getattr(data, name)
                assert output.dtype == (np.int32 if name == 'bad' else np.float32)
                if name == 'bad':
                    assert np.isin(output, [0, 1]).all()
                chunks[name].append(output.reshape(128, *host.shape[1:]).astype(host.dtype, copy=False))
        return data.replace(**{name: np.concatenate(parts)[:batch] for name, parts in chunks.items()})

    _check(mode, batch, compiled)
