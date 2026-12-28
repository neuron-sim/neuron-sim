"""Compare a moving window with a dictionary indexed by world lattice nodes.

The kernel cases cross-check both NKI execution levels against the float32 moving window.
"""

from itertools import product
from math import floor, prod
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.mpm.domain.mpm_grid_recenter import reference as recenter
from neuron_sim.mpm.domain.mpm_grid_recenter import reference as numpy_ref

ANCHOR = (-2, 3, 1)
SPACING = (0.5, 2, 1)


def _reference_case(dtype, coords, shape=(6, 5, 4), spacing=SPACING):
    position = np.asarray(coords, dtype=dtype) * np.asarray(spacing, dtype=dtype) + np.asarray(ANCHOR, dtype=dtype)
    mass = np.ones(position.shape[:2], dtype=dtype)
    ids = np.arange(mass.size, dtype=np.int32).reshape(mass.shape)
    velocity = np.broadcast_to([1, -2, 3], position.shape).astype(dtype)
    velocity[..., 1] += ids % 5
    affine = np.broadcast_to([[1, 2, -3], [0, 1, 2], [-2, 1, 0]], (*position.shape, 3)).astype(dtype) / 4
    affine[..., 0, 1] += ids % 3
    history = dict(material=ids, deformation_gradient=affine + 1, plastic_volume=mass + ids.astype(dtype) / 8)
    return dict(position=position, velocity=velocity, mass=mass, affine=affine, valid=mass > 0, history=history,
                origin=ANCHOR, spacing=spacing, grid_shape=shape, origin_cell=np.zeros((len(mass), 3), np.int64))


def _support(point, anchor, spacing):
    ranges = [range(floor(value) - 2, floor(value) + 3) for value in (point - anchor) / spacing]
    for key in product(*ranges):
        distance = anchor + spacing * key - point
        radius = distance / spacing
        if all(-1.5 < value <= 1.5 for value in radius):
            weight = prod(0.75 - value**2 if value <= 0.5 else (1.5 - value)**2 / 2 for value in abs(radius))
            yield key, distance, weight


def _reference(position, velocity, mass, affine, valid, origin, spacing, grid_shape, origin_cell, history):
    anchor = np.array(origin, float)
    spacing = np.broadcast_to(np.asarray(spacing, float), (3,))
    index = np.full((*mass.shape, 27), -1, np.int32)
    weights = np.zeros(index.shape)
    grid = np.zeros((len(mass), prod(grid_shape)))
    momentum = np.zeros((*grid.shape, 3))
    speed = np.zeros_like(momentum)
    recovered = velocity.astype(float)
    fitted = affine.astype(float)
    low = np.zeros_like(origin_cell)
    high = low - 1
    lower, upper, current = (origin_cell.copy() for _ in range(3))
    occupied = np.zeros(len(mass), bool)
    for env, old in enumerate(origin_cell):
        world = {}
        supports = {}
        for particle in range(mass.shape[1]):
            source = env, particle
            if not valid[source] or mass[source] <= 0:
                continue
            support = list(_support(position[source].astype(float), anchor, spacing))
            assert len(support) == 27
            supports[source] = support
            for key, distance, weight in support:
                total = world.setdefault(key, np.zeros(4))
                amount = float(mass[source]) * weight
                total[0] += amount
                total[1:] += amount * (velocity[source] + affine[source] @ distance)
        if not world:
            continue
        occupied[env] = True
        for axis, width in enumerate(grid_shape):
            values = {key[axis] for key in world}
            low[env, axis], high[env, axis] = min(values), max(values)
            choices = [start for start in range(min(values) - width, min(values) + 1)
                       if values.issubset(range(start, start + width))]
            lower[env, axis], upper[env, axis] = min(choices), max(choices)
            current[env, axis] = min(choices, key=lambda start: abs(start - old[axis]))
        addresses = {tuple(current[env] + local): node for node, local in enumerate(np.ndindex(grid_shape))}
        for key, total in world.items():
            target = env, addresses[key]
            grid[target], momentum[target] = total[0], total[1:]
            if total[0] > np.finfo(mass.dtype).tiny:
                speed[target] = total[1:] / total[0]
        for source, support in supports.items():
            recovered[source] = 0
            cross = np.zeros((3, 3))
            variance = np.zeros(3)
            for slot, (key, distance, weight) in enumerate(support):
                index[*source, slot] = addresses[key]
                weights[*source, slot] = weight
                weighted = weight * speed[env, addresses[key]]
                recovered[source] += weighted
                cross += np.outer(weighted, distance)
                variance += weight * distance**2
            fitted[source] = cross / variance
    return dict(occupied=occupied, node_min=low, node_max=high, origin_min=lower, origin_max=upper,
                origin_cell=current, shift=current - origin_cell, origin=anchor + current * spacing,
                node_index=index, neighbor_valid=index >= 0, weight=weights, grid_mass=grid, grid_momentum=momentum,
                grid_velocity=speed, particle_velocity_new=recovered, affine_new=fitted)


def _reference_check(data):
    expected = _reference(**data)
    inputs = {key: value.view() if isinstance(value, np.ndarray) else value for key, value in data.items()}
    inputs['history'] = {key: field.view() for key, field in data['history'].items()}
    for field in [*inputs.values(), *inputs['history'].values()]:
        if isinstance(field, np.ndarray):
            field.flags.writeable = False
    result = recenter.run(**inputs)
    dtype = data['mass'].dtype
    worst = 0.0
    for name, reference in expected.items():
        actual = getattr(result, name)
        assert actual.shape == reference.shape, name
        assert actual.dtype == (dtype if reference.dtype.kind == 'f' else reference.dtype), name
        if actual.dtype == np.float32:
            finite = np.isfinite(reference)
            assert_array_equal(actual[~finite], reference[~finite])
            error = abs(actual[finite] - reference[finite])
            ratio = error / ((abs(reference[finite]) + 1) * 16 * np.finfo(np.float32).eps)
            peak = ratio.max(initial=0)
            assert peak <= 1, (name, peak)
            worst = max(worst, peak)
        else:
            assert_array_equal(actual, reference, err_msg=name)
    assert result.history.keys() == data['history'].keys()
    for actual, original in [(result.particle_position, data['position']), (result.affine, data['affine']),
                             *((result.history[key], field) for key, field in data['history'].items())]:
        assert actual.dtype == original.dtype and actual.shape == original.shape
        assert actual.tobytes() == original.tobytes()
        assert not np.shares_memory(actual, original)
    inactive = ~(data['valid'] & (data['mass'] > 0))
    for actual, original in [(result.particle_velocity_new, data['velocity']), (result.affine_new, data['affine'])]:
        assert actual[inactive].tobytes() == original[inactive].tobytes()
    empty = expected['grid_mass'] == 0
    for actual in (result.grid_mass, result.grid_momentum, result.grid_velocity):
        assert_array_equal(actual[empty], 0)
    return result


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('point', [(2, 2, 1), (10.25, 2, 1), (-7.25, 2, 1), (3, -8.5, 12.5), (-0.5, 0.5, -1.5)])
def test_single_particle(dtype, point):
    data = _reference_case(dtype, [[point]])
    result = _reference_check(data)
    assert_array_equal(result.particle_velocity_new, data['velocity'])
    assert_array_equal(result.affine_new, data['affine'])
    assert_array_equal(result.grid_mass.sum(), 1)
    assert_array_equal(result.grid_momentum.sum(axis=1), data['velocity'][:, 0])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('spacing', [0.25, SPACING])
def test_shared_layer_exact_fit(dtype, spacing):
    data = _reference_case(dtype, [[[9, -2.25, 3], [11, -2.25, 3]]], (5, 3, 3), spacing)
    result = _reference_check(data)
    assert_array_equal(result.origin_min, result.origin_max)
    assert_array_equal(result.grid_momentum.sum(axis=1), data['velocity'].sum(axis=1))
    assert not np.array_equal(result.particle_velocity_new, data['velocity'])
    assert not np.array_equal(result.affine_new, data['affine'])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_frames_reuse_and_clear(dtype):
    data = _reference_case(dtype, [[[0, 0, 0]]])
    for point in [(12, 4, -5), (11, 3, -5), (10, 3, -6), None, (-10, 2, 9)]:
        data['valid'][:] = point is not None
        if point is not None:
            data['position'][:] = np.array(point) * SPACING + ANCHOR
        old = data['origin_cell'].copy()
        result = _reference_check(data)
        assert_array_equal(data['origin_cell'], old)
        if point is None or point == (11, 3, -5):
            assert_array_equal(result.shift, 0)
        data['origin_cell'] = result.origin_cell


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_environments(dtype, nenv):
    coords = np.zeros((nenv, 4, 3))
    coords[:, :2] = (np.arange(nenv)[:, None, None] % 13 - 6) * np.array([3, -4, 2]) + [0.25, -0.5, 0]
    coords[:, 2:] = 10000
    data = _reference_case(dtype, coords)
    data['origin_cell'][:, 0] = np.arange(nenv) - 4
    data['mass'][:, 1:] = [3, 0, -1]
    data['valid'][1::4] = False
    data['position'][~data['valid']] = np.nan
    data['velocity'][:, 2:] = np.nan
    data['affine'][:, 2:] = np.nan
    data['history']['plastic_volume'][:, 2] = -0.0
    data['velocity'][-1, 1] = [3, -7, 1]
    _reference_check(data)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('shape', [(0, 0, 0), (2, 1, 3), (4, 5, 6)])
def test_no_slots(dtype, shape):
    data = _reference_case(dtype, np.empty((2, 0, 3)), shape)
    data['origin_cell'][1] = [-4, 3, 11]
    _reference_check(data)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('axis', range(3))
def test_atomic_capacity_retry(dtype, axis):
    coords = np.full((7, 2, 3), 9)
    coords[-1, 1, axis] += 3
    data = _reference_case(dtype, coords, (5, 5, 5))
    for field in [*data.values(), *data['history'].values()]:
        if isinstance(field, np.ndarray):
            field.flags.writeable = False
    with pytest.raises(ValueError, match=f'capacity.*environment 6, axis {axis} needs 6'):
        recenter.run(**data)
    data['grid_shape'] = (6, 6, 6)
    _reference_check(data)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_half_cell_requires_whole_stencil(dtype):
    data = _reference_case(dtype, [[[-3.5, 0.5, 1.5]]], (2, 3, 3))
    with pytest.raises(ValueError, match='needs 3'):
        recenter.run(**data)
    data['grid_shape'] = (3, 3, 3)
    result = _reference_check(data)
    assert_array_equal(result.node_index.ravel(), np.arange(27))
    assert np.count_nonzero(result.weight) == 8


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_nonuniform_overlap(dtype):
    data = _reference_case(dtype, [[[8.125, -2.25, 1], [8.875, -1.75, 1.25], [9.25, -2, 1.375]]])
    data['mass'][:] = [0.75, 1.125, 2.25]
    data['velocity'][:] = [[0.125, 0, -0.5], [-0.25, 0.5, 0.125], [0, 0.125, 0.25]]
    data['affine'] /= 4
    _reference_check(data)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_two_feasible_origins(dtype):
    data = _reference_case(dtype, [[[3.25, -1.25, 5], [3.25, -1.25, 5]]], (8, 6, 7))
    data['origin_cell'][:] = [-2, -4, 0]
    first = _reference_check(data)
    data['origin_cell'][:] = [2, -2, 4]
    second = _reference_check(data)
    assert_array_equal(first.shift, 0)
    assert_array_equal(second.shift, 0)
    assert not np.array_equal(first.node_index, second.node_index)
    for name in ('weight', 'particle_velocity_new', 'affine_new'):
        assert_array_equal(getattr(first, name), getattr(second, name))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_stationary_and_masked_outlier(dtype):
    data = _reference_case(dtype, [[[-12, 6, 1], [999, -999, 999]]], (3, 3, 3))
    data['valid'][0, 1] = False
    data['velocity'][0, 0] = 0
    data['affine'][0, 0] = 0
    result = _reference_check(data)
    assert_array_equal(result.grid_mass.sum(), 1)
    assert_array_equal(result.grid_momentum, 0)
    assert_array_equal(result.particle_velocity_new, data['velocity'])


CASES = [('negative', 1), ('exact', 7), ('empty', 7), ('overlap', 7), ('frames', 7),
         ('tail', 129), ('retry', 129), ('half', 1), ('no_slots', 7), ('stationary', 1), ('origins', 7),
         ('subnormal', 7)]
TINY = np.finfo(np.float32).tiny


def _kernel_case(case, count):
    rng = np.random.default_rng(155 + count)
    anchor = np.array([1., -2., .5], np.float32)
    spacing = np.array([.5, 1., .25], np.float32)
    coords = np.broadcast_to(np.array([[-4.125, 2.25, -1.375], [-3.25, 1.75, -1.], [-3., 2., -.875]],
                                      np.float32), (count, 3, 3)).copy()
    coords += (np.arange(count) % 11 - 5)[:, None, None] * np.array([1, -2, 3])
    shape = (5, 4, 4)
    previous = rng.integers(-9, 10, (count, 3))
    valid = np.ones((count, 3), bool)
    mass = rng.uniform(.2, 2., valid.shape).astype(np.float32)
    velocity = rng.uniform(-.7, .7, coords.shape).astype(np.float32)
    affine = rng.uniform(-.4, .4, (*coords.shape, 3)).astype(np.float32)
    if case == 'negative':
        valid[:, 1:] = False
        spacing = np.float32(.5)
    elif case == 'exact':
        coords[:] = [[-3., 0., -5.], [-1., 1., -4.], [-2., 1., -5.]]
    elif case == 'empty':
        valid[:, 0] = False
        mass[:, 1:] = [0., -2.]
    elif case == 'overlap':
        coords += rng.uniform(-.08, .08, coords.shape).astype(np.float32)
    elif case == 'frames':
        valid[:, 2] = False
        previous[:] = np.floor(coords[:, 0]).astype(np.int64) - 1
    elif case == 'origins':
        coords[:] = [2.125, -1.25, 4.375]
        previous[:] = [-1, -3, 2]
    elif case == 'tail':
        valid[1::4] = False
        mass[2::3, 1] = 0.
        mass[3::5, 2] = -1.
        coords[-1] += [77, -10, 5]
    elif case == 'retry':
        coords[-1, 2, 1] += 5
    elif case == 'half':
        coords[:] = [-3.5, -.5, 1.5]
        shape = (3, 3, 3)
    elif case == 'no_slots':
        shape = (0, 0, 0)
        coords, mass, velocity, affine, valid = (field[:, :0] for field in (coords, mass, velocity, affine, valid))
    elif case == 'stationary':
        velocity.fill(0.)
        affine.fill(0.)
    elif case == 'subnormal':
        # particles of 2**-60 kg or less 2**-12 cells past a half-node on every axis: the far node gets quadratic
        # weights 0.5 (2**-12)**2 per axis, 2**-75 in all, and a subnormal mass
        coords[:] = np.array([-3.5, -.5, 1.5], np.float32) + np.float32(2.**-12)
        mass *= np.float32(2.**-61)
    if case != 'frames':
        inactive = ~valid | (mass <= 0)
        coords[inactive] = np.nan
        velocity[inactive] = [np.nan, -0., 17.]
        affine[inactive] = np.nan
    history = {'tag': rng.integers(100, size=mass.shape), 'plastic': affine.copy()}
    return dict(position=anchor + coords * spacing, mass=mass, velocity=velocity, affine=affine, valid=valid,
                origin=anchor, spacing=spacing, grid_shape=shape, history=history, origin_cell=previous)


def _compiled(kernel, state, folder):
    from tests.support import compiled

    chunks = []
    for batch, args in enumerate(kernel.batches(state)):
        path = folder / str(batch)
        path.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert len(outputs) == len(kernel.writes)
        chunks.append(outputs)
    assert len(chunks) == (state.nenv + 127) // 128
    fields = {}
    for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
        shape = getattr(state, name).shape[1:]
        fields[name] = np.concatenate(parts).reshape(-1, *shape)[:state.nenv]
    return state.replace(**fields)


def _kernel_check(result, expected, data):
    assert result._fields == expected._fields
    worst = (0., '')
    inactive = ~data['valid'] | (data['mass'] <= 0)
    for name, actual, ref in zip(result._fields, result, expected, strict=True):
        if name == 'history':
            assert actual.keys() == ref.keys()
            for key, value in actual.items():
                assert value.dtype == ref[key].dtype and value.shape == ref[key].shape
                assert value.tobytes() == ref[key].tobytes()
                assert not np.shares_memory(value, data['history'][key])
            continue
        assert actual.shape == ref.shape and actual.dtype == ref.dtype, name
        if name in ('particle_position', 'affine'):
            assert actual.tobytes() == ref.tobytes()
            assert not np.shares_memory(actual, data['position' if name == 'particle_position' else name])
        elif ref.dtype.kind != 'f':
            np.testing.assert_array_equal(actual, ref, err_msg=name)
        else:
            if name in ('particle_velocity_new', 'affine_new'):
                assert actual[inactive].tobytes() == ref[inactive].tobytes(), name
            if name.startswith('grid_'):
                np.testing.assert_array_equal(actual[expected.grid_mass == 0], 0., err_msg=name)
            finite = np.isfinite(ref)
            np.testing.assert_array_equal(actual[~finite], ref[~finite], err_msg=name)
            target = ref[finite].astype(np.float64)
            ratio = abs(actual[finite] - target) / ((abs(target) + 1) * 16 * np.finfo(np.float32).eps)
            peak = ratio.max(initial=0.)
            assert peak <= 1., (name, peak)
            worst = max(worst, (float(peak), name))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count', CASES, ids=[name for name, _ in CASES])
def test_recenter(level, case, count, monkeypatch, tmp_path):
    from neuron_sim.mpm.domain.mpm_grid_recenter import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    data = _kernel_case(case, count)
    model, state = device.prepare(**data)
    kernel = device.build(model)
    assert kernel.sbuf_peak <= 212984
    reference = numpy_ref.run
    monkeypatch.setattr(numpy_ref, 'run', lambda *args, **kwargs: pytest.fail('called the NumPy reference'))
    result = None
    for frame in range(2 if case in ('frames', 'retry', 'origins') else 1):
        if frame:
            if case == 'frames':
                data['origin_cell'] = result.origin_cell
                data['position'] = data['position'] + np.array([4., -2., .75], np.float32)
                data['valid'] = ~data['valid']
            elif case == 'origins':
                first = result
                data['origin_cell'] = np.tile([1, -2, 3], (count, 1))
            else:
                data['valid'] = data['valid'].copy()
                data['valid'][-1, 2] = False
            new_model, state = device.prepare(**data)
            assert model == new_model
        for field in (*data.values(), *data['history'].values()):
            if isinstance(field, np.ndarray):
                field.flags.writeable = False
        raw = kernel.simulate(state) if level == 'nki' else _compiled(kernel, state, tmp_path / str(frame))
        for name in ('occupied', 'neighbor_valid', 'failure'):
            assert np.isin(getattr(raw, name), [0, 1]).all()
        for name in (*kernel.writes[1:7], 'node_index'):
            values = getattr(raw, name)
            np.testing.assert_array_equal(values, np.rint(values), err_msg=name)
        if case == 'retry' and not frame:
            with pytest.raises(ValueError, match='environment 128, axis 1 needs 8') as failure:
                reference(**data)
            with pytest.raises(ValueError) as actual:
                device.finish(model, raw, data['history'], data['mass'].shape[1])
            assert str(actual.value) == str(failure.value)
            continue
        result = device.finish(model, raw, data['history'], data['mass'].shape[1])
        _kernel_check(result, reference(**data), data)
        if case == 'subnormal':
            subnormal = (result.grid_mass > 0) & (result.grid_mass <= TINY)
            assert subnormal.sum() == count
            assert_array_equal(result.grid_velocity[subnormal], 0)
        if case == 'frames' and frame:
            assert result.shift.any()
        if case == 'origins' and frame:
            assert not first.shift.any() and not result.shift.any()
            assert not np.array_equal(first.node_index, result.node_index)
            np.testing.assert_array_equal(first.weight, result.weight)


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``): velocity 0,
    so the particles' gather is finite and as if it held nothing. The kernel multiplied its momentum by a reciprocal
    that overflows; the kernel case 'subnormal' checks the device (2026-12-28)."""
    data = _kernel_case('subnormal', 7)
    result = numpy_ref.run(**data)
    subnormal = (result.grid_mass > 0) & (result.grid_mass <= TINY)
    assert subnormal.sum() == 7
    assert_array_equal(result.grid_velocity[subnormal], 0)
    for field in (result.grid_velocity, result.particle_velocity_new, result.affine_new):
        assert np.isfinite(field).all()


@pytest.mark.simulator
def test_nki_wrong_basis(monkeypatch):
    from neuron_sim.mpm.domain.mpm_grid_recenter import kernel as device

    data = _kernel_case('negative', 1)
    original = device._basis

    def doubled(cx, offset, delta):
        value = original(cx, offset, delta)
        cx.issue('scale', value, value, 2.)
        return value

    monkeypatch.setattr(device, '_basis', doubled)
    with pytest.raises(AssertionError, match='weight'):
        _kernel_check(device.run(**data), numpy_ref.run(**data), data)
