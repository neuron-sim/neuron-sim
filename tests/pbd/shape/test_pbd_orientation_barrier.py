"""Closed-form, directional and independent determinant checks for the barrier, then the same resident
projection exercised on NKI and lowered trn2 instructions.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_orientation_barrier.reference import _geometry, pbd_orientation_barrier
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_case(dtype, count=1, cells=((0, 1, 2, 3),)):
    reference = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 2], [0, 0, -1]], dtype)
    position = np.repeat(reference[None], count, axis=0)
    shape = (count, len(cells))
    return dict(timestep=dtype(0.5), reference=reference, position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones(position.shape[:2], dtype),
                valid=np.ones(position.shape[:2], bool), endpoints=np.array(cells, np.int32).reshape(-1, 4),
                min_ratio=np.full(shape, 0.25, dtype), compliance=np.zeros(shape, dtype),
                constraint_valid=np.ones(shape, bool), iterations=1)


def _run(data):
    snapshots = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = pbd_orientation_barrier(**data)
    for key, before in snapshots.items():
        assert data[key].tobytes() == before.tobytes()
    for index, field in enumerate(result):
        assert field.shape == data['position' if index < 3 else 'min_ratio'].shape
        assert field.dtype == (bool if index == 5 else data['position'].dtype)
        assert np.isfinite(field).all()
    assert (result.multiplier >= 0).all()
    stationary = ~data['valid'] | (data['inv_mass'] == 0)
    start = np.where(data['valid'][..., None], data['position'], 0)
    for field in (result.predicted_position, result.position):
        assert field[stationary].tobytes() == start[stationary].tobytes()
    assert result.velocity[stationary].tobytes() == np.zeros_like(start[stationary]).tobytes()
    return result


@pytest.mark.parametrize('sign', [1, -1])
@pytest.mark.parametrize('ratio', [1, 0.25, 0.125, 0, -1])
@pytest.mark.parametrize('soft', [False, True])
def test_fixed_base(dtype, ratio, sign, soft):
    data = _reference_case(dtype)
    data['reference'][3, 2] *= sign
    data['position'][0, 3, 2] = 2 * sign * ratio
    data['position'][0, 0, 0] = -0.0
    data['inv_mass'][0, :4] = [0, 0, 0, 2]
    data['velocity'][0, :3] = 7
    data['compliance'][:] = 0.125 if soft else 0
    data['iterations'] = 4
    result = _run(data)
    impulse = max(0, 0.25 - ratio) * (1 if soft else 2)
    expected = data['position'].copy()
    expected[0, 3, 2] += sign * impulse
    assert result.position.tobytes() == expected.tobytes()
    assert result.predicted_position.tobytes() == data['position'].tobytes()
    np.testing.assert_array_equal(result.velocity, 2 * (expected - data['position']))
    assert result.solvable.item()
    assert result.multiplier.item() == impulse
    assert result.volume_ratio.item() == ratio + impulse / 2


@pytest.mark.parametrize('mode', ['singular', 'fixed', 'collinear', 'disabled', 'invalid', 'empty'])
def test_no_response(dtype, mode):
    data = _reference_case(dtype, cells=() if mode == 'empty' else ((0, 1, 2, 3),))
    data['position'][0, 3, 2] = -2
    data['iterations'] = 3
    data['compliance'][:] = 0.25
    if mode == 'singular':
        data['reference'][3] = [1, 1, 0]
    elif mode == 'fixed':
        data['inv_mass'][:] = 0
    elif mode == 'collinear':
        data['position'][:, :, 1:] = 0
    elif mode == 'disabled':
        data['constraint_valid'][:] = False
    elif mode == 'invalid':
        data['valid'][0, 3] = False
    result = _run(data)
    expected = np.where(data['valid'][..., None], data['position'], 0)
    assert result.position.tobytes() == expected.tobytes()
    for field in (result.velocity, result.multiplier, result.solvable):
        assert field.tobytes() == np.zeros_like(field).tobytes()
    np.testing.assert_array_equal(result.volume_ratio, -1 if mode in ('fixed', 'disabled') else 0)


def test_mixed_reference_and_free_motion(dtype):
    data = _reference_case(dtype, 2, ((0, 1, 2, 3), (0, 1, 2, 4)))
    data['reference'][4] = [1, 1, 0]
    data['inv_mass'][:, :3] = 0
    data['velocity'][:, 3, 2] = [-8, -1]
    data['acceleration'][:, 3, 2] = 2
    data['velocity'][:, 4, 0] = 0.5
    result = _run(data)
    np.testing.assert_array_equal(result.predicted_position[:, 3, 2], [-1.5, 2])
    np.testing.assert_array_equal(result.position[:, 3, 2], [0.5, 2])
    np.testing.assert_array_equal(result.velocity[:, 3, 2], [-3, 0])
    np.testing.assert_array_equal(result.position[:, 4, 0], [0.25, 0.25])
    np.testing.assert_array_equal(result.solvable, [[True, False], [True, False]])
    np.testing.assert_array_equal(result.multiplier, [[4, 0], [0, 0]])
    np.testing.assert_array_equal(result.volume_ratio, [[0.25, 0], [1, 0]])


def test_release_at_shared_node(dtype):
    data = _reference_case(dtype, cells=((0, 1, 2, 3), (0, 1, 4, 3)))
    data['reference'][4] = data['position'][0, 4] = [0, -1, 0]
    data['position'][0, 3, 2] = 0.375
    data['min_ratio'][0, 1] = 0.5625
    data['inv_mass'][0] = [0, 0, 0, 1, 0]
    first = _run(data)
    # Both cells bind at ratio 0.1875 with d(ratio)/dz = 0.5 and response 0.25: changes 0.25 and 1.5. Nodes 0, 1 and
    # 3 carry both cells, so each change is halved, for the multiplier and the motion alike (the plain sum over-shoots
    # a node with several rows, which diverges on a mesh): 0.125 and 0.75, node 3 moves 0.0625 + 0.375 to 0.8125.
    np.testing.assert_array_equal(first.multiplier, [[0.125, 0.75]])
    assert first.position[0, 3, 2] == 0.8125
    data['iterations'] = 2
    second = _run(data)
    # Round 2 at ratio 0.40625: the first cell wants -0.625, halved to -0.3125, and releases (0.125 -> 0, move
    # -0.0625) yet still counts; the second wants 0.625, halved to 0.3125, and rises to 1.0625 (move 0.15625);
    # node 3 moves 0.09375 to 0.90625.
    np.testing.assert_array_equal(second.multiplier, [[0, 1.0625]])
    assert second.position[0, 3, 2] == 0.90625


def _det(vertices):
    return np.linalg.det(np.column_stack((np.ones(4), vertices)))


@pytest.mark.parametrize('sign', [1, -1])
@pytest.mark.parametrize('height', [1.25, 0, -0.75])
def test_directional_derivative(sign, height):
    vertices = np.array([[0.25, 0, 0], [1, -0.25, 0], [0.5, 2, 0], [0, 1, height]])
    rest = vertices.copy()
    rest[3, 2] = sign * 2
    determinant = _det(rest)
    ratio, gradient = _geometry(vertices[None, None], np.array([1 / determinant]))
    np.testing.assert_allclose(ratio, _det(vertices) / determinant, rtol=0, atol=1e-15)
    for direction in np.eye(12).reshape(12, 4, 3):
        offset = direction * 0.125
        derivative = (_det(vertices + offset) - _det(vertices - offset)) / (0.25 * determinant)
        np.testing.assert_allclose(np.sum(gradient * direction), derivative, atol=3e-15, rtol=0)


def _replay(data, env):
    start, speed, acceleration, mass = (data[key][env].astype(float) for key in
                                        ('position', 'velocity', 'acceleration', 'inv_mass'))
    step = float(data['timestep'])
    predicted = start + step * (speed + step * acceleration) * (mass > 0)[:, None]
    current = predicted.copy()
    cells = data['endpoints']
    rest = [_det(data['reference'][nodes]) for nodes in cells]
    multipliers = np.zeros(len(cells))
    ratios = np.zeros(len(cells))
    solve = np.zeros(len(cells), bool)
    for iteration in range(data['iterations'] + 1):
        total = np.zeros_like(current)
        counts = np.zeros(len(current))
        rows = []
        for cell, nodes in enumerate(cells):
            matrix = np.column_stack((np.ones(4), current[nodes]))
            ratios[cell] = np.linalg.det(matrix) / rest[cell]
            gradient = np.empty((4, 3))
            for row, axis in np.ndindex(4, 3):
                minor = np.delete(np.delete(matrix, row, axis=0), axis + 1, axis=1)
                gradient[row, axis] = (-1)**(row + axis + 1) * np.linalg.det(minor) / rest[cell]
            weighted = mass[nodes, None] * gradient
            response = (weighted * gradient).sum()
            solve[cell] = data['constraint_valid'][env, cell] and response > 0
            if not solve[cell] or iteration == data['iterations']:
                continue
            counts[nodes] += 1
            rows.append((cell, nodes, weighted, response))
        # A cell's change is scaled by the reciprocal of the largest solved-row count among its nodes (binding or
        # not) before the clamp, for the multiplier and the motion alike: the plain sum over-shoots a node with
        # several rows, which diverges on a mesh, and scaling only the motion would soften a compliant cell.
        for cell, nodes, weighted, response in rows:
            alpha = float(data['compliance'][env, cell]) / step**2
            gap = ratios[cell] - data['min_ratio'][env, cell]
            change = -(gap + alpha * multipliers[cell]) / (response + alpha) / counts[nodes].max()
            updated = max(0, multipliers[cell] + change)
            total[nodes] += weighted * (updated - multipliers[cell])
            multipliers[cell] = updated
        current += total
    return predicted, current, (current - start) / step, multipliers, ratios, solve


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('rounds', [0, 1, 4])
def test_shared_face(dtype, count, rounds):
    data = _reference_case(dtype, count, ((0, 1, 2, 3), (0, 1, 2, 4)))
    data['iterations'] = rounds
    data['position'][:, 3:] = [[0.25, 0.125, -0.5], [-0.125, 0.25, 0.125]]
    data['inv_mass'][:] = [0.5, 1, 0, 1.5, 0.75]
    data['inv_mass'][2::5, 2] = 0.25
    data['velocity'][:, 1] = [0.125, -0.25, 0.125]
    data['acceleration'][:, 3, 2] = np.linspace(-0.25, 0.5, count, dtype=dtype)
    data['min_ratio'][:, 1] = np.linspace(0.125, 0.375, count, dtype=dtype)
    data['compliance'][:] = [0.0625, 0.125]
    data['compliance'][1::3, 1] = 0
    data['constraint_valid'][3::4, 0] = False
    result = _run(data)
    expected = list(map(np.stack, zip(*(_replay(data, env) for env in range(count)), strict=True)))
    np.testing.assert_array_equal(result.solvable, expected[-1])
    for _name, actual, target in zip(result._fields[:-1], result[:-1], expected[:-1], strict=True):
        error = np.abs(actual - target) / (16 * np.finfo(dtype).eps * (np.abs(target) + 1))
        assert error.max() <= 1


def _kernel_case(case, count):
    reference = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 2], [0, -1, 0]], np.float32)
    cells = [[0, 1, 2, 3], [0, 1, 4, 3]]
    if case == 'empty':
        cells = []
    if case == 'singular':
        cells.append([0, 1, 2, 4])
    nodes = np.array(cells, np.int32).reshape(-1, 4)
    position = np.tile(reference, (count, 1, 1))
    velocity = np.zeros_like(position)
    acceleration = np.zeros_like(position)
    mass = np.zeros(position.shape[:2], np.float32)
    valid = np.ones_like(mass, bool)
    bound = np.full((count, len(nodes)), .25, np.float32)
    enabled = np.ones_like(bound, bool)
    compliance = np.zeros_like(bound)
    env = np.arange(count)
    mass[:, 3] = 1
    position[:, 3, 2] = .375
    if case in ('first', 'release'):
        bound[:, 1] = .5625
    elif case in ('flip', 'predict', 'empty'):
        position[:, 3, 2] = 1
        velocity[:, 3, 2] = env - 4
        acceleration[:, 3, 2] = -1
        velocity[:, :3] = 9
        position[:, 0, 0] = -0.
        enabled[:, 1:] = False
    elif case == 'collapsed':
        position[:] = 3
        mass[:] = 1
    elif case == 'fixed':
        mass[:] = 0
        velocity[:] = -7
    elif case == 'singular':
        bound[:, 2] = np.nan
        compliance[:, 2] = np.inf
        position[:, 4, 2] = .25
    elif case == 'masked':
        valid[::2, 2] = False
        position[::2, 2] = np.nan
        mass[::2, 2] = np.nan
        enabled[1::2, 1] = False
        bound[1::2, 1] = np.nan
        compliance[1::2, 1] = np.inf
    else:
        rng = np.random.default_rng(128)
        position += rng.uniform(-.15, .15, position.shape).astype(np.float32)
        position[:, 3, 2] = rng.uniform(-.75, 1.1, count)
        velocity[:] = rng.uniform(-.25, .25, position.shape)
        acceleration[:] = rng.uniform(-.5, .5, position.shape)
        mass[:] = rng.uniform(.2, 2, mass.shape)
        mass[env, env % 5] = 0
        compliance[:] = rng.uniform(.05, .3, bound.shape)
        bound[:] = rng.uniform(.1, .5, bound.shape)
        if case == 'mirror':
            reference[:, 0] *= -1
            position[:, :, 0] *= -1
    return SimpleNamespace(nenv=count, timestep=np.full((count, 3), .5, np.float32), original_position=position,
                           original_velocity=velocity, acceleration=acceleration, inv_mass=mass, valid=valid,
                           reference=np.broadcast_to(reference, position.shape), min_ratio=bound,
                           compliance=compliance, constraint_valid=enabled), nodes


def _launch(kernel, args, level, folder):
    if level == 'nki':
        return kernel.simulate_batch(*args)
    folder.mkdir()
    compile_trn2 = compiled.namespace()['compile_trn2']
    neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert (folder / 'sg00/instruction_stats.txt').stat().st_size > 0
    return outputs


def _check(actual, expected, data):
    stationary = ~data.valid | (data.inv_mass == 0)
    for index, (name, target, result) in enumerate(zip(expected._fields, expected, actual, strict=True)):
        if name == 'solvable':
            np.testing.assert_array_equal(result, target.astype(np.int32), strict=True)
            continue
        assert result.dtype == np.float32 and result.shape == target.shape
        assert np.isfinite(result).all() and np.isfinite(target).all()
        if index < 3:
            assert result[stationary].tobytes() == target[stationary].tobytes()
        if name == 'multiplier':
            assert (result >= 0).all()
            inactive = ~expected.solvable
            assert result[inactive].tobytes() == target[inactive].tobytes()
        error = np.abs(result.astype(np.float64) - target)
        fraction = error / ((1 + np.abs(target.astype(np.float64))) * 16 * np.finfo(np.float32).eps)
        worst = fraction.max(initial=0.)
        assert worst <= 1, name


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiler', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'count', 'rounds'), [
    ('first', 1, 1), ('release', 1, 2), ('flip', 7, 1), ('predict', 7, 0), ('fixed', 7, 2),
    ('collapsed', 7, 2), ('singular', 7, 2), ('masked', 7, 2), ('mirror', 7, 3), ('shared', 129, 3),
    ('empty', 7, 2),
])
def test_projection(level, case, count, rounds, tmp_path, monkeypatch):
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.pbd.shape.pbd_orientation_barrier.kernel import build

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    data, nodes = _kernel_case(case, count)
    expected = pbd_orientation_barrier(data.timestep[0, 0], data.original_position, data.original_velocity,
                                       data.acceleration, data.inv_mass, data.reference[0], nodes, data.min_ratio,
                                       data.compliance, data.valid, data.constraint_valid, rounds)
    kernel = build(nodes, data.valid.shape[1], rounds)
    assert kernel.writes == expected._fields and 0 < kernel.sbuf_peak <= CAPACITY
    batches = []
    for batch, args in enumerate(kernel.batches(data)):
        outputs = _launch(kernel, args, level, tmp_path / str(batch))
        assert len(outputs) == len(kernel.output_names)
        for index, tile in enumerate(outputs):
            assert tile.shape == (128, 1, *(data.original_position.shape[1:] if index < 3 else (len(nodes), 1)))
        if count == 129 and batch == 1:
            altered = tuple(arg.copy() for arg in args)
            altered[1][1:] = -17
            altered[4][1:] = 0
            repeated = _launch(kernel, altered, level, tmp_path / 'padding')
            for before, after in zip(outputs, repeated, strict=True):
                assert before[0].tobytes() == after[0].tobytes()
            assert not np.array_equal(outputs[0][1:], repeated[0][1:])
        batches.append(outputs)
    assert len(batches) == (count + 127) // 128
    actual = [np.concatenate(parts)[:count].reshape(count, *expected[index].shape[1:])
              for index, parts in enumerate(zip(*batches, strict=True))]
    if not len(nodes):
        actual.extend(np.empty((count, 0), dtype) for dtype in (np.float32, np.float32, np.int32))
    _check(actual, expected, data)
    predicted, position, velocity, multiplier, ratio, solvable = actual
    if case in ('first', 'release'):
        # Both cells' changes are halved, for the multipliers and node 3 alike (see test_release_at_shared_node):
        # the plain sum over-shoots a node with several rows, which diverges on a mesh.
        np.testing.assert_array_equal(expected.multiplier, [[.125, .75]] if rounds == 1 else [[0, 1.0625]])
        assert expected.position[0, 3, 2] == (.8125 if rounds == 1 else .90625)
        assert multiplier[0, 0] > 0 if rounds == 1 else multiplier[0, 0] == 0
    if case == 'flip':
        assert predicted[0, 3, 2] < 0 < position[0, 3, 2]
        assert multiplier[0, 0] > 0 and multiplier[-1, 0] == 0
        assert solvable[:, 0].all() and not solvable[:, 1].any()
    if case in ('collapsed', 'fixed'):
        assert not solvable.any() and not multiplier.any()
        assert position.tobytes() == predicted.tobytes() and not velocity.any()
    if case == 'singular':
        assert not ratio[:, 2].any() and not solvable[:, 2].any()
    if case in ('shared', 'mirror'):
        direction = expected.position - expected.predicted_position
        moving = np.linalg.norm(direction, axis=-1) > 0
        assert moving.any() and np.all(np.sum((position - predicted) * direction, axis=-1)[moving] > 0)
