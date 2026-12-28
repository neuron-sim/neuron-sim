"""Analytic pair and independent scalar network checks for strain limits.

Compare physical NKI and compiled tiles with float32 PBD steps and round traces.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_distance.reference import pbd_distance
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_gather_corrections, pbd_row_scale
from neuron_sim.pbd.core.pbd_strain_limit.reference import pbd_strain_limit
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, nenv=1, edges=((0, 1),)):
    nodes = (nenv, 4)
    slots = (nenv, len(edges))
    return dict(timestep=dtype(0.5), position=np.zeros((*nodes, 3), dtype), velocity=np.zeros((*nodes, 3), dtype),
                acceleration=np.zeros((*nodes, 3), dtype), inv_mass=np.ones(nodes, dtype), valid=np.ones(nodes, bool),
                endpoints=np.array(edges, np.int32).reshape(-1, 2), constraint_valid=np.ones(slots, bool),
                rest_length=np.full(slots, 2, dtype), compression=np.full(slots, 0.25, dtype),
                stretch=np.full(slots, 0.125, dtype), iterations=1)


def _run(inputs):
    before = {key: value.copy() for key, value in inputs.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = pbd_strain_limit(**inputs)
    for key, original in before.items():
        np.testing.assert_array_equal(inputs[key], original, strict=True)
    for field in result:
        assert field.dtype == inputs['position'].dtype and field.shape == inputs['position'].shape
        assert np.isfinite(field).all()
    stationary = ~inputs['valid'] | (inputs['inv_mass'] == 0)
    start = np.where(inputs['valid'][..., None], inputs['position'], 0)
    for field in (result.predicted_position, result.position):
        assert field[stationary].tobytes() == start[stationary].tobytes()
    assert result.velocity[stationary].tobytes() == np.zeros_like(start[stationary]).tobytes()
    return result


@pytest.mark.parametrize('distance,target', [(0, 0), (1, 1.5), (1.5, 1.5), (1.75, 1.75), (2.25, 2.25), (3, 2.25)])
@pytest.mark.parametrize('weights', [(1, 3), (0, 1), (2, 0), (0, 0)])
def test_reference_pair(dtype, distance, target, weights):
    inputs = _case(dtype)
    inputs['inv_mass'][0, :2] = weights
    inputs['position'][0, 1, 1] = distance
    result = _run(inputs)
    expected = inputs['position'].copy()
    if sum(weights):
        shift = (distance - target) / sum(weights)
        expected[0, 0, 1] += weights[0] * shift
        expected[0, 1, 1] -= weights[1] * shift
    assert result.predicted_position.tobytes() == inputs['position'].tobytes()
    assert result.position.tobytes() == expected.tobytes()
    assert result.velocity.tobytes() == ((expected - inputs['position']) * 2).tobytes()


def _reference(timestep, position, velocity, acceleration, inv_mass, rest_length, compression,
               stretch, endpoints, valid, constraint_valid, iterations):
    step = float(timestep)
    forecast = np.zeros_like(position, dtype=np.float64)
    final = np.zeros_like(forecast)
    speed = np.zeros_like(forecast)
    for env in range(len(position)):
        weights = inv_mass[env].tolist()
        for node, weight in enumerate(weights):
            if not valid[env, node]:
                continue
            for axis in range(3):
                index = env, node, axis
                forecast[index] = position[index]
                if weight:
                    forecast[index] += step * (float(velocity[index]) + step * float(acceleration[index]))
        points = forecast[env].tolist()
        for _ in range(iterations):
            # Each edge's correction is scaled by the reciprocal of the largest count of enabled edges with a
            # response, binding or not, at either end: the plain sum over-shoots a node with several edges, which
            # diverges on a mesh.
            moves = [[0., 0., 0.] for _ in points]
            counts = [0] * len(points)
            rows = []
            for edge, (left, right) in enumerate(endpoints):
                slot = env, edge
                if not (constraint_valid[slot] and valid[env, left] and valid[env, right]):
                    continue
                length = math.dist(points[left], points[right])
                total = weights[left] + weights[right]
                if not length or not total:
                    continue
                for node in (left, right):
                    counts[node] += 1
                rows.append((slot, left, right, length, total))
            for slot, left, right, length, total in rows:
                rest = float(rest_length[slot])
                bound = min(max(length, rest - rest * float(compression[slot])), rest + rest * float(stretch[slot]))
                scale = (1 - bound / length) / total / max(counts[left], counts[right])
                for axis in range(3):
                    change = (points[right][axis] - points[left][axis]) * scale
                    moves[left][axis] += weights[left] * change
                    moves[right][axis] -= weights[right] * change
            points = [[value + move for value, move in zip(point, shift, strict=True)]
                      for point, shift in zip(points, moves, strict=True)]
        final[env] = points
        for node, weight in enumerate(weights):
            if valid[env, node] and weight:
                speed[env, node] = (final[env, node] - position[env, node]) / step
    return forecast, final, speed


def _reference_compare(result, reference):
    for field, expected in zip(result, reference, strict=True):
        limit = 16 * np.finfo(field.dtype).eps * (1 + np.abs(expected))
        ratio = np.max(np.abs(field - expected) / limit)
        assert ratio <= 1


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 4])
def test_reference_network(dtype, nenv, iterations):
    inputs = _case(dtype, nenv, ((0, 1), (1, 2), (3, 1), (2, 3)))
    inputs['iterations'] = iterations
    inputs['position'][:] = [[0, 0, 0], [1.5, 0.25, 0], [1.75, 0.5, 0.125], [0.5, 1, -0.25]]
    rng = np.random.default_rng(1504)
    for name in ('velocity', 'acceleration'):
        inputs[name][:] = rng.uniform(-0.125, 0.125, inputs[name].shape)
    inputs['inv_mass'][:] = [0, 0.5, 1, 1.5]
    inputs['valid'][2::5, 3] = False
    inputs['constraint_valid'][1::3, 1] = False
    inputs['rest_length'][:] = [1, 0.875, 1.25, 0.75]
    inputs['compression'][:] = [0, 0.125, 0.25, 1]
    inputs['stretch'][:, 0] = np.linspace(0.0625, 0.75, nenv)
    inputs['stretch'][1::3, 1] = np.nan
    result = _run(inputs)
    _reference_compare(result, _reference(**inputs))
    if not iterations:
        assert result.position.tobytes() == result.predicted_position.tobytes()


def test_switch_limits_between_steps(dtype):
    inputs = _case(dtype, 7, ((0, 1), (1, 2)))
    inputs['iterations'] = 3
    inputs['position'][:, :3, 0] = [0, 2.75, 3.25]
    inputs['inv_mass'][:, :3] = [0, 1, 3]
    inputs['velocity'][:, 2, 0] = np.arange(7) / 16
    inputs['acceleration'][:, 1, 0] = -0.25
    reference = inputs.copy()
    for enabled, compression, stretch in [(True, 0.25, 0.125), (False, 0, 0), (True, 0.5, 0.5), (True, 0, 0)]:
        inputs['constraint_valid'][:, 0] = enabled
        inputs['compression'][:] = compression
        inputs['stretch'][:] = stretch
        expected = _reference(**reference)
        result = _run(inputs)
        _reference_compare(result, expected)
        reference.update(position=expected[1], velocity=expected[2])
        inputs.update(position=result.position, velocity=result.velocity)


@pytest.mark.parametrize('mode', ['disabled', 'invalid', 'empty', 'zero_rest', 'full_compression'])
def test_special_edges(dtype, mode):
    inputs = _case(dtype, edges=() if mode == 'empty' else ((0, 1),))
    inputs['position'][0, 1, 2] = 0.5
    inputs['velocity'][0, 0, 2] = 0.125
    if mode == 'disabled':
        inputs['constraint_valid'][:] = False
    elif mode == 'invalid':
        inputs['valid'][0, 1] = False
    elif mode == 'zero_rest':
        inputs['rest_length'][:] = 0
    elif mode == 'full_compression':
        inputs['compression'][:] = 1
    result = _run(inputs)
    for field, expected in zip(result, _reference(**inputs), strict=True):
        assert field.tobytes() == expected.astype(dtype).tobytes()


@pytest.mark.parametrize('name,value', [('compression', 1.25), ('stretch', -0.5), ('rest_length', np.nan),
                                        ('iterations', -1), ('iterations', True), ('timestep', 0)])
def test_invalid_parameters(dtype, name, value):
    inputs = _case(dtype)
    if name in ('iterations', 'timestep'):
        inputs[name] = value
    else:
        inputs[name][:] = value
    with pytest.raises(ValueError):
        pbd_strain_limit(**inputs)


LIMIT = 16 * np.finfo(np.float32).eps
PAIR = np.array([[0, 1]])


@pytest.fixture(params=['nki', 'trn2'])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.runtime.conv import CAPACITY
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        helper = compiled.namespace()

    def launch(kernel, data):
        assert 0 < kernel.sbuf_peak <= CAPACITY
        batches = []
        for args in kernel.batches(data):
            if request.param == 'nki':
                result = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / str(len(list(tmp_path.iterdir())))
                folder.mkdir()
                neff, result = helper['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
                assert neff and Path(neff).stat().st_size > 0
                helper['instruction_counts'](folder)
            assert len(result) == len(kernel.writes)
            for name, tile in zip(kernel.writes, result, strict=True):
                assert tile.shape[:2] == (128, kernel.G)
                assert tile.dtype == (np.int32 if name == 'active' else np.float32)
            batches.append(result)
        assert len(batches) == (data.nenv + 127) // 128
        return [np.concatenate(parts)[:data.nenv, 0] for parts in zip(*batches, strict=True)]

    return launch


def _frame(nenv, points, weights, edges=1):
    position = np.broadcast_to(np.float32(points), (nenv, len(points), 3)).copy()
    shape = (nenv, edges)
    return SimpleNamespace(nenv=nenv, timestep=np.full((nenv, 3), .5, np.float32), position=position,
                           velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                           inv_mass=np.tile(np.float32(weights), (nenv, 1)), valid=np.ones(position.shape[:2], bool),
                           rest_length=np.full(shape, 2, np.float32), compression=np.full(shape, .25, np.float32),
                           stretch=np.full(shape, .5, np.float32), constraint_valid=np.ones(shape, bool))


def _kernel_compare(actual, reference, scale=None, rounds=1):
    assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
    target = reference.astype(np.float64)
    if scale is None:
        scale = np.abs(target)
    ratio = np.abs(actual - target) / (LIMIT * rounds * (scale + 1))
    assert ratio.max() <= 1


def _check(run, kernel, data, pairs, rounds):
    result = run(kernel, data)
    reference = pbd_strain_limit(data.timestep[0, 0], data.position, data.velocity, data.acceleration,
                                 data.inv_mass, data.rest_length, data.compression, data.stretch, pairs,
                                 data.valid, data.constraint_valid, rounds)
    stationary = ~data.valid | (data.inv_mass == 0)
    for index, (actual, expected) in enumerate(zip(result[:3], reference, strict=True)):
        if index == 2:
            original = np.where(stationary[..., None], 0, data.position).astype(np.float64)
            scale = (abs(reference.position.astype(np.float64)) + abs(original)) / data.timestep[0, 0]
            _kernel_compare(actual, expected, scale, max(1, rounds))
        else:
            _kernel_compare(actual, expected)
        np.testing.assert_array_equal(actual[stationary].view('u4'), expected[stationary].view('u4'))
    recovered = pbd_velocity_recovery(data.timestep[0, 0], data.position, result[1], data.inv_mass, data.valid)
    _kernel_compare(result[2], recovered)
    if not rounds or not len(pairs):
        assert len(result) == 3
        np.testing.assert_array_equal(result[1], result[0])
        return result

    current = reference.predicted_position.copy()
    enabled = data.constraint_valid & data.valid[:, pairs].all(axis=2)
    weights = np.where(data.valid, data.inv_mass, 0)
    lower = data.rest_length * (1 - data.compression)
    upper = data.rest_length * (1 + data.stretch)
    near = 0
    for step in range(rounds):
        first, second = pairs.T
        length = np.hypot.reduce(current[:, second] - current[:, first], axis=2)
        low, high = length < lower, length > upper
        near += np.count_nonzero(enabled & ((abs(length - lower) < LIMIT * (lower + 1)) |
                                            (abs(length - upper) < LIMIT * (upper + 1))))
        moves = pbd_distance(pairs, current, weights, np.where(low, lower, upper), enabled & (low | high))
        # Each edge's correction is scaled by the reciprocal of the largest count of enabled edges with a response,
        # binding or not, at either particle: the plain sum over-shoots a particle with several edges, which
        # diverges on a mesh.
        live = enabled & (length > 0) & (weights[:, pairs].sum(axis=2) > 0)
        count = np.zeros(weights.shape, np.float32)
        np.add.at(count, (slice(None), pairs), np.broadcast_to(live[..., None], live.shape + (2,)))
        share = pbd_row_scale(count[:, pairs], np.float32)[..., None]
        moves = moves[0] * share, moves[1] * share, moves[2]
        total, _ = pbd_gather_corrections(pairs, weights, *moves)
        bits = result[3][:, step * len(pairs):(step + 1) * len(pairs)]
        np.testing.assert_array_equal(bits, np.stack((low, high), axis=2) & moves[2][..., None])
        delta = result[4][:, step * current.shape[1]:(step + 1) * current.shape[1]]
        scale = np.zeros_like(current, dtype=np.float64)
        for edge, pair in enumerate(pairs):
            for particle, move in zip(pair, moves[:2], strict=True):
                scale[:, particle] += abs(move[:, edge])
        _kernel_compare(delta, total, scale, step + 1)
        np.testing.assert_array_equal(delta[count == 0].view('u4'), total[count == 0].view('u4'))
        np.add(current, total, out=current, where=total != 0)
    assert near <= .01 * enabled.size * rounds
    np.testing.assert_array_equal(current, reference.position)
    return result


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize(('offset', 'weights', 'mode'), [
    ((1, 0, 0), (1, 3), 'lower'), ((0, -3, 4), (2, 1), 'upper'),
    ((0, 2, 0), (1, 2), 'inside'), ((0, 0, 4), (0, 1), 'fixed_first'),
    ((0, 0, 1), (1, 0), 'fixed_second'), ((4, 0, 0), (0, 0), 'fixed_both'),
    ((0, 0, 0), (1, 1), 'coincident'), ((4, 0, 0), (1, 1), 'disabled'),
    ((4, 0, 0), (1, 1), 'invalid'), ((1, 2, 3), (1, 1), 'zero_rest'),
    ((4, 0, 0), (1, 1), 'zero_rounds'), ((4, 0, 0), (1, 1), 'empty'),
])
def test_kernel_pair(run, offset, weights, mode):
    from neuron_sim.pbd.core.pbd_strain_limit.kernel import build
    pairs = PAIR[:0] if mode == 'empty' else PAIR
    rounds = 0 if mode == 'zero_rounds' else 1
    data = _frame(1, [(0, 0, 0), offset], weights, len(pairs))
    if mode == 'disabled':
        data.constraint_valid[:] = False
        data.compression[:] = np.nan
    if mode == 'invalid':
        data.valid[:, 0] = False
        data.position[:, 0] = np.nan
        data.inv_mass[:, 0] = np.nan
    if mode == 'zero_rest':
        data.rest_length[:] = 0
    if not rounds or not len(pairs):
        data.timestep[:] = .3
        data.velocity[:, 1] = (1, 2, 3)
        data.acceleration[:, 0] = (2, 0, -1)
    kernel = build((2, pairs, rounds))
    result = _check(run, kernel, data, pairs, rounds)
    if mode in ('inside', 'fixed_both', 'coincident', 'disabled', 'invalid'):
        np.testing.assert_array_equal(result[1].view('u4'), result[0].view('u4'))
        assert not result[3].any()


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('boundary', [1.5, 3.])
def test_boundary_tail(run, boundary):
    from neuron_sim.pbd.core.pbd_strain_limit.kernel import build
    data = _frame(129, [(0, 0, 0), (0, 0, 0)], [1, 2])
    data.position[:, 1, 0] = np.linspace(.11, 4.91, data.nenv)
    data.position[-1, 1, 0] = boundary
    result = _check(run, build((2, PAIR, 1)), data, PAIR, 1)
    assert not result[3][-1].any()
    np.testing.assert_array_equal(result[1][-1], data.position[-1])


@pytest.mark.simulator
@pytest.mark.compiled
def test_mixed_limits(run):
    from neuron_sim.pbd.core.pbd_strain_limit.kernel import build
    data = _frame(7, [(-0., 0, 0), (2, 0, 0)], [0, 1])
    data.rest_length[:, 0] = [4, 4, 1, 1, 4, 1, 4]
    data.compression[1, 0] = .75
    data.stretch[3, 0] = 1.5
    data.constraint_valid[4, 0] = False
    data.valid[5, 0] = False
    data.inv_mass[6, 1] = 0
    predicted, position, velocity, active, correction = _check(run, build((2, PAIR, 1)), data, PAIR, 1)
    expected = np.zeros_like(active)
    expected[0, 0, 0] = expected[2, 0, 1] = 1
    np.testing.assert_array_equal(active, expected)
    displacement = np.zeros_like(correction)
    displacement[0, 1, 0] = 1
    displacement[2, 1, 0] = -.5
    _kernel_compare(correction, displacement)
    _kernel_compare(velocity, 2 * displacement)
    unchanged = displacement == 0
    np.testing.assert_array_equal(position[unchanged].view('u4'), predicted[unchanged].view('u4'))


@pytest.mark.simulator
@pytest.mark.compiled
def test_switch(run):
    from neuron_sim.pbd.core.pbd_strain_limit.kernel import build
    kernel = build((2, PAIR, 1))
    data = _frame(7, [(0, 0, 0), (4, 0, 0)], [0, 2])
    for compression, stretch, expected in ((.25, .25, [0, 1]), (.1, 1., [1, 0]), (.8, .75, [0, 0])):
        data.compression[:] = compression
        data.stretch[:] = stretch
        result = _check(run, kernel, data, PAIR, 1)
        np.testing.assert_array_equal(result[3][:, 0], np.tile(expected, (7, 1)))
        data.position, data.velocity = result[1:3]


@pytest.mark.simulator
@pytest.mark.compiled
def test_kernel_network(run):
    from neuron_sim.pbd.core.pbd_strain_limit.kernel import build
    pairs = np.array([[0, 1], [1, 2], [3, 2]])
    data = _frame(129, [(0, 0, 0), (4, 1, 0), (7, 0, 1), (12, 0, 0)], [0, 1, 2, 0], 3)
    rng = np.random.default_rng(115)
    data.velocity[:] = rng.uniform(-.25, .25, data.position.shape)
    data.acceleration[:] = rng.uniform(-.5, .5, data.position.shape)
    data.stretch[:] = rng.uniform(.05, .25, data.stretch.shape)
    data.inv_mass[:, 1:3] = rng.uniform(.5, 2, (data.nenv, 2))
    result = _check(run, build((4, pairs, 4)), data, pairs, 4)
    assert result[3][:, -3:].any() and result[4][:, -4:].any()


@pytest.mark.simulator
@pytest.mark.compiled
def test_round_switch(run):
    from neuron_sim.pbd.core.pbd_strain_limit.kernel import build
    pairs = np.array([[0, 1], [1, 2], [3, 1]])
    data = _frame(1, [(0, 0, 0), (2, 0, 0), (10, 0, 0), (12, 0, 0)], [0, 1, 0, 0], 3)
    result = _check(run, build((4, pairs, 2)), data, pairs, 2)
    # Node 1 has three edges with a response, so it moves by a third of its summed corrections: (5 + 7) / 3 = 4 in
    # round 1, which leaves edge 0 stretched in round 2 (it switches on there): (-3 + 1 + 3) / 3.
    np.testing.assert_array_equal(result[3][0, :, 1], [0, 1, 1, 1, 1, 1])
    _kernel_compare(result[4][0, [1, 5], 0], np.array([4, 1 / 3], np.float32))
