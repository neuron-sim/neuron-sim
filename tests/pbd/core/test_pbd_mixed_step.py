"""Scalar replay of ordered mixed constraint sweeps, then identical physical batches of the kernel in NKI and
the trn2 compiler simulator.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_mixed_step import reference as mixed
from neuron_sim.pbd.core.pbd_mixed_step.reference import pbd_mixed_step as reference
from tests.support import fixtures as testing
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _inputs(dtype, nenv=1, iterations=2):
    def batch(values):
        return np.repeat(np.array(values, dtype)[None], nenv, axis=0)

    position = batch([[0, 0, 0], [1.2, 0, 0.1], [0, 1, 0], [0.2, 0.1, 1], [0, 0.3, -1.1], [1, 1, 0.4]])
    rng = np.random.default_rng(3010)
    position += rng.uniform(-0.04, 0.04, position.shape).astype(dtype)
    valid = np.ones(position.shape[:2], bool)
    valid[1::4, 2] = False
    weights = batch([0, 0.5, 1.5, 1, 2, 0.75])
    weights[~valid] = np.nan
    enabled = np.ones((nenv, 2), bool)
    distance_valid, volume_valid, angle_valid = (enabled.copy() for _ in range(3))
    distance_valid[2::5, 0] = False
    volume_valid[3::5, 1] = False
    angle_valid[4::5, 0] = False
    return dict(timestep=dtype(0.25), position=position,
                velocity=rng.uniform(-0.2, 0.2, position.shape).astype(dtype),
                acceleration=rng.uniform(-0.5, 0.5, position.shape).astype(dtype),
                inv_mass=weights, valid=valid, iterations=iterations,
                distance_endpoints=np.array([[0, 1], [1, 2]]), rest_length=batch([0.9, 1.3]),
                distance_valid=distance_valid, volume_endpoints=np.array([[0, 1, 2, 3], [0, 1, 2, 4]]),
                rest_volume=batch([0.21, -0.14]), strength=batch([0.65, 0.4]), volume_valid=volume_valid,
                angle_endpoints=np.array([[1, 2, 3], [4, 1, 5]]), rest_cosine=batch([0.15, -0.25]),
                angle_valid=angle_valid)


def _constraint(points):
    if len(points) == 2:
        edge = points[1] - points[0]
        length = np.linalg.norm(edge)
        if length == 0:
            return None
        return length, np.array([-edge, edge]) / length
    if len(points) == 4:
        matrix = np.column_stack((np.ones(4), points))
        gradients = np.empty_like(points)
        for corner, axis in np.ndindex(4, 3):
            minor = np.delete(np.delete(matrix, corner, axis=0), axis + 1, axis=1)
            gradients[corner, axis] = (-1)**(corner + axis + 1) * np.linalg.det(minor) / 6
        return np.linalg.det(matrix) / 6, gradients
    left, right = points[[0, 2]] - points[1]
    if not np.cross(left, right).any():
        return None
    product = np.linalg.norm(left) * np.linalg.norm(right)
    cosine = (left @ right) / product
    first = right / product - cosine * left / (left @ left)
    last = left / product - cosine * right / (right @ right)
    return cosine, np.array([first, -first - last, last])


def _reference(data):
    dt = float(data['timestep'])
    original = data['position'].astype(float)
    weights = data['inv_mass'].astype(float)
    valid = data['valid']
    predicted = np.zeros_like(original)
    velocity = np.zeros_like(original)
    for env, node in zip(*np.nonzero(valid), strict=True):
        predicted[env, node] = original[env, node]
        if weights[env, node] > 0:
            speed = data['velocity'][env, node].astype(float) + dt * data['acceleration'][env, node].astype(float)
            predicted[env, node] += dt * speed
    current = predicted.copy()
    families = [('distance', 'rest_length'), ('volume', 'rest_volume'), ('angle', 'rest_cosine')]
    for env in range(len(current)):
        for _ in range(data['iterations']):
            for family, target in families:
                before = current[env].copy()
                # Each row's step is scaled by the reciprocal of the largest solved-row count of the family among its
                # nodes (a distance pair counts at its movable ends only, as pbd_gather_corrections): the plain sum
                # over-shoots a node with several rows, which diverges on a mesh; one scale per row keeps its
                # correction momentum-balanced.
                moves = np.zeros_like(before)
                counts = np.zeros(len(before))
                rows = []
                for slot, nodes in enumerate(data[family + '_endpoints']):
                    if not data[family + '_valid'][env, slot] or not all(valid[env, nodes]):
                        continue
                    constraint = _constraint(before[nodes])
                    if constraint is None:
                        continue
                    value, gradients = constraint
                    norm = sum(weights[env, node] * (grad @ grad)
                               for node, grad in zip(nodes, gradients, strict=True))
                    if norm == 0:
                        continue
                    delta = float(data[target][env, slot]) - value
                    if family == 'volume':
                        delta *= float(data['strength'][env, slot])
                    counted = nodes[weights[env, nodes] > 0] if family == 'distance' else nodes
                    counts[counted] += 1
                    rows.append((nodes, gradients, delta / norm))
                for nodes, gradients, step in rows:
                    step /= counts[nodes].max()
                    for node, grad in zip(nodes, gradients, strict=True):
                        moves[node] += weights[env, node] * grad * step
                current[env] += moves
        for node in np.flatnonzero(valid[env] & (weights[env] > 0)):
            velocity[env, node] = (current[env, node] - original[env, node]) / dt
    return predicted, current, velocity


def _check(data):
    expected = _reference(data)
    snapshots = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = mixed.pbd_mixed_step(**data)
    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(data[key], snapshot, strict=True)
    dtype = data['position'].dtype
    for field, actual, ref in zip(('qpos', 'qpos', 'qvel'), result, expected, strict=True):
        assert actual.dtype == dtype
        testing.assert_fields({field: actual}, {field: ref}, 'integrate_euler', dtype=dtype)
    fixed = data['valid'] & (data['inv_mass'] == 0)
    for positions in (result.predicted_position, result.position):
        np.testing.assert_array_equal(positions[fixed], data['position'][fixed])
        np.testing.assert_array_equal(positions[~data['valid']], 0)
    np.testing.assert_array_equal(result.velocity[fixed | ~data['valid']], 0)
    assert not np.shares_memory(result.predicted_position, result.position)
    return result


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 4])
def test_reference_shared(dtype, nenv, iterations):
    _check(_inputs(dtype, nenv, iterations))


@pytest.mark.parametrize('empty', ['d', 'v', 'a', 'dv', 'da', 'va', 'dva'])
def test_empty_families(dtype, empty):
    data = _inputs(dtype, 7)
    for family, params in [('distance', ['rest_length']), ('volume', ['rest_volume', 'strength']),
                           ('angle', ['rest_cosine'])]:
        if family[0] in empty:
            endpoints = family + '_endpoints'
            data[endpoints] = data[endpoints][:0]
            for key in [family + '_valid', *params]:
                data[key] = data[key][:, :0]
    _check(data)


def test_reference_two_steps(dtype):
    data = _inputs(dtype, 7, 3)
    first = _check(data)
    data.update(position=first.position, velocity=first.velocity, iterations=2)
    data['distance_valid'][:, 1] = False
    data['volume_valid'][:, 0] = False
    data['rest_cosine'][:, 1] = 0.2
    _check(data)


def test_per_environment_targets(dtype):
    data = _inputs(dtype, 7)
    offset = np.linspace(-0.1, 0.1, 7, dtype=dtype)
    data['rest_length'][:, 1] += offset
    data['rest_volume'][:, 0] -= offset
    data['strength'][:, 1] += offset
    data['rest_cosine'][:, 0] -= offset
    data['inv_mass'][:, 1] += offset
    _check(data)


def test_degenerate_and_disabled(dtype):
    data = _inputs(dtype, 7)
    data['velocity'].fill(0)
    data['acceleration'].fill(0)
    data['position'][0] = 0
    data['inv_mass'][1] = 0
    data['valid'][2] = False
    data['strength'][3] = 0
    for family, target in [('distance', 'rest_length'), ('volume', 'rest_volume'), ('angle', 'rest_cosine')]:
        data[family + '_valid'][4] = False
        data[target][4] = np.nan
    result = _check(data)
    np.testing.assert_array_equal(result.velocity[[0, 1, 2, 4]], 0)


def _nan_next_to_fixed(dtype):
    """Three rows with nodes 0 and 1 fixed; row 0 has a NaN node 3 in tetrahedron 0 and triple (1, 2, 3)."""
    clean = _inputs(dtype, 3)
    clean['inv_mass'][:, 1] = 0
    data = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in clean.items()}
    data['position'][0, 3] = np.nan
    return clean, data


def test_nan_node_keeps_fixed_neighbours(dtype):
    """0 * NaN from a fixed or unsolved corner must not reach a fixed node: the commit would refuse every row."""
    clean, data = _nan_next_to_fixed(dtype)
    expected = mixed.pbd_mixed_step(**clean)
    with np.errstate(invalid='ignore'):
        result = mixed.pbd_mixed_step(**data)
    for positions in (result.predicted_position, result.position):
        np.testing.assert_array_equal(positions[0, :2], data['position'][0, :2], strict=True)
    np.testing.assert_array_equal(result.velocity[0, :2], 0)
    assert np.isnan(result.position[0, 3]).all()
    for actual, target in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual[1:], target[1:], strict=True)


@pytest.mark.parametrize('iterations', [0, 3])
def test_single_prediction_and_recovery(dtype, iterations, monkeypatch):
    calls = []

    def trace(function):
        def wrapped(*args, **kwargs):
            calls.append(function.__name__)
            return function(*args, **kwargs)
        return wrapped

    for name in ('pbd_predict', 'pbd_distance', 'pbd_volume', '_angle_gradients', 'pbd_velocity_recovery'):
        monkeypatch.setattr(mixed, name, trace(getattr(mixed, name)))
    _check(_inputs(dtype, iterations=iterations))
    sweep = ['pbd_distance', 'pbd_volume', '_angle_gradients']
    assert calls == ['pbd_predict', *sweep * iterations, 'pbd_velocity_recovery']


@pytest.fixture(params=[pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    if request.param == 'level1':
        return lambda kernel, args: kernel.simulate_batch(*args)
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled as compiled_support

    compile_trn2 = compiled_support.namespace()['compile_trn2']

    def compiled(kernel, args):
        folder = tmp_path_factory.mktemp('mixed')
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        return outputs

    return compiled


def _compare(name, actual, expected, exact):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    np.testing.assert_array_equal(actual[~finite], expected[~finite], strict=True)
    np.testing.assert_array_equal(~np.isfinite(actual).all(axis=(1, 2)), ~finite.all(axis=(1, 2)))
    np.testing.assert_array_equal(actual[exact], expected[exact], strict=True)
    ratio = np.zeros(expected.shape, np.float64)
    target = expected[finite].astype(np.float64)
    ratio[finite] = np.abs(actual[finite] - target) / (1 + np.abs(target))
    env, node, axis = np.unravel_index(ratio.argmax(), ratio.shape)
    summary = f'{name} ratio={ratio.max():.12g} env={env} node={node} axis={axis}'
    assert ratio.max() <= 16 * np.finfo(np.float32).eps, summary


def _run(launch, inputs, group=1):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.pbd.core.pbd_mixed_step import kernel as pbd_mixed_step

    nenv, particles = inputs['valid'].shape
    topology = tuple(inputs[name + '_endpoints'] for name in ('distance', 'volume', 'angle'))
    kernel = pbd_mixed_step.build((particles, *topology, inputs['iterations']), G=group)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    data = SimpleNamespace(nenv=nenv, **inputs)
    data.timestep = np.full((nenv, 3), inputs['timestep'], np.float32)
    batches = []
    for args in kernel.batches(data):
        start = len(batches) * 128 * group
        for name, arg in zip(kernel.input_names, args, strict=True):
            if name.endswith('valid'):
                mask = inputs[name][start:start + 128 * group]
                packed = arg.reshape(-1, mask.shape[1])[:len(mask)]
                np.testing.assert_array_equal(packed, mask.astype(np.int32), strict=True)
        outputs = launch(kernel, args)
        assert len(outputs) == 3
        for output in outputs:
            assert output.shape == (128, group, particles, 3) and output.dtype == np.float32
        batches.append(outputs)
    assert len(batches) == (nenv + 128 * group - 1) // (128 * group)
    actual = tuple(np.concatenate(parts).reshape(-1, particles, 3)[:nenv] for parts in zip(*batches, strict=True))
    with np.errstate(invalid='ignore'):
        expected = reference(**inputs)
        exact = (~inputs['valid'] | (inputs['inv_mass'] == 0)
                 | (expected.position == expected.predicted_position).all(axis=-1))
        for name, result, target in zip(expected._fields, actual, expected, strict=True):
            _compare(name, result, target, exact)
    return actual


@pytest.mark.parametrize('families', range(8))
def test_subsets(launch, families):
    inputs = _inputs(np.float32, 7)
    for bit, family, params in ((1, 'distance', ('rest_length',)), (2, 'volume', ('rest_volume', 'strength')),
                                (4, 'angle', ('rest_cosine',))):
        if not families & bit:
            inputs[family + '_endpoints'] = inputs[family + '_endpoints'][:0]
            for name in (*params, family + '_valid'):
                inputs[name] = inputs[name][:, :0]
    _run(launch, inputs)


@pytest.mark.parametrize('nenv,rounds,group', [(1, 0, 1), (7, 0, 1), (1, 1, 1), (7, 3, 1), (129, 2, 1), (257, 1, 2)])
def test_kernel_shared(launch, nenv, rounds, group):
    inputs = _inputs(np.float32, nenv, rounds)
    inputs['strength'][:, 1] = np.linspace(0, 0.8, nenv)
    inputs['rest_volume'][:, 0] = np.linspace(0.1, 0.25, nenv)
    inputs['rest_cosine'][:, 1] = np.linspace(-0.35, 0.15, nenv)
    inputs['rest_length'][:, 0] = np.linspace(0.8, 1.2, nenv)
    _run(launch, inputs, group)


@pytest.mark.parametrize('mode', ['fixed', 'disabled', 'padding', 'coincident'])
def test_no_response(launch, mode):
    inputs = _inputs(np.float32, 7)
    if mode == 'fixed':
        inputs['inv_mass'].fill(0)
    elif mode == 'disabled':
        for family in ('distance', 'volume', 'angle'):
            inputs[family + '_valid'].fill(False)
        for name in ('rest_length', 'strength', 'rest_volume', 'rest_cosine'):
            inputs[name].fill(np.nan)
    elif mode == 'padding':
        inputs['valid'][:, 1] = False
        inputs['position'][:, 1] = np.nan
    else:
        for name in ('position', 'velocity', 'acceleration'):
            inputs[name].fill(0)
    predicted, position, _ = _run(launch, inputs)
    np.testing.assert_array_equal(position, predicted, strict=True)


@pytest.mark.parametrize('rounds', [1, 2])
def test_kernel_two_steps(launch, rounds):
    inputs = _inputs(np.float32, 7, rounds)
    _, inputs['position'], inputs['velocity'] = _run(launch, inputs)
    inputs['angle_valid'][::2] = False
    inputs['strength'][1::2] *= 0.5
    _run(launch, inputs)


def test_shared_mean(launch):
    """Node 1 between two fixed nodes takes the mean of its two full distance corrections, (-1, 0, 0) and
    (0, 1, 0): (1.5, 0.5, 0) after one round, velocity (-0.5, 0.5, 0) / 0.25 (the plain sum moved it to (1, 1, 0),
    which over-shoots a node with several rows and diverges on a mesh). The zero-strength tetrahedron is solved
    with a zero correction in its own family; the angle rows are disabled.
    """
    inputs = _inputs(np.float32, 1, 1)
    inputs['position'][0, :3] = [[0, 0, 0], [2, 0, 0], [2, 2, 0]]
    inputs['inv_mass'][0, :3] = [0, 1, 0]
    inputs['velocity'].fill(0)
    inputs['acceleration'].fill(0)
    inputs['rest_length'].fill(1)
    inputs['volume_endpoints'] = inputs['volume_endpoints'][:1]
    for name in ('volume_valid', 'rest_volume', 'strength'):
        inputs[name] = inputs[name][:, :1]
    inputs['strength'].fill(0)
    inputs['angle_valid'].fill(False)
    _, position, velocity = _run(launch, inputs)
    for name, result, target in (('position', position, [1.5, 0.5, 0]), ('velocity', velocity, [-2, 2, 0])):
        _compare(name, result[:, 1:2], np.array([[target]], np.float32), np.zeros((1, 1), bool))


def test_nonfinite(launch):
    inputs = _inputs(np.float32, 7)
    inputs['position'][0, 5, 0] = np.nan
    inputs['velocity'][2, 5, 1] = np.inf
    inputs['angle_valid'][2, 1] = False
    inputs['acceleration'][4, 5, 2] = -np.inf
    inputs['angle_valid'][4, 1] = False
    inputs['acceleration'][5, 0] = np.nan
    _run(launch, inputs)


def test_nan_node_keeps_fixed_neighbours_on_device(launch):
    clean, inputs = _nan_next_to_fixed(np.float32)
    expected = _run(launch, clean)
    predicted, position, velocity = _run(launch, inputs)
    for positions in (predicted, position):
        np.testing.assert_array_equal(positions[0, :2], inputs['position'][0, :2], strict=True)
    np.testing.assert_array_equal(velocity[0, :2], 0)
    for actual, target in zip((predicted, position, velocity), expected, strict=True):
        np.testing.assert_array_equal(actual[1:], target[1:], strict=True)
