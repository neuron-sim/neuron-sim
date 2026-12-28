"""Independent finite differences and particle-by-particle Jacobi replay of the reference, then physical batch
checks of the kernel shared by NKI and trn2 instruction simulation, without hardware.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_angle_step.reference import _angle_gradients, pbd_angle_step
from tests.support import compiled
from tests.support import fixtures as testing


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_inputs(dtype, nenv=1, rounds=1):
    points = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype)
    position = np.tile(points, (nenv, 1, 1))
    return dict(timestep=0.25, position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones(position.shape[:2], dtype),
                rest_cosine=np.full((nenv, 3), 0.5, dtype), endpoints=np.array([[0, 1, 2], [2, 1, 3], [1, 2, 4]]),
                valid=np.ones(position.shape[:2], bool), constraint_valid=np.ones((nenv, 3), bool), iterations=rounds)


def _cosine(points):
    left = points[..., 0, :] - points[..., 1, :]
    right = points[..., 2, :] - points[..., 1, :]
    return (left * right).sum(axis=-1) / (np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1))


def _finite_difference(points):
    step = np.finfo(np.float64).eps ** 0.2
    offsets = step * np.eye(9).reshape(9, 3, 3)
    inner = _cosine(points + offsets) - _cosine(points - offsets)
    outer = _cosine(points + 2 * offsets) - _cosine(points - 2 * offsets)
    return ((8 * inner - outer) / (12 * step)).reshape(3, 3)


def _reference(timestep, position, velocity, acceleration, inv_mass, rest_cosine,
               endpoints, valid, constraint_valid, iterations):
    predicted = np.zeros(position.shape, np.float64)
    moving = valid & (inv_mass > 0)
    predicted[valid] = position[valid]
    predicted[moving] += timestep * velocity[moving].astype(float) + timestep**2 * acceleration[moving].astype(float)
    current = predicted.copy()
    for env in range(len(position)):
        for _ in range(iterations):
            previous = current[env].copy()
            # Each row's step is scaled by the reciprocal of the largest solved-row count among its nodes: the plain
            # sum over-shoots a node with several rows, which diverges on a mesh; one scale per row keeps its
            # correction momentum-balanced.
            moves = np.zeros_like(previous)
            counts = np.zeros(len(previous))
            rows = []
            for slot, triple in enumerate(endpoints):
                if not constraint_valid[env, slot] or not all(valid[env, triple]):
                    continue
                triangle = previous[triple]
                edges = triangle[[0, 2]] - triangle[1]
                if not np.cross(*edges).any():
                    continue
                derivative = _finite_difference(triangle)
                norm = sum(inv_mass[env, node] * (grad @ grad) for node, grad in zip(triple, derivative, strict=True))
                if norm == 0:
                    continue
                counts[triple] += 1
                rows.append((slot, triple, triangle, derivative, norm))
            for slot, triple, triangle, derivative, norm in rows:
                residual = (_cosine(triangle) - rest_cosine[env, slot]) / norm / counts[triple].max()
                for side, node in enumerate(triple):
                    moves[node] -= derivative[side] * inv_mass[env, node] * residual
            current[env] += moves
    recovered = np.zeros_like(current)
    recovered[moving] = (current[moving] - position[moving]) / timestep
    return predicted, current, recovered


def _check(inputs):
    expected = _reference(**inputs)
    snapshots = {key: value.copy() for key, value in inputs.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = pbd_angle_step(**inputs)
    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(inputs[key], snapshot, strict=True)
    dtype = inputs['position'].dtype
    for field, actual, reference in zip(('qpos', 'qpos', 'qvel'), result, expected, strict=True):
        assert actual.dtype == dtype
        testing.assert_fields({field: actual}, {field: reference}, 'integrate_euler', dtype=dtype)
    fixed = inputs['valid'] & (inputs['inv_mass'] == 0)
    for positions in (result.predicted_position, result.position):
        np.testing.assert_array_equal(positions[fixed], inputs['position'][fixed])
        np.testing.assert_array_equal(positions[~inputs['valid']], 0)
    np.testing.assert_array_equal(result.velocity[fixed | ~inputs['valid']], 0)
    assert not np.shares_memory(result.predicted_position, result.position)
    return result


@pytest.mark.parametrize('last', [(0, 1, 0), (1, 2, -1), (-2, 1, 3)])
def test_gradients(dtype, last):
    points = np.array([[1, 0, 0], [0, 0, 0], last], dtype)
    gradients = _angle_gradients(points)[1]
    assert gradients.dtype == dtype
    testing.assert_fields({'qpos': gradients}, {'qpos': _finite_difference(points.astype(float))},
                          'integrate_euler', dtype=dtype)


@pytest.mark.parametrize('target', [-1, -0.5, 0, 0.25, 1])
def test_unequal_weights(dtype, target):
    inputs = _reference_inputs(dtype)
    inputs['constraint_valid'][:, 1:] = False
    inputs['inv_mass'][0, :3] = [1, 2, 3]
    inputs['rest_cosine'][0, 0] = target
    result = _check(inputs)
    delta = np.array([[0, 1, 0], [-2, -2, 0], [3, 0, 0]], dtype) * target / 8
    np.testing.assert_array_equal(result.position[0, :3], inputs['position'][0, :3] + delta)
    np.testing.assert_array_equal(result.velocity[0, :3], 4 * delta)


def test_shared_vertex_mean(dtype):
    inputs = _reference_inputs(dtype)
    inputs['constraint_valid'][0, 2] = False
    inputs['inv_mass'][0, [0, 2, 3]] = 0
    result = _check(inputs)
    # The two right angles at the vertex move it by (-1, -1, 0) / 4 and (0, -1, -1) / 4; both rows share nodes 1
    # and 2 (two solved rows each), so each row's step is halved (the plain sum over-shoots a node with several rows,
    # which diverges on a mesh) and the vertex moves by half their sum.
    np.testing.assert_array_equal(result.position[0, 1], [-0.125, -0.25, -0.125])
    np.testing.assert_array_equal(result.velocity[0, 1], [-0.5, -1, -0.5])


@pytest.mark.parametrize('nenv,rounds', [(1, 0), (7, 1), (7, 2), (129, 4)])
def test_rounds(dtype, nenv, rounds):
    inputs = _reference_inputs(dtype, nenv, rounds)
    rng = np.random.default_rng(8008)
    for key in ('position', 'velocity', 'acceleration'):
        inputs[key] += rng.uniform(-0.1, 0.1, inputs[key].shape).astype(dtype)
    inputs['inv_mass'][:] = [0, 0.5, 2, 1, 3]
    inputs['rest_cosine'][:] = rng.uniform(-0.3, 0.3, (nenv, 3))
    inputs['constraint_valid'][1::3, 1] = False
    inputs['valid'][2::4, 4] = False
    inputs['rest_cosine'][-1, 2] = -0.5
    _check(inputs)


def test_common_rotation(dtype):
    inputs = _reference_inputs(dtype, rounds=3)
    inputs['velocity'][0, 2] = [0.5, -1, 0.25]
    inputs['acceleration'][0, 1] = [2, 0, -1]
    original = _check(inputs)
    rotation = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype)
    for key in ('position', 'velocity', 'acceleration'):
        inputs[key] = inputs[key] @ rotation
    rotated = _check(inputs)
    for field, actual, before in zip(('qpos', 'qpos', 'qvel'), rotated, original, strict=True):
        testing.assert_fields({field: actual}, {field: before @ rotation}, 'integrate_euler', dtype=dtype)


def test_degenerate_batch(dtype):
    inputs = _reference_inputs(dtype, 8, 3)
    inputs['constraint_valid'][:, 1:] = False
    points = inputs['position']
    points[0, 0] = points[0, 1]
    points[1, 2] = points[1, 1]
    points[2:4, 0] = [1, 2, -3]
    points[2, 2] = -2 * points[2, 0]
    points[3, 2] = 3 * points[3, 0]
    inputs['inv_mass'][4] = 0
    inputs['constraint_valid'][5] = False
    inputs['valid'][6, 1] = False
    points[6, 1] = np.nan
    inputs['rest_cosine'][5:7] = np.nan
    result = _check(inputs)
    np.testing.assert_array_equal(result.position[:7], result.predicted_position[:7])
    np.testing.assert_array_equal(result.velocity[:7], 0)
    assert result.velocity[-1].any()


def test_no_constraints(dtype):
    inputs = _reference_inputs(dtype)
    inputs['endpoints'] = inputs['endpoints'][:0]
    for key in ('rest_cosine', 'constraint_valid'):
        inputs[key] = inputs[key][:, :0]
    inputs['velocity'].fill(2)
    result = _check(inputs)
    np.testing.assert_array_equal(result.velocity, 2)


def test_fixed_next_to_nan(dtype):
    """A fixed vertex of an active triple keeps its position when another node of the triple is NaN."""
    clean = _reference_inputs(dtype, 2, 2)
    clean['inv_mass'][:, 1] = 0
    inputs = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in clean.items()}
    inputs['position'][0, 0, 0] = np.nan
    expected = pbd_angle_step(**clean)
    with np.errstate(invalid='ignore'):
        result = pbd_angle_step(**inputs)
    np.testing.assert_array_equal(result.position[0, 1], inputs['position'][0, 1], strict=True)
    np.testing.assert_array_equal(result.velocity[0, 1], 0)
    for actual, target in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual[1], target[1], strict=True)


@pytest.mark.parametrize('key,value', [('iterations', -1), ('iterations', 1.5), ('timestep', 0),
                                       ('rest_cosine', 1.1), ('rest_cosine', np.nan), ('endpoints', -1)])
def test_invalid_input(key, value):
    inputs = _reference_inputs(np.float64)
    if isinstance(inputs[key], np.ndarray):
        inputs[key].flat[0] = value
    else:
        inputs[key] = value
    with pytest.raises(ValueError):
        pbd_angle_step(**inputs)


def _kernel_inputs(nenv=1, rounds=1):
    points = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 1, 1], [1, 1, 1]], np.float32)
    position = np.tile(points, (nenv, 1, 1))
    return dict(timestep=0.25, position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones((nenv, 5), np.float32),
                rest_cosine=np.full((nenv, 3), 0.5, np.float32), endpoints=np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]]),
                valid=np.ones((nenv, 5), bool), constraint_valid=np.ones((nenv, 3), bool), iterations=rounds)


def _compare(name, actual, reference, exact):
    assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
    np.testing.assert_array_equal(actual[exact], reference[exact], strict=True)
    finite = np.isfinite(reference)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    np.testing.assert_array_equal(actual[~finite], reference[~finite], strict=True)
    np.testing.assert_array_equal((~np.isfinite(actual)).reshape(len(actual), -1).any(axis=1),
                                  (~finite).reshape(len(actual), -1).any(axis=1))
    target = reference[finite].astype(np.float64)
    ratio = np.zeros(reference.shape, np.float64)
    ratio[finite] = np.abs(actual[finite] - target) / (1 + np.abs(target))
    index = np.unravel_index(ratio.argmax(), ratio.shape)
    summary = f'{name} ratio={ratio.max():.12g} env={index[0]} index={tuple(map(int, index[1:]))}'
    assert ratio.max() <= 16 * np.finfo(np.float32).eps, summary


def _residual(position, inputs):
    triples = inputs['endpoints']
    first, vertex, last = np.moveaxis(position[:, triples], 2, 0)
    left, right = first - vertex, last - vertex
    lengths = np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
    active = inputs['constraint_valid'] & inputs['valid'][:, triples].all(axis=-1) & (lengths > 0)
    residual = np.zeros_like(lengths)
    residual[active] = (left * right).sum(axis=-1)[active] / lengths[active] - inputs['rest_cosine'][active]
    return residual, active


def _kernel(inputs, group=1):
    from neuron_sim.pbd.core.pbd_angle_step.kernel import build

    return build(inputs['endpoints'], inputs['position'].shape[1], inputs['iterations'], G=group)


def _run(launch, inputs, kernel=None):
    from neuron_sim.runtime import conv

    kernel = kernel or _kernel(inputs)
    nenv, particles = inputs['valid'].shape
    data = SimpleNamespace(nenv=nenv, **inputs)
    data.timestep = np.full((nenv, 3), inputs['timestep'], np.float32)
    batches = []
    for args in kernel.batches(data):
        for name, arg in zip(kernel.reads, args, strict=True):
            if name in ('valid', 'constraint_valid'):
                start = len(batches) * 128 * kernel.G
                mask = inputs[name][start:start + 128 * kernel.G]
                packed = arg.reshape(-1, mask.shape[1])[:len(mask)]
                np.testing.assert_array_equal(packed, mask.astype(np.int32), strict=True)
        outputs = launch(kernel, args)
        assert len(outputs) == 3
        for output in outputs:
            assert output.shape == (128, kernel.G, particles, 3) and output.dtype == np.float32
        batches.append(outputs)
    assert len(batches) == (nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    assert 0 < kernel.sbuf_peak <= conv.CAPACITY
    actual = [np.concatenate(parts).reshape(-1, particles, 3)[:nenv] for parts in zip(*batches, strict=True)]
    with np.errstate(invalid='ignore'):
        expected = pbd_angle_step(**inputs)
        stationary = ~inputs['valid'] | (inputs['inv_mass'] == 0)
        unchanged = stationary | (expected.position == expected.predicted_position).all(axis=-1)
        for name, result, reference in zip(kernel.writes, actual, expected, strict=True):
            _compare(name, result, reference, unchanged)
        if len(inputs['endpoints']):
            residual, active = _residual(actual[1], inputs)
            target, enabled = _residual(expected.position, inputs)
            np.testing.assert_array_equal(active, enabled, strict=True)
            _compare('residual', residual, target, ~enabled | unchanged[:, inputs['endpoints']].all(axis=-1))
    return actual


class AngleCases:
    @pytest.mark.parametrize('target', [-1., -0.5, 0., 0.25, 1.])
    def test_three_gradients(self, launch, target):
        inputs = _kernel_inputs()
        inputs['inv_mass'][0, :3] = [1, 2, 3]
        inputs['constraint_valid'][:, 1:] = False
        inputs['rest_cosine'][0, 0] = target
        predicted, position, velocity = _run(launch, inputs)
        delta = np.array([[0, 1, 0], [-2, -2, 0], [3, 0, 0]], np.float32) * target / 8
        np.testing.assert_array_equal(position[0, :3], predicted[0, :3] + delta)
        np.testing.assert_array_equal(velocity[0, :3], delta * 4)

    def test_shared_vertex_mean(self, launch):
        inputs = _kernel_inputs()
        inputs['position'][0, 3] = [0, 0, 1]
        inputs['endpoints'][1] = [2, 1, 3]
        inputs['constraint_valid'][0, 2] = False
        inputs['inv_mass'][0, [0, 2, 3]] = 0
        _, position, velocity = _run(launch, inputs)
        # Both rows share nodes 1 and 2, so each row's step is halved; the plain sum (-1, -2, -1) / 4 over-shoots a
        # node with several rows, which diverges on a mesh.
        np.testing.assert_array_equal(position[0, 1], [-0.125, -0.25, -0.125])
        np.testing.assert_array_equal(velocity[0, 1], [-0.5, -1, -0.5])

    def test_pinned_chain(self, launch):
        inputs = _kernel_inputs(7, 3)
        inputs['timestep'] = 0.3
        inputs['inv_mass'][:] = [0, 2, 0.5, 1, 0]
        inputs['rest_cosine'][:] = [0.25, -0.125, 0.375]
        inputs['velocity'][:] = [0.25, -0.5, 0.125]
        inputs['acceleration'][:, 2, 1] = np.arange(7) / 8
        predicted, position, _ = _run(launch, inputs)
        before, _ = _residual(predicted, inputs)
        after, _ = _residual(position, inputs)
        assert (np.linalg.norm(after, axis=1) < np.linalg.norm(before, axis=1)).all()

    @pytest.mark.parametrize('nenv,rounds', [(1, 0), (7, 1), (7, 2), (129, 3), (1, 4)])
    def test_chain(self, launch, nenv, rounds):
        inputs = _kernel_inputs(nenv, rounds)
        rng = np.random.default_rng(108)
        for name in ('position', 'velocity', 'acceleration'):
            inputs[name] += rng.uniform(-0.1, 0.1, inputs[name].shape).astype(np.float32)
        inputs['inv_mass'][:] = [0, 0.5, 2, 1, 3]
        inputs['rest_cosine'][:] = rng.uniform(-0.3, 0.3, (nenv, 3))
        inputs['constraint_valid'][1::3, 1] = False
        inputs['valid'][2::4, 4] = False
        inputs['rest_cosine'][-1, 2] = -0.5
        _run(launch, inputs)

    @pytest.mark.parametrize('field', ['rest_cosine', 'inv_mass', 'constraint_valid'])
    def test_new_frame(self, launch, field):
        inputs = _kernel_inputs(7, 2)
        kernel = _kernel(inputs)
        before = _run(launch, inputs, kernel)
        inputs[field][1::2, 1] = {'rest_cosine': -0.25, 'inv_mass': 0., 'constraint_valid': False}[field]
        after = _run(launch, inputs, kernel)
        for old, new in zip(before[1:], after[1:], strict=True):
            np.testing.assert_array_equal(old[::2], new[::2])
            assert (old[1::2] != new[1::2]).any()

    def test_no_response(self, launch):
        inputs = _kernel_inputs(9, 3)
        inputs['constraint_valid'][:, 1:] = False
        points = inputs['position']
        points[0, 0] = points[0, 1]
        points[1, 2] = points[1, 1]
        points[2:4, 0] = [1, 2, -3]
        points[2, 2] = -2 * points[2, 0]
        points[3, 2] = 3 * points[3, 0]
        inputs['inv_mass'][4] = 0
        inputs['constraint_valid'][5] = False
        inputs['valid'][6, 1] = False
        points[6, 1] = np.nan
        inputs['inv_mass'][6, 1] = np.nan
        inputs['rest_cosine'][5:7] = np.nan
        inputs['rest_cosine'][7, 0] = 0
        predicted, position, velocity = _run(launch, inputs)
        np.testing.assert_array_equal(position[:8], predicted[:8])
        np.testing.assert_array_equal(velocity[:8], 0)
        assert velocity[-1].any()

    def test_nonfinite(self, launch):
        inputs = _kernel_inputs(7, 2)
        inputs['position'][1, 0, 0] = np.nan
        inputs['position'][2, 0, 1] = np.inf
        inputs['velocity'][3, 4, 2] = -np.inf
        inputs['constraint_valid'][3, 2] = False
        inputs['acceleration'][5, 3] = np.nan
        inputs['inv_mass'][5, 3] = 0
        _run(launch, inputs)

    def test_fixed_next_to_nonfinite(self, launch):
        clean = _kernel_inputs(7, 2)
        clean['inv_mass'][:, 1] = 0
        inputs = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in clean.items()}
        inputs['position'][1, 0, 0] = np.nan
        expected = _run(launch, clean)
        actual = _run(launch, inputs)
        np.testing.assert_array_equal(actual[1][1, 1], inputs['position'][1, 1], strict=True)
        for new, old in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(np.delete(new, 1, axis=0), np.delete(old, 1, axis=0), strict=True)

    def test_no_constraints(self, launch):
        inputs = _kernel_inputs(7, 2)
        inputs['endpoints'] = inputs['endpoints'][:0]
        for name in ('rest_cosine', 'constraint_valid'):
            inputs[name] = inputs[name][:, :0]
        inputs['velocity'].fill(2)
        inputs['acceleration'].fill(-1)
        _, _, velocity = _run(launch, inputs)
        np.testing.assert_array_equal(velocity, 1.75)


@pytest.fixture
def launch():
    return lambda kernel, args: kernel.simulate_batch(*args)


@pytest.mark.simulator
class TestSimulation(AngleCases):
    def test_grouped_tail(self, launch):
        inputs = _kernel_inputs(2049, 2)
        inputs['rest_cosine'][:] = np.random.default_rng(8108).uniform(-0.4, 0.4, (2049, 3))
        _run(launch, inputs, _kernel(inputs, 4))


@pytest.mark.compiled
class TestCompiled(AngleCases):
    @pytest.fixture
    def launch(self, tmp_path_factory, monkeypatch):
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compile_trn2 = compiled.namespace()['compile_trn2']

        def run(kernel, args):
            folder = tmp_path_factory.mktemp('angle')
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
            stats = (folder / 'sg00' / 'instruction_stats.txt').read_text()
            assert 'TENSOR_TENSOR' in stats
            return outputs

        return run
