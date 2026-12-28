"""Independent cosine differences and per-face shear step replay.

Compare resident shear steps with the reference on both CPU simulation levels.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_shear.reference import _material_inverse, _shear_gradients, pbd_shear
from neuron_sim.pbd.core.pbd_shear.reference import pbd_shear as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _geometry(points, material):
    basis = np.column_stack((material, np.ones(3)))
    coefficients = np.linalg.solve(basis, np.eye(3))[:2]
    first, second = coefficients @ points
    cosine = (first @ second) / (np.linalg.norm(first) * np.linalg.norm(second))
    return cosine, first, second, coefficients


@pytest.mark.parametrize('order', [[0, 1, 2], [2, 1, 0], [1, 2, 0]])
@pytest.mark.parametrize('shear', [-0.75, 0, 0.375])
def test_gradient(order, shear):
    material = np.array([[1., -1], [3, 0], [0, 2]])[order]
    points = material @ np.array([[1., 2, 0], [shear, 0, 1.5]]) + [2, -3, 1]
    cosine, gradients = _shear_gradients(points, _material_inverse(material))
    np.testing.assert_allclose(cosine, _geometry(points, material)[0], atol=2e-15, rtol=0)
    difference = np.empty_like(points)
    step = np.finfo(float).eps ** 0.2
    for index in np.ndindex(points.shape):
        change = np.zeros_like(points)
        change[index] = step
        samples = [_geometry(points + scale * change, material)[0] for scale in (-2, -1, 1, 2)]
        difference[index] = (samples[0] - samples[3] + 8 * (samples[2] - samples[1])) / (12 * step)
    np.testing.assert_allclose(gradients, difference, atol=16 * np.finfo(float).eps ** 0.8, rtol=0)


def _case(dtype, count=1):
    position = np.tile(np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [1.5, 1, 0.25]], dtype), (count, 1, 1))
    material = np.array([[[0, 0], [1, 0], [0, 1]], [[1, 0], [0, 1], [1, 1]]], dtype)
    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=np.tile(np.array([0, 1, 0.5, 2], dtype), (count, 1)), valid=np.ones((count, 4), bool),
                triangles=np.array([[0, 1, 2], [1, 2, 3]]), material=np.tile(material, (count, 1, 1, 1)),
                compliance=np.tile(np.array([0.125, 0], dtype), (count, 1)), constraint_valid=np.ones((count, 2), bool),
                iterations=4)


def _replay(timestep, position, velocity, acceleration, inv_mass, material, compliance,
            triangles, valid, constraint_valid, iterations):
    original = position.astype(float)
    dynamic = valid & (inv_mass > 0)
    predicted = np.where(valid[..., None], original, 0)
    predicted[dynamic] += timestep * (velocity[dynamic].astype(float) + timestep * acceleration[dynamic].astype(float))
    result = predicted.copy()
    multipliers = np.zeros(compliance.shape)
    for env in range(len(position)):
        for _ in range(iterations):
            snapshot = result[env].copy()
            moves = np.zeros_like(snapshot)
            counts = np.zeros(len(snapshot))
            rows = []
            for face, nodes in enumerate(triangles):
                if not constraint_valid[env, face] or not valid[env, nodes].all():
                    continue
                cosine, first, second, coefficients = _geometry(snapshot[nodes], material[env, face])
                product = np.linalg.norm(first) * np.linalg.norm(second)
                left = second / product - cosine * first / (first @ first)
                right = first / product - cosine * second / (second @ second)
                gradients = [row[0] * left + row[1] * right for row in coefficients.T]
                masses = inv_mass[env, nodes].astype(float)
                response = sum(weight * (grad @ grad) for weight, grad in zip(masses, gradients, strict=True))
                if not response:
                    continue
                counts[nodes] += 1
                rows.append((face, nodes, cosine, gradients, masses, response))
            # Each face's change is scaled by the reciprocal of the largest responsive-face count among its nodes,
            # for the multiplier and the motion alike: the plain sum over-shoots a node with several faces, which
            # diverges on a mesh, and scaling the motion alone would soften a compliant face.
            for face, nodes, cosine, gradients, masses, response in rows:
                alpha = float(compliance[env, face]) / timestep**2
                delta = -(cosine + alpha * multipliers[env, face]) / (response + alpha) / counts[nodes].max()
                multipliers[env, face] += delta
                for node, weight, grad in zip(nodes, masses, gradients, strict=True):
                    moves[node] += weight * delta * grad
            result[env] += moves
    recovered = np.zeros_like(original)
    recovered[dynamic] = (result[dynamic] - original[dynamic]) / timestep
    return predicted, result, recovered, multipliers


def _reference_check(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
    assert ratio.max() <= 1


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 4])
def test_shared_step(dtype, count, iterations):
    data = _case(dtype, count)
    data['iterations'] = iterations
    rng = np.random.default_rng(20)
    for name in ('position', 'velocity', 'acceleration'):
        data[name] += rng.uniform(-0.1, 0.1, data[name].shape).astype(dtype)
    data['material'][::2, 0, 1] = [1, 0.25]
    data['compliance'][1::3, 1] = 0.25
    data['constraint_valid'][2::5, 0] = False
    data['valid'][3::7, 3] = False
    before = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    expected = _replay(**data)
    actual = pbd_shear(**data)
    for field, ref in zip(actual, expected, strict=True):
        _reference_check(field, ref, dtype)
    for key, value in before.items():
        assert data[key].tobytes() == value.tobytes()
    static = ~data['valid'] | (data['inv_mass'] == 0)
    for field, ref in zip(actual[:3], expected[:3], strict=True):
        assert field[static].tobytes() == ref[static].astype(dtype).tobytes()


@pytest.mark.parametrize('tilt', [-1, 1])
@pytest.mark.parametrize('compliance', [0, 0.25])
def test_pure_shear(dtype, tilt, compliance):
    data = _case(dtype)
    data['position'][0, 2, 0] = tilt
    data['constraint_valid'][0, 1] = False
    data['inv_mass'][0] = [0, 0, 2, 0]
    data['compliance'][0, 0] = compliance
    data['iterations'] = 1
    result = pbd_shear(**data)
    delta = -tilt / np.sqrt(2) / (0.5 + 4 * compliance)
    shift = delta * np.array([1, -tilt, 0]) / np.sqrt(2)
    _reference_check(result.multiplier, np.array([[delta, 0]]), dtype)
    _reference_check(result.position[0, 2], data['position'][0, 2] + shift, dtype)
    _reference_check(result.velocity[0, 2], 2 * shift, dtype)


@pytest.mark.parametrize('mode', ['scale', 'rotation', 'singular', 'collapsed', 'parallel', 'fixed', 'disabled',
                                  'padding', 'empty'])
def test_no_response(dtype, mode):
    data = _case(dtype)
    data['constraint_valid'][0, 1] = False
    if mode == 'scale':
        data['position'][0, :3] = [[0, 0, 0], [3, 0, 0], [0, 2, 0]]
    elif mode == 'rotation':
        data['material'][0, 0] = [[0, 0], [1, 1], [-1, 2]]
        data['position'][0, :3] = [[1, 2, 3], [1, 3, 4], [1, 1, 5]]
    elif mode == 'singular':
        data['material'][0, 0] = [[1, 1], [2, 3], [3, 5]]
    elif mode == 'collapsed':
        data['position'][0, 1] = 0
    elif mode == 'parallel':
        data['position'][0, 1:3] = [[1, 2, 3], [-3, -6, -9]]
    elif mode == 'fixed':
        data['inv_mass'][:] = 0
        data['velocity'][:] = 1
    elif mode == 'empty':
        data['triangles'] = data['triangles'][:0]
        for key in ('constraint_valid', 'material', 'compliance'):
            data[key] = data[key][:, :0]
    else:
        data['constraint_valid' if mode == 'disabled' else 'valid'][0, 0] = False
        data['position'][0, 0] = [1, 2, 3]
        data['material'][0, 0] = np.nan
        data['compliance'][0, 0] = np.nan
    data['inv_mass'][0, 3] = 0
    data['position'][0, 3, 2] = -0.0
    with np.errstate(all='raise'):
        result = pbd_shear(**data)
    expected = np.where(data['valid'][..., None], data['position'], 0)
    for field, ref in zip(result, (expected, expected, np.zeros_like(data['velocity']),
                                        np.zeros_like(data['compliance'])), strict=True):
        assert field.tobytes() == ref.tobytes()


@pytest.mark.parametrize(('key', 'value'), [('timestep', 0), ('timestep', np.inf), ('iterations', -1),
                                            ('iterations', True), ('compliance', -1), ('material', np.nan),
                                            ('triangles', 4)])
def test_invalid_input(key, value):
    data = _case(np.float64)
    if isinstance(data[key], np.ndarray):
        data[key].flat[0] = value
    else:
        data[key] = value
    with pytest.raises(ValueError):
        pbd_shear(**data)


def _frame(mode, count, iterations):
    data = _case(np.float32, count)
    data['iterations'] = iterations
    points, mass = data['position'], data['inv_mass']
    if mode in ('shared', 'moving', 'skew', 'mixed'):
        rng = np.random.default_rng(120)
        points += rng.uniform(-0.08, 0.08, points.shape).astype(np.float32)
        mass[:, 1:] *= rng.uniform(0.75, 1.25, mass[:, 1:].shape).astype(np.float32)
        if mode != 'shared':
            data['velocity'][:] = rng.uniform(-0.2, 0.2, points.shape)
            data['acceleration'][:] = rng.uniform(-0.1, 0.1, points.shape)
            data['compliance'][:] = rng.uniform(0.04, 0.2, (count, 2))
        if mode == 'skew':
            data['material'][:] = [[[2, -1], [2.2, 0.4], [3, -0.75]], [[1, 0], [0, 1], [1.2, 1.3]]]
            data['timestep'] = 0.375
        if mode == 'mixed':
            data['constraint_valid'][1::4, 0] = False
            data['valid'][2::4, 3] = False
            points[2::4, 3] = np.nan
            mass[2::4, 3] = np.nan
            mass[3::4] = 0
            data['material'][1::4, 0] = np.nan
            data['compliance'][2::4, 1] = np.nan
            data['valid'][-1, 0] = False
        return data
    if mode == 'empty':
        data['triangles'] = data['triangles'][:0]
        for name in ('constraint_valid', 'material', 'compliance'):
            data[name] = data[name][:, :0]
        data['acceleration'][:, 2, 1] = -1
        return data
    data['constraint_valid'][:, 1] = False
    points[:, 3, 2] = -0.
    mass[:, 3] = 0
    if mode == 'scale':
        points[:, 1:3] = [[3, 0, 0], [0, 2, 0]]
    elif mode == 'singular':
        data['material'][:, 0] = [[1, 1], [2, 3], [3, 5]]
    elif mode == 'collapsed':
        points[:, 1] = 0
    elif mode == 'parallel':
        points[:, 1:3] = [[1, 2, 3], [-3, -6, -9]]
    elif mode == 'fixed':
        mass[:] = 0
        data['velocity'][:] = 1
        data['acceleration'][:] = -3
    elif mode == 'disabled':
        data['constraint_valid'][:] = False
        data['material'][:] = np.nan
        data['compliance'][:] = np.nan
    elif mode == 'invalid':
        data['valid'][:, 1] = False
        points[:, 1] = np.nan
        mass[:, 1] = np.nan
    elif mode == 'shear':
        points[:, 2, 0] = np.linspace(-0.75, -0.25, count)
        data['compliance'][:] = 0
    else:
        raise ValueError(mode)
    return data


def _run(level, data, folder):
    from neuron_sim.pbd.core.pbd_shear import kernel as shear
    from neuron_sim.runtime.conv import CAPACITY
    count, particles = data['valid'].shape
    kernel = shear.build(data['triangles'], particles, data['iterations'])
    assert 0 < kernel.sbuf_peak <= CAPACITY
    frame = SimpleNamespace(nenv=count, **data)
    frame.timestep = np.full((count, 3), data['timestep'], np.float32)
    batches = []
    for index, args in enumerate(kernel.batches(frame)):
        if level == 'nki':
            outputs = kernel.simulate_batch(*args)
        else:
            from tests.support.compiled import compile_trn2

            artifacts = folder / str(index)
            artifacts.mkdir()
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    assert len(batches) == (count + 127) // 128
    result = {}
    for name, chunks in zip(kernel.output_names, zip(*batches, strict=True), strict=True):
        rows = len(data['triangles']) if name in ('active', 'multiplier') else particles
        width = 1 if name in ('active', 'dynamic', 'multiplier') else 3
        assert all(chunk.shape == (128, 1, rows, width) for chunk in chunks)
        values = np.concatenate(chunks)[:count, 0]
        result[name] = values[..., 0] if width == 1 else values
    if not len(data['triangles']):
        result['multiplier'] = np.empty((count, 0), np.float32)
        result['active'] = np.empty((count, 0), np.int32)
    return result


def _kernel_check(actual, expected, mode, data):
    dynamic = data['valid'] & (data['inv_mass'] > 0)
    active = data['constraint_valid'] & data['valid'][:, data['triangles']].all(axis=-1)
    np.testing.assert_array_equal(actual['dynamic'], dynamic.astype(np.int32), strict=True)
    np.testing.assert_array_equal(actual['active'], active.astype(np.int32), strict=True)
    exact = mode in ('scale', 'singular', 'collapsed', 'parallel', 'fixed', 'disabled', 'invalid')
    for name, target in expected._asdict().items():
        values = actual[name]
        assert values.dtype == target.dtype == np.float32 and values.shape == target.shape
        mask = ~active if name == 'multiplier' else ~dynamic
        if exact:
            assert values.tobytes() == target.tobytes(), name
        assert values[mask].tobytes() == target[mask].tobytes(), name
        if not target.size:
            continue
        reference64 = target.astype(np.float64)
        error = np.abs(values - reference64)
        ratio = error / ((1 + np.abs(reference64)) * (16 * np.finfo(np.float32).eps))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (mode, name, worst)
    if mode == 'shear':
        assert np.all(actual['multiplier'][:, 0] > 0)
    if mode == 'scale':
        assert not actual['multiplier'].any()


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'compiler'])
@pytest.mark.parametrize('mode,count,iterations', [
    ('shear', 1, 1), ('shear', 7, 3), ('scale', 7, 2), ('shared', 1, 1), ('shared', 7, 4),
    ('shared', 129, 4), ('moving', 7, 0), ('moving', 7, 3), ('skew', 7, 3), ('mixed', 129, 3),
    ('singular', 1, 2), ('collapsed', 7, 2), ('parallel', 1, 2), ('fixed', 7, 2),
    ('disabled', 7, 2), ('invalid', 7, 2), ('empty', 7, 2),
])
def test_step(level, mode, count, iterations, tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    data = _frame(mode, count, iterations)
    expected = reference(**data)
    _kernel_check(_run(level, data, tmp_path), expected, mode, data)


@pytest.mark.simulator
@pytest.mark.parametrize('mode', ['mixed', 'empty'])
def test_nki_entry(mode, monkeypatch):
    from neuron_sim.pbd.core.pbd_shear import kernel as shear
    data = _frame(mode, 129, 3)
    expected = reference(**data)

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected reference dispatch')

    monkeypatch.setattr('neuron_sim.pbd.core.pbd_shear.reference.pbd_shear', forbidden)
    actual = shear.pbd_shear(**data)
    assert actual._fields == expected._fields
    for values, target in zip(actual, expected, strict=True):
        assert values.shape == target.shape and values.dtype == target.dtype
        assert np.all(np.abs(values.astype(float) - target) <= 16 * np.finfo(np.float32).eps * (1 + np.abs(target)))
