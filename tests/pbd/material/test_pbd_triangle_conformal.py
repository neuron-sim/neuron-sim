"""Affine reference mapping, quadratic differences and scalar XPBD replay.

The kernel cases run the same full-step cases through NKI and trn2 compiler simulation.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.material.pbd_triangle_conformal.reference import _conformal_gradients, _material_inverse, pbd_triangle_conformal
from neuron_sim.pbd.material.pbd_triangle_conformal.reference import pbd_triangle_conformal as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_check(actual, expected, dtype):
    assert actual.shape == expected.shape and actual.dtype == dtype
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
    assert np.all(ratio <= 1)


def _metric(points, reference):
    affine = np.column_stack((reference, np.ones(3)))
    tangent = np.linalg.solve(affine, points)[:2]
    gram = tangent @ tangent.T
    return np.array([gram[0, 1], (gram[0, 0] - gram[1, 1]) / 2])


def _differences(points, reference):
    """A unit-wide symmetric difference is exact for a quadratic in each coordinate."""
    gradient = np.empty((2, 3, 3))
    for vertex, axis in np.ndindex(3, 3):
        offset = np.zeros((3, 3))
        offset[vertex, axis] = 0.5
        gradient[:, vertex, axis] = _metric(points + offset, reference) - _metric(points - offset, reference)
    return gradient


@pytest.mark.parametrize('order', [[0, 1, 2], [2, 1, 0], [1, 2, 0]])
def test_metric_and_gradients(dtype, order):
    reference = np.array([[1, -1], [3, 0], [0, 2]], dtype)[order]
    points = np.array([[0, 0.5, -1], [2, 1, 0.5], [-1, 2, 1]], dtype)[order]
    residual, gradients = _conformal_gradients(points, _material_inverse(reference))
    reference_check(residual, _metric(points.astype(float), reference), dtype)
    reference_check(gradients, _differences(points.astype(float), reference), dtype)


def reference_case(dtype, count=1):
    points = np.array([[0, 0, 0], [1.25, 0, 0], [0.5, 1, 0.25], [1.5, 1, 0], [-0.5, 0.75, 0.5]], dtype)
    position = np.tile(points, (count, 1, 1))
    local = np.array([[[0, 0], [1, 0], [0, 1]], [[0, 1], [1, 1], [-1, 1.25]]], dtype)
    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=np.tile(np.array([0, 1, 0.5, 2, 1.5], dtype), (count, 1)), valid=np.ones((count, 5), bool),
                triangles=np.array([[0, 1, 2], [2, 3, 4]]), reference=np.tile(local, (count, 1, 1, 1)),
                compliance=np.tile(np.array([[0.125, 0.25], [0, 0.0625]], dtype), (count, 1, 1)),
                constraint_valid=np.ones((count, 2), bool), iterations=4)


@pytest.mark.parametrize('scale', [1, 0.25, 3])
def test_similarity_is_free(dtype, scale):
    data = reference_case(dtype)
    data['constraint_valid'][0, 1] = False
    data['compliance'].fill(0)
    local = data['reference'][0, 0]
    local[:] = [[1, -1], [3, -1], [1.5, 0]]
    rotation = np.array([[0, 0, -1], [1, 0, 0]], dtype)
    data['position'][0, :3] = scale * (local @ rotation) + [2, -1, 4]
    result = pbd_triangle_conformal(**data)
    np.testing.assert_array_equal(result.position, data['position'])
    np.testing.assert_array_equal(result.velocity, 0)
    np.testing.assert_array_equal(result.multiplier, 0)


@pytest.mark.parametrize('second', [[0.75, 1, 0], [0, 2, 0]])
def test_shear_and_stretch(dtype, second):
    data = reference_case(dtype)
    data['constraint_valid'][0, 1] = False
    data['position'][0, 1:3] = [[1, 0, 0], second]
    data['compliance'].fill(0)
    result = pbd_triangle_conformal(**data)
    local = data['reference'][0, 0]
    before = _metric(data['position'][0, :3], local)
    after = _metric(result.position[0, :3], local)
    assert np.linalg.norm(after) < np.linalg.norm(before)
    _compare(data, result, dtype)


def _replay(timestep, position, velocity, acceleration, inv_mass, reference, compliance,
            triangles, valid, constraint_valid, iterations):
    original = position.astype(float)
    dynamic = valid & (inv_mass > 0)
    predicted = np.where(valid[..., None], original, 0)
    predicted[dynamic] += timestep * (velocity[dynamic].astype(float) + timestep * acceleration[dynamic].astype(float))
    projected = predicted.copy()
    multiplier = np.zeros(compliance.shape)
    for env in range(len(position)):
        for _ in range(iterations):
            snapshot = projected[env].copy()
            moves = np.zeros_like(snapshot)
            counts = np.zeros(len(snapshot))
            rows = []
            for face, nodes in enumerate(triangles):
                if not constraint_valid[env, face] or not valid[env, nodes].all():
                    continue
                points = snapshot[nodes]
                local = reference[env, face].astype(float)
                residual = _metric(points, local)
                gradients = _differences(points, local)
                response = np.zeros((2, 2))
                for index, node in enumerate(nodes):
                    jacobian = gradients[:, index]
                    response += inv_mass[env, node] * (jacobian @ jacobian.T)
                counts[nodes] += np.any(np.diag(response) > 0)
                rows.append((face, nodes, residual, gradients, response))
            # One joint solve per face; both components' changes are scaled by the reciprocal of the largest
            # responsive-face count among the face's nodes, for the multipliers and the motion alike: the plain sum
            # over-shoots a node with several faces, which diverges on a mesh, and scaling the motion alone would
            # soften a compliant face.
            for face, nodes, residual, gradients, response in rows:
                alpha = compliance[env, face].astype(float) / timestep**2
                delta = np.linalg.solve(response + np.diag(alpha), -residual - alpha * multiplier[env, face])
                delta /= max(counts[nodes].max(), 1)
                multiplier[env, face] += delta
                for index, node in enumerate(nodes):
                    moves[node] += inv_mass[env, node] * (delta @ gradients[:, index])
            projected[env] += moves
    recovered = np.zeros_like(original)
    recovered[dynamic] = (projected[dynamic] - original[dynamic]) / timestep
    return predicted, projected, recovered, multiplier


def _compare(data, result, dtype):
    for actual, expected in zip(result, _replay(**data), strict=True):
        reference_check(actual, expected, dtype)
    fixed = data['valid'] & (data['inv_mass'] == 0)
    for positions in (result.predicted_position, result.position):
        np.testing.assert_array_equal(positions[fixed].view('u1'), data['position'][fixed].view('u1'))
        np.testing.assert_array_equal(positions[~data['valid']], 0)
    np.testing.assert_array_equal(result.velocity[fixed | ~data['valid']], 0)
    inactive = ~data['constraint_valid'] | ~data['valid'][:, data['triangles']].all(axis=-1)
    np.testing.assert_array_equal(result.multiplier[inactive], 0)


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 4])
def test_shared_vertex(dtype, count, iterations):
    data = reference_case(dtype, count)
    data['iterations'] = iterations
    rng = np.random.default_rng(37)
    for name in ('position', 'velocity', 'acceleration'):
        data[name] += rng.uniform(-0.1, 0.1, data[name].shape).astype(dtype)
    data['reference'][::2, 0, 1, 1] = 0.25
    data['compliance'][1::3, 1, 0] = 0.25
    data['constraint_valid'][2::5, 0] = False
    data['valid'][3::7, 4] = False
    data['inv_mass'][3::7, 4] = np.nan
    data['reference'][2::5, 0] = np.nan
    data['compliance'][3::7, 1] = np.nan
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    _compare(data, pbd_triangle_conformal(**data), dtype)


def test_no_response(dtype):
    data = reference_case(dtype, 5)
    data['constraint_valid'][:, 1] = False
    data['reference'][0, 0] = [[1, 1], [2, 3], [3, 5]]
    data['reference'][1, 0] = 0
    data['inv_mass'][2] = 0
    data['position'][3, :3] = 1
    data['position'][4, 1:3] = [[1, 0, 0], [2, 0, 0]]
    data['inv_mass'][4, 2] = 0
    data['compliance'][4] = 0
    with np.errstate(all='raise'):
        result = pbd_triangle_conformal(**data)
    np.testing.assert_array_equal(result.position.view('u1'), data['position'].view('u1'))
    np.testing.assert_array_equal(result.velocity, 0)
    np.testing.assert_array_equal(result.multiplier, 0)


def test_two_fixed_and_degenerate_neighbors(dtype):
    data = reference_case(dtype, 2)
    data['iterations'] = 1
    data['compliance'].fill(0)
    data['reference'][:, 1] = [[0, 1], [1, 2], [2, 3]]
    data['inv_mass'][:, :3] = [0, 0, 1]
    data['position'][:, 1] = [[1, 0, 0], [0, 0, 0]]
    data['position'][:, 2] = [[0.5, 1, 0], [0, 1, 0]]
    expected = data['position'].copy()
    expected[:, 2] = [[0, 1.125, 0], [0, 0.5, 0]]
    result = pbd_triangle_conformal(**data)
    np.testing.assert_array_equal(result.position, expected)
    np.testing.assert_array_equal(result.velocity, 2 * (expected - data['position']))
    np.testing.assert_array_equal(result.multiplier[:, 0], [[-0.5625, -0.125], [0, 0.5]])
    np.testing.assert_array_equal(result.multiplier[:, 1], 0)


def test_empty_faces(dtype):
    data = reference_case(dtype)
    data['triangles'] = data['triangles'][:0]
    for name in ('reference', 'compliance', 'constraint_valid'):
        data[name] = data[name][:, :0]
    data['velocity'].fill(1)
    _compare(data, pbd_triangle_conformal(**data), dtype)


@pytest.mark.parametrize('field,value', [('timestep', 0), ('iterations', -1), ('iterations', True),
                                         ('compliance', -1), ('reference', np.inf), ('triangles', 5)])
def test_invalid_input(field, value):
    data = reference_case(np.float32)
    if isinstance(data[field], np.ndarray):
        data[field].flat[0] = value
    else:
        data[field] = value
    with pytest.raises(ValueError):
        pbd_triangle_conformal(**data)


def kernel_case(kind, count, iterations):
    nodes = np.array([[0, 1, 2], [2, 3, 1]])
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1.25, 1, 0.5]], np.float32)
    position = np.tile(points, (count, 1, 1))
    velocity = np.zeros_like(position)
    acceleration = np.zeros_like(position)
    mass = np.tile(np.array([0, 1, 2, 0.5], np.float32), (count, 1))
    valid = np.ones_like(mass, bool)
    reference = np.tile(np.array([[[0, 0], [1, 0], [0, 1]], [[1, 2], [2, 2.5], [2, 1]]], np.float32),
                        (count, 1, 1, 1))
    enabled = np.ones((count, 2), bool)
    compliance = np.tile(np.array([[0.125, 0.25], [0.0625, 0.375]], np.float32), (count, 1, 1))
    env = np.arange(count)
    if kind in ('similarity', 'stretch', 'shear', 'singular'):
        enabled[:, 1] = False
        compliance.fill(0)
        if kind == 'similarity':
            position *= np.where(env % 2, 0.25, 3)[:, None, None]
        elif kind == 'stretch':
            position[:, 2, 1] = 2
        elif kind == 'shear':
            position[:, 2, 0] = 0.75
        else:
            mass[:, 2] = 0
            position[:, 2] = [2, 0, 0]
            position[1::2, 2] = 0
    else:
        position[:, 2, 0] = 0.25 + env / (2 * count)
        velocity[:, 1, 2] = -0.125
        acceleration[:, 2, 1] = 0.375
        mass[:, 1] += (env % 5) / 8
        reference[:, 1, 2, 0] += (env % 3) / 8
        if kind == 'disabled':
            enabled[::3, 0] = False
            reference[::3, 0] = np.nan
            compliance[::3, 0] = np.inf
            valid[1::3, 1] = False
            position[1::3, 1] = np.nan
            mass[1::3, 1] = np.nan
            reference[2::3, 1, 2] = reference[2::3, 1, 1]
            mass[-1] = 0
    return dict(timestep=0.5, position=position, velocity=velocity, acceleration=acceleration, inv_mass=mass,
                reference=reference, compliance=compliance, triangles=nodes, valid=valid,
                constraint_valid=enabled, iterations=iterations)


def _compiled(data, folder, monkeypatch):
    from neuron_sim.pbd.material.pbd_triangle_conformal import kernel
    from neuron_sim.runtime.conv import CAPACITY

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    tools = compiled.namespace()
    count, particles = data['valid'].shape
    program = kernel.build(data['triangles'], particles, data['iterations'])
    assert 0 < program.sbuf_peak <= CAPACITY
    frame = SimpleNamespace(nenv=count, **data)
    frame.timestep = np.full((count, 3), data['timestep'], np.float32)
    batches = []
    for index, args in enumerate(program.batches(frame)):
        directory = folder / str(index)
        directory.mkdir()
        neff, outputs = tools['compile_trn2'](program.function, *args, artifacts_dir=str(directory),
                                             simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        counts = tools['instruction_counts'](directory)
        assert sum(counts.values()) > 0
        batches.append(outputs)
    assert len(batches) == (count + 127) // 128
    return kernel.ConformalStep(*(np.concatenate(parts)[:count, 0] for parts in zip(*batches, strict=True)))


def kernel_check(data, actual):
    expected = numpy_ref(**data)
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        error = abs(got.astype(float) - want)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(want.astype(float))))
        assert ratio.max() <= 1, name
        exact = want == 0 if name == 'multiplier' else fixed
        if name == 'position':
            exact = exact | np.all(want == expected.predicted_position, axis=-1)
        np.testing.assert_array_equal(got[exact].view(np.uint32), want[exact].view(np.uint32), err_msg=name)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('kind,count,iterations', [('similarity', 7, 2), ('stretch', 1, 1), ('shear', 1, 2),
                                                  ('shared', 129, 3), ('disabled', 7, 2), ('singular', 7, 1),
                                                  ('free', 7, 0)])
def test_step(level, kind, count, iterations, tmp_path, monkeypatch):
    from neuron_sim.pbd.material.pbd_triangle_conformal import kernel

    data = kernel_case(kind, count, iterations)
    actual = (kernel.pbd_triangle_conformal(**data) if level == 'nki' else _compiled(data, tmp_path, monkeypatch))
    kernel_check(data, actual)
    if kind == 'stretch':
        assert actual.multiplier[0, 0, 0] == 0 and actual.multiplier[0, 0, 1] != 0
    elif kind == 'shear':
        assert actual.multiplier[0, 0, 0] != 0
    elif kind == 'shared':
        assert np.all(actual.multiplier[-1] != 0)
        assert not np.array_equal(actual.position[-1], actual.position[0])
    elif kind in ('similarity', 'free'):
        np.testing.assert_array_equal(actual.position, actual.predicted_position)
        np.testing.assert_array_equal(actual.multiplier, 0)
