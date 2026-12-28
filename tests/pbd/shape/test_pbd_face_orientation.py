"""Independent projected-area differences and scalar unilateral projection, then both NKI execution levels
compared to the float32 reference step.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_face_orientation.reference import _signed_area_gradients, pbd_face_orientation
from neuron_sim.pbd.shape.pbd_face_orientation.reference import pbd_face_orientation as reference
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _form(normal):
    nx, ny, nz = normal
    return np.array([[0, nz, -ny], [-nz, 0, nx], [ny, -nx, 0]]) / 2


@pytest.mark.parametrize('normal', [[0, 0, -1], [2, -3, 6], [-4, 3, 0]])
def test_three_vertex_differences(normal):
    unit = normal / np.linalg.norm(normal)
    points = np.array([[0.25, -1, 0.5], [2, 0.5, -1], [-0.5, 0.75, 1]])

    def measure(vertices):
        first, second, third = vertices
        return (second - first) @ _form(unit) @ (third - first)

    area, gradients = _signed_area_gradients(points, unit)
    step = 0.25
    numeric = np.empty_like(points)
    for index in np.ndindex(points.shape):
        offset = np.zeros_like(points)
        offset[index] = step
        numeric[index] = (measure(points + offset) - measure(points - offset)) / (2 * step)
    _check(area, measure(points))
    _check(gradients, numeric)


def _check(actual, expected):
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected))
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound, initial=0)
    assert ratio <= 1, ratio
    return ratio


def _reference_case(dtype, count=1):
    points = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [2, 1, 0]], dtype)
    position = np.tile(points, (count, 1, 1))
    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=np.tile(np.array([0, 0, 1, 0], dtype), (count, 1)), valid=np.ones((count, 4), bool),
                reference_normal=np.tile(np.array([0, 0, 4], dtype), (count, 2, 1)),
                min_area=np.full((count, 2), 0.5, dtype), compliance=np.zeros((count, 2), dtype),
                triangles=np.array([[0, 1, 2], [3, 2, 1]]), constraint_valid=np.ones((count, 2), bool), iterations=1)


def _exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def test_equal_area_mirror_and_moving_normal(dtype):
    case = _reference_case(dtype, 4)
    case['constraint_valid'][:, 1] = False
    case['position'][1:3, 2, 1] = -1
    case['reference_normal'][2, 0, 2] = -2
    case['position'][3, 2, 1] = 0.25
    result = pbd_face_orientation(**case)
    expected = case['position'].copy()
    expected[[1, 3], 2, 1] = 0.5
    _exact(result.position, expected)
    _exact(result.velocity, (expected - case['position']) * 2)
    _exact(result.multiplier, np.array([[0, 0], [1.5, 0], [0, 0], [0.25, 0]], dtype))
    reaction = np.zeros_like(expected)
    reaction[1, :2] = [[-3, 6, 0], [3, 0, 0]]
    reaction[3, :2] = [[0.125, 1, 0], [-0.125, 0, 0]]
    _exact(result.reaction, reaction)


@pytest.mark.parametrize('dt', [0.125, 1.0])
def test_compliant_collinear_face(dtype, dt):
    case = _reference_case(dtype)
    case['timestep'] = dt
    case['constraint_valid'][0, 1] = False
    case['position'][0, 2] = [1, 0, 0]
    case['compliance'][0, 0] = dt**2
    case['iterations'] = 4
    result = pbd_face_orientation(**case)
    assert result.multiplier[0, 0] == 0.25
    assert result.position[0, 2, 1] == 0.25
    assert result.velocity[0, 2, 1] == 0.25 / dt
    _exact(result.reaction[0, :, 1], np.array([0.125, 0.125, 0, 0], dtype) / dt**2)


# Nodes 1 and 2 carry both faces, so each face's change is halved before the clamp, for its multiplier and its motion
# alike (the plain sum over-shoots a node with several faces, which diverges on a mesh; scaling only the motion would
# soften a compliant face). Both gradients at node 2 are +y with unit response. Round 1: changes 0.25 and 0.75 halved
# to 0.125 and 0.375, node 2 rises 0.5 and both areas are 0.5. Round 2: face 0 wants -0.25, halved to -0.125, which
# releases its whole multiplier; face 1 adds 0.125: no net motion. Round 3: face 0 is clamped at zero, face 1 adds
# 0.125 again and node 2 rises to 0.625.
@pytest.mark.parametrize('rounds,height,loads', [(1, 0.5, [0.125, 0.375]), (2, 0.5, [0, 0.5]),
                                                 (3, 0.625, [0, 0.625])])
def test_shared_edge_releases_multiplier(dtype, rounds, height, loads):
    case = _reference_case(dtype)
    case['position'][0, 2:] = [[1, 0, 0], [0, 0, 0]]
    case['triangles'][1] = [3, 1, 2]
    case['min_area'][0] = [0.25, 0.75]
    case['iterations'] = rounds
    result = pbd_face_orientation(**case)
    _exact(result.multiplier, np.array([loads], dtype))
    assert result.position[0, 2, 1] == height
    assert result.velocity[0, 2, 1] == 2 * height
    assert result.reaction[0, :, 1].sum() == 4 * sum(loads)


def _scalar(timestep, position, velocity, acceleration, inv_mass, reference_normal, min_area,
            compliance, triangles, valid, constraint_valid, iterations):
    original = position.astype(float)
    dynamic = valid & (inv_mass > 0)
    predicted = np.where(valid[..., None], original, 0)
    predicted[dynamic] += timestep * (velocity[dynamic].astype(float) + timestep * acceleration[dynamic].astype(float))
    result = predicted.copy()
    reaction = np.zeros_like(original)
    multiplier = np.zeros(compliance.shape)
    for env in range(len(position)):
        for _ in range(iterations):
            snapshot = result[env].copy()
            # A face's change is scaled by the reciprocal of the largest count, among its nodes, of enabled faces
            # with a response, binding or not, before the clamp: the plain sum over-shoots a node with several
            # faces, which diverges on a mesh, and scaling only the motion would soften a compliant face.
            moves = np.zeros_like(snapshot)
            counts = np.zeros(len(snapshot))
            rows = []
            for face, nodes in enumerate(triangles):
                if not constraint_valid[env, face] or not valid[env, nodes].all():
                    continue
                normal = reference_normal[env, face].astype(float)
                if not normal.any():
                    continue
                form = _form(normal / np.linalg.norm(normal))
                first, second, third = snapshot[nodes]
                left = form @ (third - first)
                right = form.T @ (second - first)
                area = (second - first) @ left
                derivatives = (-left - right, left, right)
                weights = inv_mass[env, nodes].astype(float)
                response = sum(weight * (grad @ grad) for weight, grad in zip(weights, derivatives, strict=True))
                if response == 0:
                    continue
                counts[nodes] += 1
                rows.append((face, nodes, area, derivatives, response))
            for face, nodes, area, derivatives, response in rows:
                old = multiplier[env, face]
                soft = float(compliance[env, face]) / timestep**2
                change = (min_area[env, face] - area - soft * old) / (response + soft) / counts[nodes].max()
                new = max(0, old + change)
                multiplier[env, face] = new
                for node, grad in zip(nodes, derivatives, strict=True):
                    load = (new - old) * grad
                    if dynamic[env, node]:
                        moves[node] += float(inv_mass[env, node]) * load
                    else:
                        reaction[env, node] -= load / timestep**2
            result[env] += moves
    speed = np.zeros_like(original)
    speed[dynamic] = (result[dynamic] - original[dynamic]) / timestep
    return predicted, result, speed, multiplier, reaction


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('rounds', [0, 1, 5])
def test_scalar_shared_faces(dtype, count, rounds):
    case = _reference_case(dtype, count)
    rng = np.random.default_rng(350)
    case['iterations'] = rounds
    case['inv_mass'][:] = [0, 0.5, 1.25, 0]
    case['position'][:, 2, 1] = 0.25
    for name in ('position', 'velocity', 'acceleration', 'reference_normal'):
        field = case[name]
        field += rng.uniform(-0.125, 0.125, field.shape).astype(dtype)
    case['reference_normal'][::3, 1] *= -1
    case['min_area'][:] = rng.uniform(0.5, 1, (count, 2))
    case['compliance'][:] = rng.uniform(0.125, 0.5, (count, 2))
    case['compliance'][1::3, 0] = 0
    case['constraint_valid'][2::5, 1] = False
    case['valid'][3::7, 3] = False
    for field in case.values():
        if isinstance(field, np.ndarray):
            field.flags.writeable = False
    expected = _scalar(**case)
    result = pbd_face_orientation(**case)
    assert all(field.dtype == dtype for field in result)
    for field, ref in zip(result, expected, strict=True):
        _check(field, ref)
    fixed = case['inv_mass'] == 0
    _exact(result.position[fixed], expected[1][fixed].astype(dtype))
    _exact(result.velocity[fixed], np.zeros_like(result.velocity[fixed]))
    _exact(result.reaction[~fixed], np.zeros_like(result.reaction[~fixed]))


def test_no_response(dtype):
    case = _reference_case(dtype, 5)
    case['iterations'] = 3
    case['min_area'][:] = 2
    case['compliance'][:] = 0.5
    case['reference_normal'][0] = 0
    case['inv_mass'][1] = 0
    case['position'][2] = 1
    case['constraint_valid'][3] = False
    case['valid'][4, 1] = False
    case['position'][4, 1] = np.nan
    case['reference_normal'][3:] = np.nan
    case['min_area'][3:] = np.nan
    case['compliance'][3:] = np.nan
    expected = np.where(case['valid'][..., None], case['position'], 0)
    with np.errstate(all='raise'):
        result = pbd_face_orientation(**case)
    _exact(result.predicted_position, expected)
    _exact(result.position, expected)
    for field in (result.multiplier, result.velocity, result.reaction):
        _exact(field, np.zeros_like(field))


@pytest.mark.parametrize('name,value', [('timestep', 0), ('iterations', -1), ('iterations', True),
                                        ('compliance', -1), ('min_area', np.nan), ('reference_normal', np.inf),
                                        ('triangles', 4)])
def test_invalid_inputs(name, value):
    case = _reference_case(np.float64)
    if isinstance(case[name], np.ndarray):
        case[name].flat[0] = value
    else:
        case[name] = value
    with pytest.raises(ValueError):
        pbd_face_orientation(**case)


def _kernel_case(kind, count, rounds):
    position = np.tile(np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [2, 1, 0]], np.float32), (count, 1, 1))
    velocity = np.zeros_like(position)
    acceleration = np.zeros_like(position)
    mass = np.tile(np.array([0, 1, 2, 0], np.float32), (count, 1))
    normal = np.tile(np.array([0, 0, 4], np.float32), (count, 2, 1))
    lower = np.full((count, 2), 1.5, np.float32)
    compliance = np.zeros_like(lower)
    valid = np.ones_like(mass, bool)
    enabled = np.ones_like(lower, bool)
    triangles = np.array([[0, 1, 2], [3, 2, 1]])
    if kind == 'mirror':
        position[1::2, :, 1] *= -1
        lower[:] = 0.5
    elif kind == 'runtime':
        lower[:] = 0.5
        normal[1:, 0, 2] = -2
        enabled[2:, 0] = False
    elif kind == 'release':
        position[:, 2:] = [[1, 0, 0], [0, 0, 0]]
        triangles[1] = [3, 1, 2]
        lower[:] = [0.25, 0.75]
        mass[:] = [0, 0, 1, 0]
    elif kind == 'fixed':
        mass[:] = 0
        velocity[:] = 3
        compliance[:] = 0.25
    elif kind == 'zero':
        normal[::2] = 0
        position[1::2] = 1
    elif kind == 'masked':
        valid[::2, 1] = False
        position[::2, 1] = np.nan
        mass[::2, 1] = np.nan
        enabled[1::2] = False
        normal[:] = np.nan
        lower[:] = np.nan
        compliance[:] = np.nan
    elif kind == 'collinear':
        position[:, 2] = [1, 0, 0]
        enabled[:, 1] = False
        compliance[:] = 0.125
    elif kind in ('skew', 'tail', 'predict'):
        rng = np.random.default_rng(135)
        position += rng.uniform(-0.2, 0.2, position.shape).astype(np.float32)
        velocity[:] = rng.uniform(-0.5, 0.5, velocity.shape)
        acceleration[:] = rng.uniform(-1, 1, acceleration.shape)
        normal[:, 0] = [2, -3, 6]
        normal[:, 1] = [-1, 2, 2]
        compliance[:] = [0.125, 0.25]
        if kind == 'tail':
            normal[-1, 0] *= -1
            enabled[-1, 1] = False
            mass[-1, 3] = 0.75
    elif kind == 'single':
        triangles = triangles[:1]
        normal, lower, compliance, enabled = (field[:, :1] for field in (normal, lower, compliance, enabled))
    return dict(timestep=0.5, position=position, velocity=velocity, acceleration=acceleration, inv_mass=mass,
                reference_normal=normal, min_area=lower, compliance=compliance, triangles=triangles, valid=valid,
                constraint_valid=enabled, iterations=rounds)


def _compiled(case, tmp_path):
    from neuron_sim.pbd.shape.pbd_face_orientation import kernel as device

    count, particles, _ = case['position'].shape
    kernel = device.build((particles, case['triangles'], case['iterations']))
    data = SimpleNamespace(nenv=count, **case)
    data.timestep = np.full((count, 3), case['timestep'], np.float32)
    compiler = compiled.namespace()
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    assert len(batches) == (count + 127) // 128
    results = []
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        shape = case['min_area'].shape if name == 'multiplier' else case['position'].shape
        results.append(np.concatenate(parts).reshape(-1, *shape[1:])[:count])
    return device.FaceOrientationStep(*results)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('kind,count,rounds', [
    ('mirror', 7, 1), ('single', 1, 1), ('shared', 1, 3), ('release', 1, 2), ('release', 7, 3),
    ('fixed', 1, 1), ('zero', 7, 2), ('masked', 7, 1), ('collinear', 1, 1), ('skew', 7, 4),
    ('tail', 129, 3), ('predict', 7, 0), ('runtime', 7, 1),
])
def test_step(level, kind, count, rounds, tmp_path):
    from neuron_sim.pbd.shape.pbd_face_orientation import kernel as device

    case = _kernel_case(kind, count, rounds)
    expected = reference(**case)
    actual = device.pbd_face_orientation(**case) if level == 'nki' else _compiled(case, tmp_path)
    fixed = (case['inv_mass'] == 0) | ~case['valid']
    for name, result, target in zip(expected._fields, actual, expected, strict=True):
        assert result.dtype == target.dtype == np.float32 and result.shape == target.shape
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(target.astype(float)))
        ratio = np.abs(result.astype(float) - target) / bound
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        if kind in ('fixed', 'zero', 'masked'):
            assert result.tobytes() == target.tobytes()
        if name in ('predicted_position', 'position', 'velocity'):
            assert result[fixed].tobytes() == target[fixed].tobytes()
    assert not actual.reaction[~fixed].any()
    if kind == 'mirror':
        assert not actual.multiplier[::2].any() and np.all(actual.multiplier[1::2] > 0)
    if kind == 'runtime':
        np.testing.assert_array_equal(np.flatnonzero(actual.multiplier[:, 0]), [1])
    if kind == 'release':
        assert np.all(actual.multiplier[:, 0] == 0) and np.all(actual.multiplier[:, 1] > 0)
    if kind == 'tail':
        assert actual.multiplier[-1, 0] > 0 and actual.multiplier[-1, 1] == 0
