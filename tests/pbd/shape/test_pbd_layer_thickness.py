"""Independent plane-distance differences and projected-foot XPBD replay, then every sweep prefix of the
kernel, including the final geometry readback, compared to the reference.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_layer_thickness.reference import _thickness_gradients, pbd_layer_thickness
from neuron_sim.pbd.shape.pbd_layer_thickness.reference import pbd_layer_thickness as reference
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_case(dtype, count=1):
    nodes = np.array([[0, 0, 0], [1, 0, .5], [0, 1, .25],
                      [.25, -.25, .5], [1.25, 0, 1], [.5, 1, .875], [1.5, 1, 1.25]], dtype=dtype)
    position = np.tile(nodes, (count, 1, 1))
    position[:, 3:, 2] += np.linspace(-.125, .25, count, dtype=dtype)[:, None]
    rng = np.random.default_rng(40)
    mass = rng.uniform(.25, 1.5, position.shape[:2]).astype(dtype)
    mass[::3, 1] = 0
    weights = np.tile(np.array([[[.5, .25, .25], [.25, .5, .25]],
                                [[.125, .5, .375], [.5, 0, .5]]], dtype=dtype), (count, 1, 1, 1))
    weights[1::2, 0, 1] = [1, 0, 0]
    return dict(timestep=.5, position=position, velocity=rng.normal(0, .04, position.shape).astype(dtype),
                acceleration=rng.normal(0, .02, position.shape).astype(dtype), inv_mass=mass,
                weights=weights, thickness=rng.uniform(.125, .375, (count, 2)).astype(dtype),
                compliance=rng.uniform(.01, .2, (count, 2)).astype(dtype),
                bindings=np.array([[[0, 1, 2], [3, 5, 4]], [[1, 2, 0], [4, 6, 5]]]),
                valid=np.ones_like(mass, bool), constraint_valid=np.ones((count, 2), bool), iterations=4)


def _signed(points, weights):
    edges = points[0, 1:] - points[0, 0]
    offset = weights[1] @ points[1] - weights[0] @ points[0]
    return np.linalg.det(np.vstack((edges, offset))) / np.sqrt(np.linalg.det(edges @ edges.T))


@pytest.mark.parametrize('reverse', [False, True])
def test_moving_normal_difference(reverse):
    data = _reference_case(np.float64)
    points = data['position'][0, data['bindings'][0]]
    weights = data['weights'][0, 0]
    if reverse:
        points[0] = points[0, ::-1]
        weights[0] = weights[0, ::-1]
    gap, gradient = _thickness_gradients(points, weights)
    np.testing.assert_allclose(gap, _signed(points, weights), rtol=16 * np.finfo(float).eps)
    expected = np.empty_like(points)
    step = np.finfo(float).eps ** .2
    for index in np.ndindex(points.shape):
        shift = np.zeros_like(points)
        shift[index] = step
        values = [_signed(points + scale * shift, weights) for scale in (-2, -1, 1, 2)]
        expected[index] = np.dot(values, [1, -8, 8, -1]) / (12 * step)
    np.testing.assert_allclose(gradient, expected, rtol=0, atol=16 * step**4)


def _plane(points, weights):
    origin, second, third = points[0]
    edge, side = second - origin, third - origin
    normal = np.cross(edge, side)
    normal /= np.linalg.norm(normal)
    sample = weights[1] @ points[1]
    along, across, height = np.linalg.solve(np.column_stack((edge, side, normal)), sample - origin)
    foot = np.array([1 - along - across, along, across])
    return height, np.outer(np.concatenate((-foot, weights[1])), normal)


def _replay(data):
    dt = data['timestep']
    original = data['position'].astype(float)
    mass = data['inv_mass'].astype(float)
    moving = data['valid'] & (mass > 0)
    predicted = np.where(data['valid'][..., None], original, 0)
    predicted[moving] += dt * (data['velocity'][moving].astype(float) + dt * data['acceleration'][moving].astype(float))
    result = predicted.copy()
    multiplier = np.zeros(data['thickness'].shape)
    gap = np.zeros_like(multiplier)
    inactive = np.ones_like(gap, bool)
    for env, nodes in enumerate(result):
        for sweep in range(data['iterations'] + 1):
            snapshot = nodes.copy()
            # A pair's change is scaled by the reciprocal of the largest solved-pair count among its nodes, for the
            # multiplier and the motion alike: the plain sum over-shoots a node with several pairs, which diverges on
            # a mesh, and scaling only the motion would soften a compliant pair.
            moves = np.zeros_like(nodes)
            counts = np.zeros(len(nodes))
            rows = []
            for row, pair in enumerate(data['bindings']):
                if not data['constraint_valid'][env, row] or not data['valid'][env, pair].all():
                    continue
                height, gradient = _plane(snapshot[pair], data['weights'][env, row].astype(float))
                response = sum(mass[env, node] * (grad @ grad) for node, grad in zip(pair.flat, gradient, strict=True))
                gap[env, row] = height
                inactive[env, row] = response == 0
                if not response or sweep == data['iterations']:
                    continue
                counts[pair.flat] += 1
                rows.append((row, pair, height, gradient, response))
            for row, pair, height, gradient, response in rows:
                alpha = float(data['compliance'][env, row]) / dt**2
                error = height - float(data['thickness'][env, row])
                change = -(error + alpha * multiplier[env, row]) / (response + alpha) / counts[pair.flat].max()
                multiplier[env, row] += change
                for node, grad in zip(pair.flat, gradient, strict=True):
                    moves[node] += mass[env, node] * change * grad
            nodes += moves
    velocity = np.zeros_like(result)
    velocity[moving] = (result[moving] - original[moving]) / dt
    return predicted, result, velocity, gap, multiplier, inactive


def _reference_check(actual, expected, dtype):
    assert actual.shape == expected.shape and actual.dtype == dtype
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
    assert np.all(ratio <= 1)


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 4])
def test_shared_layers(dtype, count, iterations):
    data = _reference_case(dtype, count)
    data['iterations'] = iterations
    data['compliance'][::4, 0] = 0
    data['constraint_valid'][2::5, 1] = False
    data['valid'][3::7, 3] = False
    data['inv_mass'][4::7, :3] = 0
    data['inv_mass'][5::7, 3:] = 0
    expected = _replay(data)
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    actual = pbd_layer_thickness(**data)
    for field, target in zip(actual[:-1], expected[:-1], strict=True):
        _reference_check(field, target, dtype)
    np.testing.assert_array_equal(actual.no_response, expected[-1], strict=True)
    fixed = data['inv_mass'] == 0
    assert actual.position[fixed].tobytes() == data['position'][fixed].tobytes()
    assert not actual.velocity[fixed].any()


@pytest.mark.parametrize('compliance', [0, .125])
def test_normal_only_response(dtype, compliance):
    data = _reference_case(dtype)
    data['iterations'] = 1
    data['constraint_valid'][0, 1] = False
    data['position'][0, :4] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [.5, 0, .75]]
    data['inv_mass'].fill(0)
    data['inv_mass'][0, 1] = 2
    data['velocity'].fill(0)
    data['acceleration'].fill(0)
    data['weights'][0, 0] = [1, 0, 0]
    data['thickness'].fill(0)
    data['compliance'].fill(compliance)
    actual = pbd_layer_thickness(**data)
    change = -.75 / (.5 + 4 * compliance)
    expected = data['position'].copy()
    expected[0, 1, 2] = -change
    _reference_check(actual.position, expected, dtype)
    _reference_check(actual.velocity, 2 * (expected - data['position']), dtype)
    _reference_check(actual.multiplier, np.array([[change, 0]]), dtype)


def test_rigid_transform():
    data = _reference_case(np.float64, 7)
    expected = _replay(data)
    rotation = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3
    translation = np.array([.25, -.5, .125])
    for name in ('position', 'velocity', 'acceleration'):
        data[name] = data[name] @ rotation
    data['position'] += translation
    actual = pbd_layer_thickness(**data)
    for field, target in zip(actual[:2], expected[:2], strict=True):
        _reference_check(field, target @ rotation + translation, np.float64)
    _reference_check(actual.velocity, expected[2] @ rotation, np.float64)
    _reference_check(actual.gap, expected[3], np.float64)
    _reference_check(actual.multiplier, expected[4], np.float64)


@pytest.mark.parametrize('layer', [0, 1])
def test_winding(dtype, layer):
    data = _reference_case(dtype)
    data['bindings'][:, layer] = data['bindings'][:, layer, ::-1]
    data['weights'][:, :, layer] = data['weights'][:, :, layer, ::-1]
    data['iterations'] = 0
    gap = pbd_layer_thickness(**data).gap
    assert np.all(gap < 0) if layer == 0 else np.all(gap > 0)
    data['iterations'] = 3
    for field, target in zip(pbd_layer_thickness(**data)[:-1], _replay(data)[:-1], strict=True):
        _reference_check(field, target, dtype)


@pytest.mark.parametrize('reason', ['reference', 'other', 'fixed', 'zero_weight', 'disabled', 'padding'])
def test_no_response(dtype, reason):
    data = _reference_case(dtype)
    data['constraint_valid'][0, 1] = False
    data['velocity'].fill(0)
    data['acceleration'].fill(0)
    nodes = data['position'][0]
    if reason == 'reference':
        nodes[2] = 2 * nodes[1]
    elif reason == 'other':
        nodes[5] = nodes[4]
    elif reason in ('fixed', 'zero_weight'):
        data['inv_mass'].fill(0)
        nodes[0, 0] = -0.
        if reason == 'zero_weight':
            data['inv_mass'][0, 5] = 1
            data['weights'][0, 0, 1] = [.5, 0, .5]
    else:
        if reason == 'disabled':
            data['constraint_valid'].fill(False)
        else:
            data['valid'][0, 2] = False
            nodes[2] = np.nan
        for name in ('weights', 'thickness', 'compliance'):
            data[name].fill(np.nan)
    with np.errstate(all='raise'):
        actual = pbd_layer_thickness(**data)
    expected = np.where(data['valid'][..., None], data['position'], 0)
    assert actual.position.tobytes() == expected.tobytes()
    assert actual.no_response.all() and not actual.multiplier.any() and not actual.velocity.any()
    if reason in ('fixed', 'zero_weight'):
        _reference_check(actual.gap, _replay(data)[3], dtype)
    else:
        assert not actual.gap.any()


def test_empty(dtype):
    data = _reference_case(dtype)
    data['bindings'] = data['bindings'][:0]
    for name in ('weights', 'compliance', 'thickness', 'constraint_valid'):
        data[name] = data[name][:, :0]
    actual = pbd_layer_thickness(**data)
    for field, target in zip(actual[:-1], _replay(data)[:-1], strict=True):
        _reference_check(field, target, dtype)
    assert actual.no_response.shape == (1, 0)


@pytest.mark.parametrize('name,value', [('weights', .2), ('weights', np.nan), ('thickness', -1),
                                        ('compliance', np.inf), ('bindings', 7), ('inv_mass', np.inf)])
def test_invalid_data(name, value):
    data = _reference_case(np.float32)
    data[name].flat[0] = value
    with pytest.raises(ValueError):
        pbd_layer_thickness(**data)


def _kernel_case(nenv, iterations, scenario):
    rng = np.random.default_rng(421 + nenv)
    points = np.array([[0, 0, 0], [1, 0, .25], [0, 1, -.125], [.3, -.2, .7], [1.2, .1, .6],
                       [.1, .9, .9], [1, 1, .1], [1.3, 1, .8]], np.float32)
    bindings = np.array([[[0, 1, 2], [3, 4, 5]], [[2, 1, 6], [5, 4, 7]]])
    position = points + rng.uniform(-.04, .04, (nenv, 8, 3)).astype(np.float32)
    velocity = rng.uniform(-.1, .1, position.shape).astype(np.float32)
    acceleration = rng.uniform(-.15, .15, position.shape).astype(np.float32)
    mass = rng.uniform(.3, 2, (nenv, 8)).astype(np.float32)
    valid = np.ones(mass.shape, bool)
    enabled = np.ones((nenv, 2), bool)
    weights = rng.uniform(.1, 1, (nenv, 2, 2, 3)).astype(np.float32)
    weights /= weights.sum(axis=-1, keepdims=True)
    target = rng.uniform(.2, .55, enabled.shape).astype(np.float32)
    compliance = rng.uniform(.001, .025, enabled.shape).astype(np.float32)
    compliance[:, 0] = 0
    if scenario == 'fixed':
        mass[::3, [0, 1, 2, 6]] = 0
        mass[1::3, [3, 4, 5, 7]] = 0
        mass[2::3] = 0
        position[::3, 0, 0] = -0.
    elif scenario == 'collapsed':
        for rows, first, second in ((slice(None, None, 2), 0, 1), (slice(1, None, 2), 7, 4)):
            position[rows, first] = position[rows, second]
            mass[rows, [first, second]] = 0
    elif scenario == 'masked':
        enabled[::2, 0] = False
        valid[1::2, 7] = False
        position[~valid] = np.nan
        mass[~valid] = np.nan
        weights[~enabled] = np.nan
        compliance[~enabled] = np.nan
        target[~enabled] = np.nan
    elif scenario == 'reversed':
        bindings[:, 0] = bindings[:, 0, ::-1]
    elif scenario == 'zero_weight':
        enabled[:, 1] = False
        mass.fill(0)
        mass[:, 5] = 1
        weights[:, 0, 1] = [.25, .75, 0]
        velocity.fill(0)
        acceleration.fill(0)
    return dict(timestep=np.float32(.25), position=position, velocity=velocity, acceleration=acceleration,
                inv_mass=mass, weights=weights, thickness=target, compliance=compliance, bindings=bindings,
                valid=valid, constraint_valid=enabled, iterations=iterations)


def _kernel_check(data, actual):
    expected = reference(**data)
    fixed = ~(data['valid'] & (data['inv_mass'] > 0))
    for name, result, wanted in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == wanted.shape and result.dtype == wanted.dtype
        if name == 'no_response':
            np.testing.assert_array_equal(result, wanted)
            continue
        if wanted.ndim == 3:
            exact = fixed | expected.no_response.all(axis=1)[:, None]
        else:
            exact = expected.no_response & (wanted == 0)
        np.testing.assert_array_equal(result[exact].view(np.uint32), wanted[exact].view(np.uint32))
        if not wanted.size:
            continue
        error = np.abs(result.astype(np.float64) - wanted)
        bound = 16 * np.finfo(np.float32).eps * (np.abs(wanted.astype(np.float64)) + 1)
        ratio = error / bound
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, result[worst], wanted[worst])


CASES = [(1, 'tilted'), (7, 'fixed'), (7, 'collapsed'), (7, 'masked'), (7, 'reversed'), (129, 'shared'),
         (1, 'zero_weight')]


@pytest.mark.simulator
def test_nki_empty():
    from neuron_sim.pbd.shape.pbd_layer_thickness import kernel

    data = _kernel_case(7, 2, 'empty')
    data['bindings'] = data['bindings'][:0]
    for name in ('weights', 'thickness', 'compliance', 'constraint_valid'):
        data[name] = data[name][:, :0]
    _kernel_check(data, kernel.pbd_layer_thickness(**data))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,scenario', CASES)
def test_nki(nenv, scenario):
    from neuron_sim.pbd.shape.pbd_layer_thickness import kernel

    for iterations in range(3):
        data = _kernel_case(nenv, iterations, scenario)
        _kernel_check(data, kernel.pbd_layer_thickness(**data))


@pytest.mark.compiled
@pytest.mark.parametrize('nenv,scenario', CASES)
def test_trn2(nenv, scenario, tmp_path, monkeypatch):
    from neuron_sim.pbd.shape.pbd_layer_thickness import kernel

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    tools = compiled.namespace()
    for iterations in range(3):
        data = _kernel_case(nenv, iterations, scenario)
        model = kernel.Model(data['position'].shape[1], data['bindings'], iterations)
        program = kernel.build(model, G=(nenv + 127) // 128)
        host = SimpleNamespace(nenv=nenv, **data)
        host.timestep = np.broadcast_to(data['timestep'], (nenv, 3))
        args, = program.batches(host)
        folder = tmp_path / str(iterations)
        folder.mkdir()
        neff, outputs = tools['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert neff and Path(neff).stat().st_size
        assert outputs[-1].dtype == np.int32 and np.isin(outputs[-1], [0, 1]).all()
        values = [tile.reshape(-1, *tile.shape[2:])[:nenv] for tile in outputs]
        _kernel_check(data, kernel.LayerThickness(*values[:3], values[3][..., 0], values[4][..., 0],
                                                  values[5][..., 0].astype(bool)))
