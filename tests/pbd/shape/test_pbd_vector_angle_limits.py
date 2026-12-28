"""Exercise the resident angle solver on both NKI and compiled trn2 programs.

Independent cosine derivatives, finite differences and scalar XPBD replay.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_vector_angle_limits.reference import pbd_vector_angle_limits as reference
from neuron_sim.pbd.shape.pbd_vector_angle_limits.reference import _angle_gradients, pbd_vector_angle_limits
from tests.support import compiled


def _inputs(case):
    if case in ('load', 'switch', 'release'):
        data = _case(np.float32, [(0, 1, 2, 3)] * 2)
        data['position'][0, :4] = [[0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 1]]
        data['inv_mass'][0, :4] = [0, 0, 0, 1]
        data['lower'][:] = [np.pi / 2 + .1, np.pi / 2 + .6]
        # Both rows move node 3 and their changes are halved, so the angle opens by about half their pushes, .35,
        # in round 1.
        data['upper'][:] = [np.pi / 2 + (.85 if case == 'release' else .2), np.pi]
        data['compliance'][:] = 0
        data['iterations'] = 1 if case == 'load' else 2
        return data
    if case == 'singular':
        data = _case(np.float32, count=7)
        points = data['position']
        points[:, :4] = [[0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 1]]
        points[0, 1] = points[0, 0]
        points[1, 3] = points[1, 2]
        points[2:4, 3] = [[1, 0, 1], [-1, 0, 1]]
        data['inv_mass'][4] = 0
        data['velocity'][4] = 3
        data['valid'][5, 3] = False
        points[5, 3] = np.nan
        data['constraint_valid'][6] = False
        data['lower'][5:] = data['compliance'][5:] = np.nan
        return data
    count = 129 if case == 'tail' else 7
    rows = [(0, 1, 2, 3), (0, 1, 0, 4), (2, 4, 3, 1), (3, 2, 4, 2)]
    data = _case(np.float32, rows, count)
    data['iterations'] = {'predict': 0, 'shared': 1, 'history': 4, 'tail': 2}[case]
    rng = np.random.default_rng(152)
    for name in ('velocity', 'acceleration'):
        data[name][:] = rng.uniform(-.25, .25, data[name].shape)
    data['position'][:, 1, 2] += rng.uniform(-.2, .2, count)
    data['inv_mass'][:, 2] = rng.uniform(.25, 2, count)
    data['inv_mass'][::3, 0] = 0
    data['position'][::3, 0, 0] = -0.
    data['lower'][:, 1:] = [0, 0, 1.8]
    data['upper'][:, 1:] = [1.2, .95, 2.5]
    data['lower'][1::2, 0] = 0
    data['upper'][1::2, 0] = .8
    data['compliance'][:] = [.125, .25, .5, .125]
    data['constraint_valid'][2::5, 0] = False
    data['valid'][1::4, 4] = False
    return data


def _compiled(data, folder):
    from neuron_sim.pbd.shape.pbd_vector_angle_limits import kernel
    from neuron_sim.runtime.conv import CAPACITY

    compile_trn2 = compiled.namespace()['compile_trn2']
    count, particles = data['valid'].shape
    program = kernel.build(data['endpoints'], particles, data['iterations'])
    assert program.sbuf_peak <= CAPACITY
    inputs = SimpleNamespace(nenv=count, **data)
    inputs.timestep = np.broadcast_to(data['timestep'], (count, 3))
    batches = []
    for index, args in enumerate(program.batches(inputs)):
        target = folder / str(index)
        target.mkdir()
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(target), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert outputs[-1].dtype == np.int32 and np.isin(outputs[-1], [0, 1]).all()
        batches.append(outputs)
    arrays = [np.concatenate(parts)[:count, 0] for parts in zip(*batches, strict=True)]
    return kernel.VectorAngleLimits(*arrays[:3], *(field[..., 0] for field in arrays[3:6]),
                                    arrays[6][..., 0].astype(bool))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('backend', ['nki', 'trn2'])
@pytest.mark.parametrize('case', ['predict', 'load', 'switch', 'release', 'shared', 'history', 'singular', 'tail'])
def test_projection(case, backend, tmp_path):
    from neuron_sim.pbd.shape.pbd_vector_angle_limits import kernel

    data = _inputs(case)
    expected = reference(**data)
    actual = kernel.pbd_vector_angle_limits(**data) if backend == 'nki' else _compiled(data, tmp_path)
    assert actual._fields == expected._fields
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.dtype == want.dtype and got.shape == want.shape
        if name == 'solvable':
            np.testing.assert_array_equal(got, want)
        else:
            error = abs(got.astype(float) - want)
            ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(want.astype(float))))
            assert ratio.max() <= 1, (name, ratio.max())
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for got, want in zip(actual[:3], expected[:3], strict=True):
        np.testing.assert_array_equal(got[fixed].view(np.uint32), want[fixed].view(np.uint32))
    if case == 'singular':
        assert not actual.solvable.any()
        np.testing.assert_array_equal(actual.position.view(np.uint32), actual.predicted_position.view(np.uint32))
        np.testing.assert_array_equal(actual.multiplier.view(np.uint32), 0)
    if case in ('load', 'switch', 'release'):
        assert np.sign(actual.multiplier[0, 0]) == {'load': 1, 'switch': -1, 'release': 0}[case]


@pytest.mark.simulator
def test_nki_empty_constraints():
    from neuron_sim.pbd.shape.pbd_vector_angle_limits import kernel

    data = _case(np.float32, [], 7)
    data['velocity'][:, 1, 0] = .25
    data['acceleration'][:, 3, 2] = -.5
    actual = kernel.pbd_vector_angle_limits(**data)
    for got, want in zip(actual, reference(**data), strict=True):
        np.testing.assert_array_equal(got, want, strict=True)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _check(actual, expected, difference=False):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    unit = np.finfo(actual.dtype).eps
    if difference and actual.dtype == np.float64:
        unit = unit**0.8
    ratio = abs(actual.astype(float) - expected) / (16 * unit * (1 + abs(expected)))
    assert ratio.max(initial=0) <= 1, ratio.max()


def _case(dtype, rows=((0, 1, 2, 3),), count=1):
    base = np.array([[0, 0, 0], [2, .25, -.5], [-.5, .5, .25], [.25, 2, 1], [1, -.5, 2]], dtype)
    position = np.tile(base, (count, 1, 1))
    shape = (count, len(rows))
    return dict(timestep=dtype(.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.tile(np.array([1, .5, 2, 1, .75], dtype), (count, 1)),
                endpoints=np.array(rows, np.int32).reshape(-1, 4), valid=np.ones(position.shape[:2], bool),
                lower=np.full(shape, 1.5, dtype), upper=np.full(shape, 2.2, dtype),
                compliance=np.full(shape, .125, dtype), constraint_valid=np.ones(shape, bool), iterations=1)


def _measure(points):
    first = points[1] - points[0]
    second = points[3] - points[2]
    lengths = np.linalg.norm(first), np.linalg.norm(second)
    left, right = first / lengths[0], second / lengths[1]
    cosine = left @ right
    angle = math.acos(cosine)
    grad_first = (cosine * left - right) / (lengths[0] * math.sin(angle))
    grad_second = (cosine * right - left) / (lengths[1] * math.sin(angle))
    return angle, (-grad_first, grad_first, -grad_second, grad_second)


@pytest.mark.parametrize('order', [[0, 1, 2, 3], [2, 3, 0, 1], [1, 0, 2, 3], [0, 1, 0, 4]])
def test_four_derivatives(dtype, order):
    points = _case(dtype)['position'][0, order]
    angle, gradient = _angle_gradients(points)
    assert angle.dtype == gradient.dtype == dtype
    base = points.astype(float)
    _check(angle, _measure(base)[0])
    step = np.finfo(float).eps**.2
    derivative = np.empty_like(base)
    for index in np.ndindex(base.shape):
        delta = np.zeros_like(base)
        delta[index] = step
        samples = [_measure(base + offset * delta)[0] for offset in (-2, -1, 1, 2)]
        derivative[index] = (samples[0] - samples[3] + 8 * (samples[2] - samples[1])) / (12 * step)
    _check(gradient, derivative, difference=True)


def _reference(position, velocity, acceleration, timestep, inv_mass, valid, endpoints, lower, upper,
               compliance, constraint_valid, iterations):
    dt = float(timestep)
    start = position.astype(float)
    dynamic = valid & (inv_mass > 0)
    predicted = np.where(valid[..., None], start, 0)
    predicted[dynamic] += dt * (velocity[dynamic].astype(float) + dt * acceleration[dynamic].astype(float))
    final = predicted.copy()
    multiplier, angle, violation = np.zeros((3, *lower.shape))
    solvable = np.zeros_like(constraint_valid)
    for env, current in enumerate(final):
        mass = inv_mass[env].astype(float)
        for iteration in range(iterations + 1):
            before = current.copy()
            # A row's change toward each bound is scaled by the reciprocal of the largest count, among its
            # particles, of rows with a response, binding or not (a second-pair slot repeating a first-pair particle
            # is not counted again), before the sign clamp: the plain sum over-shoots a particle with several rows,
            # which diverges on a mesh, and scaling only the motion would soften a compliant row.
            moves = np.zeros_like(current)
            counts = np.zeros(len(current))
            rows = []
            for row, nodes in enumerate(endpoints):
                key = env, row
                if not constraint_valid[key] or not valid[env, nodes].all():
                    continue
                value, partials = _measure(before[nodes])
                low, high = float(lower[key]), float(upper[key])
                angle[key] = value
                violation[key] = min(0, value - low) + max(0, value - high)
                gradient = np.zeros_like(current)
                for node, partial in zip(nodes, partials, strict=True):
                    gradient[node] += partial
                response = sum(weight * (grad @ grad) for weight, grad in zip(mass, gradient, strict=True))
                solvable[key] = response > 0
                if iteration == iterations or not response:
                    continue
                for slot, node in enumerate(nodes):
                    counts[node] += slot < 2 or node not in nodes[:2]
                rows.append((key, nodes, value, low, high, gradient, response))
            for key, nodes, value, low, high, gradient, response in rows:
                scale = 1 / counts[nodes].max()
                alpha = float(compliance[key]) / dt**2
                old = multiplier[key]
                lower_trial = old + scale * (low - value - alpha * old) / (response + alpha)
                upper_trial = old + scale * (high - value - alpha * old) / (response + alpha)
                multiplier[key] = max(0, lower_trial) + min(0, upper_trial)
                moves += (multiplier[key] - old) * mass[:, None] * gradient
            current += moves
    recovered = np.zeros_like(final)
    recovered[dynamic] = (final[dynamic] - start[dynamic]) / dt
    return predicted, final, recovered, multiplier, angle, violation, solvable


def _run(data):
    snapshots = {key: field.tobytes() for key, field in data.items() if isinstance(field, np.ndarray)}
    with np.errstate(all='raise'):
        result = pbd_vector_angle_limits(**data)
    for key, before in snapshots.items():
        assert data[key].tobytes() == before
    reference = _reference(**data)
    for field, expected in zip(result[:-1], reference[:-1], strict=True):
        assert field.dtype == data['position'].dtype
        _check(field, expected)
    assert result.solvable.dtype == bool
    np.testing.assert_array_equal(result.solvable, reference[-1])
    fixed = data['valid'] & (data['inv_mass'] == 0)
    for field in (result.position, result.predicted_position):
        assert field[fixed].tobytes() == data['position'][fixed].tobytes()
        np.testing.assert_array_equal(field[~data['valid']], 0)
    np.testing.assert_array_equal(result.velocity[fixed | ~data['valid']], 0)
    return result


@pytest.mark.parametrize('row', [(0, 1, 2, 3), (2, 3, 0, 1), (0, 1, 0, 3), (0, 1, 3, 0),
                                 (0, 1, 1, 3), (0, 1, 3, 1)])
@pytest.mark.parametrize('side', [-1, 1])
def test_weighted_projection(dtype, row, side):
    data = _case(dtype, [row])
    data['lower'][:] = 2.65 if side > 0 else 0
    data['upper'][:] = np.pi if side > 0 else .25
    data['iterations'] = 3
    result = _run(data)
    assert side * result.multiplier.item() > 0
    assert side * result.violation.item() < 0


@pytest.mark.parametrize('rounds', [0, 1, 4])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_network(dtype, count, rounds):
    data = _case(dtype, [(0, 1, 2, 3), (0, 1, 0, 4), (2, 4, 3, 1)], count)
    rng = np.random.default_rng(52)
    data['iterations'] = rounds
    data['lower'][:, 1:] = 0
    data['upper'][:, 1:] = [1.2, .95]
    data['compliance'][:] = [.125, .25, .5]
    data['velocity'][:] = rng.uniform(-.2, .2, data['velocity'].shape)
    data['acceleration'][:] = rng.uniform(-.3, .3, data['acceleration'].shape)
    data['inv_mass'][::3, 0] = 0
    data['position'][::3, 0, 0] = -0.
    data['valid'][1::5, 4] = False
    data['constraint_valid'][2::4, 0] = False
    data['lower'][2::4, 0] = np.nan
    _run(data)


def test_single_mobile_tip_and_next_step(dtype):
    data = _case(dtype)
    data['position'][0, :4] = [[0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 2, 1]]
    data['inv_mass'][0, :4] = [0, 0, 0, 2]
    data['lower'][:] = 2
    first = _run(data)
    impulse = 2 - math.pi / 2
    _check(first.multiplier, [[impulse]])
    _check(first.position[0, 3], [-impulse, 2, 1])
    _check(first.velocity[0, 3], [-2 * impulse, 0, 0])
    data.update(position=first.position, velocity=first.velocity)
    data['lower'][:] = 0
    data['upper'][:] = np.pi
    second = _run(data)
    np.testing.assert_array_equal(second.multiplier, 0)
    np.testing.assert_array_equal(second.position, second.predicted_position)


@pytest.mark.parametrize('switch', [False, True])
def test_release_or_switch(dtype, switch):
    data = _case(dtype, [(0, 1, 2, 3)] * 2)
    data['position'][0, :4] = [[0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 1]]
    data['inv_mass'][0, :4] = [0, 0, 0, 1]
    data['compliance'][:] = 0
    data['lower'][:] = [np.pi / 2 + .1, np.pi / 2 + .6]
    # Node 3 carries both rows, so their changes are halved and round 1 opens the angle by about half their pushes,
    # .35: past an upper limit of .2 (the first multiplier switches sign) and inside one of .85 (the halved release
    # still exceeds the halved multiplier, so it is released).
    data['upper'][:] = [np.pi / 2 + (.2 if switch else .85), np.pi]
    first = _run(data)
    assert first.multiplier[0, 0] > 0
    data['iterations'] = 2
    second = _run(data)
    if switch:
        assert second.multiplier[0, 0] < 0
    else:
        assert second.multiplier[0, 0] == 0


@pytest.mark.parametrize('mode', ['zero_first', 'zero_second', 'parallel', 'opposite', 'fixed', 'padding',
                                  'disabled', 'inside', 'boundary', 'empty'])
def test_no_motion(dtype, mode):
    data = _case(dtype, [] if mode == 'empty' else [(0, 1, 2, 3)])
    data['iterations'] = 3
    points = data['position'][0]
    points[:4] = [[0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 1]]
    data['lower'][:] = 1.8
    expected = np.pi / 2
    if mode == 'zero_first':
        points[1] = points[0]
        expected = 0
    elif mode == 'zero_second':
        data['endpoints'][0, 3] = 2
        expected = 0
    elif mode in ('parallel', 'opposite'):
        points[3] = [1 if mode == 'parallel' else -1, 0, 1]
        expected = 0 if mode == 'parallel' else np.pi
    elif mode == 'fixed':
        data['inv_mass'][:] = 0
        data['velocity'][:] = 2
    elif mode in ('disabled', 'padding'):
        data['constraint_valid'][:] = mode != 'disabled'
        data['valid'][0, 3] = mode != 'padding'
        data['compliance'][:] = np.nan
        expected = 0
    elif mode in ('inside', 'boundary'):
        data['lower'][:] = 1 if mode == 'inside' else np.pi / 2
    with np.errstate(all='raise'):
        result = pbd_vector_angle_limits(**data)
    start = np.where(data['valid'][..., None], data['position'], 0)
    assert result.position.tobytes() == result.predicted_position.tobytes() == start.tobytes()
    for field in (result.multiplier, result.velocity):
        assert field.tobytes() == np.zeros_like(field).tobytes()
    np.testing.assert_array_equal(result.solvable, mode in ('inside', 'boundary'))
    np.testing.assert_array_equal(result.angle, dtype(expected))
    error = result.angle - np.clip(result.angle, data['lower'], data['upper'])
    np.testing.assert_array_equal(result.violation, 0 if mode in ('disabled', 'padding') else error)


@pytest.mark.parametrize('field,value', [('iterations', -1), ('iterations', True), ('timestep', 0),
                                         ('timestep', np.nan), ('lower', -1), ('upper', 1), ('upper', 3.2),
                                         ('compliance', -1), ('compliance', np.inf), ('endpoints', 5)])
def test_invalid_inputs(field, value):
    data = _case(np.float64)
    if field in ('iterations', 'timestep'):
        data[field] = value
    else:
        data[field][:] = value
    with pytest.raises(ValueError):
        pbd_vector_angle_limits(**data)
