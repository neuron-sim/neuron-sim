"""Independent affine yarn geometry, angle differences and scalar XPBD replay.

The kernel cases check runtime weave frames on both NKI and compiler-side trn2 simulation.
"""

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.material.pbd_surface_fiber.reference import _fiber_coefficients
from neuron_sim.pbd.material.pbd_weave_lock.reference import _weave_gradients, pbd_weave_lock
from neuron_sim.pbd.material.pbd_weave_lock.reference import WeaveLockStep
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_check(actual, expected):
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected))
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound, initial=0)
    assert ratio <= 1


def _geometry(points, chart, yarns):
    basis = np.column_stack((chart, np.ones(3)))
    rows = np.linalg.solve(basis.T, np.column_stack((yarns, np.zeros(2))).T).T
    first, second = rows @ points
    product = np.linalg.norm(first) * np.linalg.norm(second)
    cosine = (first @ second) / product
    angle = np.arccos(cosine)
    left = second / product - first * cosine / (first @ first)
    right = first / product - second * cosine / (second @ second)
    return angle, -(rows.T @ np.stack((left, right))) / np.sin(angle)


@pytest.mark.parametrize('order', [[0, 1, 2], [1, 2, 0], [2, 1, 0]])
@pytest.mark.parametrize('pair', [[[3, 1], [-1, 2]], [[-3, -1], [-1, 2]], [[1, 2], [4, -3]]])
def test_bias_gradient(order, pair):
    chart = np.array([[1., -1], [3, 0], [0, 2]])[order]
    points = np.array([[0., 0, 0], [1.25, .25, .5], [.5, 1, -.25]])[order]
    yarns = np.array(pair, float)
    angle, gradient = _weave_gradients(points, _fiber_coefficients(chart, yarns))
    reference_check(angle, _geometry(points, chart, yarns)[0])
    step = np.finfo(float).eps ** .2
    difference = np.empty_like(points)
    for index in np.ndindex(points.shape):
        offset = np.zeros_like(points)
        offset[index] = step
        samples = [_geometry(points + factor * offset, chart, yarns)[0] for factor in (-2, -1, 1, 2)]
        difference[index] = (samples[0] - samples[3] + 8 * (samples[2] - samples[1])) / (12 * step)
    np.testing.assert_allclose(gradient, difference, atol=16 * np.finfo(float).eps ** .8, rtol=0)


def _case(dtype, count=1, faces=2):
    triangles = np.array([[0, 1, 2], [3, 2, 1]], np.int32)[:faces]
    chart = np.array([[1, -1], [3, 0], [0, 2], [2, 3]], dtype)
    points = np.array([[0, 0, 0], [1.25, .25, .5], [.5, 1, -.25], [1.5, 1, .25]], dtype)
    position = np.tile(points, (count, 1, 1))
    shape = (count, faces)
    return dict(timestep=.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=np.tile(np.array([0, 1, .5, 2], dtype), (count, 1)), valid=np.ones((count, 4), bool),
                triangles=triangles, material=np.tile(chart[triangles], (count, 1, 1, 1)),
                directions=np.tile(np.array([[3, 1], [-1, 2]], dtype), (*shape, 1, 1)),
                lower=np.full(shape, 1.5, dtype), upper=np.full(shape, 1.625, dtype),
                compliance=np.tile(np.array([.125, .375], dtype), (*shape, 1)),
                constraint_valid=np.ones(shape, bool), iterations=1)


def _run(data):
    before = {key: value.tobytes() for key, value in data.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = pbd_weave_lock(**data)
    for key, content in before.items():
        assert data[key].tobytes() == content
    for field, key in zip(result, ('position', 'position', 'position', 'compliance', 'lower'), strict=True):
        assert field.shape == data[key].shape and field.dtype == data['position'].dtype
        assert np.isfinite(field).all()
    assert np.all(result.multiplier >= 0) and not np.any((result.multiplier > 0).all(axis=-1))
    stationary = ~data['valid'] | (data['inv_mass'] == 0)
    original = np.where(data['valid'][..., None], data['position'], 0)
    for field in (result.position, result.predicted_position):
        assert field[stationary].tobytes() == original[stationary].tobytes()
    assert result.velocity[stationary].tobytes() == np.zeros_like(original[stationary]).tobytes()
    return result


def _replay(timestep, position, velocity, acceleration, inv_mass, material, directions,
            lower, upper, compliance, triangles, valid, constraint_valid, iterations):
    original = position.astype(float)
    dynamic = valid & (inv_mass > 0)
    predicted = np.where(valid[..., None], original, 0)
    predicted[dynamic] += timestep * (velocity[dynamic].astype(float) + timestep * acceleration[dynamic].astype(float))
    projected = predicted.copy()
    loads = np.zeros(compliance.shape)
    angles = np.zeros(lower.shape)
    for env in range(len(position)):
        for iteration in range(iterations + 1):
            # A face's net load (lower minus upper) moves toward its one-sided solve by the reciprocal of the
            # largest count of faces with a response (bound or not) among its nodes, then splits back into its sides,
            # and the nodes move by that same change: the plain sum over-shoots a node with several faces, which
            # diverges on a mesh, and scaling the move alone would soften a compliant face.
            snapshot = projected[env].copy()
            total = np.zeros_like(snapshot)
            counts = np.zeros(len(snapshot))
            rows = []
            for face, nodes in enumerate(triangles):
                key = env, face
                if not constraint_valid[key] or not valid[env, nodes].all():
                    continue
                angle, gradient = _geometry(snapshot[nodes], material[key], directions[key])
                angles[key] = angle
                if iteration == iterations:
                    continue
                weighted = inv_mass[env, nodes, None].astype(float) * gradient
                response = np.sum(weighted * gradient)
                if not response:
                    continue
                counts[nodes] += 1
                rows.append((key, nodes, angle, weighted, response))
            for key, nodes, angle, weighted, response in rows:
                previous = loads[key][0] - loads[key][1]
                target = np.zeros(2)
                for side, sign, limit in ((0, 1, lower[key]), (1, -1, upper[key])):
                    alpha = float(compliance[key][side]) / timestep**2
                    increment = (limit - angle - alpha * previous) / (response + alpha)
                    if sign * (previous + increment) > 0:
                        target[side] = sign * (previous + increment)
                        break
                change = (target[0] - target[1] - previous) / counts[nodes].max()
                net = previous + change
                loads[key] = max(net, 0), max(-net, 0)
                np.add.at(total, nodes, weighted * change)
            projected[env] += total
    recovered = np.zeros_like(projected)
    recovered[dynamic] = (projected[dynamic] - original[dynamic]) / timestep
    return predicted, projected, recovered, loads, angles


def _compare(data):
    result = _run(data)
    for actual, expected in zip(result, _replay(**data), strict=True):
        reference_check(actual, expected)
    return result


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 5])
def test_shared_edge(dtype, count, iterations):
    data = _case(dtype, count)
    data['iterations'] = iterations
    data['velocity'][:, 1, 2] = np.linspace(-.125, .125, count, dtype=dtype)
    data['acceleration'][:, :, 1] = -.125
    data['directions'][1::3, :, 1] *= -2
    data['constraint_valid'][2::5, 0] = False
    data['valid'][3::7, 3] = False
    data['inv_mass'][4::6, 0] = .75
    result = _compare(data)
    if iterations == 1:
        assert result.multiplier[0, 0, 0] > 0 and result.multiplier[0, 1, 1] > 0
    if not iterations:
        assert result.predicted_position.tobytes() == result.position.tobytes()
        assert not result.multiplier.any()


@pytest.mark.parametrize('bounds', [(1.75, 2), (1, 1.25), (np.pi / 2, 2), (1, np.pi / 2)])
def test_right_angle(dtype, bounds):
    data = _case(dtype, faces=1)
    data['material'][:] = [[0, 0], [1, 0], [0, 1]]
    data['directions'][:] = [[2, 0], [0, 3]]
    data['position'][0, :3] = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    data['lower'][:], data['upper'][:] = bounds
    result = _run(data)
    lower = max(bounds[0] - np.pi / 2, 0) / (1.5 + .5)
    upper = max(np.pi / 2 - bounds[1], 0) / (1.5 + 1.5)
    motion = np.zeros_like(data['position'], dtype=float)
    motion[0, 1, 1] = upper - lower
    motion[0, 2, 0] = (upper - lower) / 2
    reference_check(result.multiplier, np.array([lower, upper]))
    reference_check(result.position, data['position'] + motion)
    reference_check(result.velocity, 2 * motion)
    if lower == upper == 0:
        assert not result.multiplier.any()
        assert result.position.tobytes() == data['position'].tobytes()


@pytest.mark.parametrize('side', [0, 1])
@pytest.mark.parametrize('switch', [False, True])
def test_same_side_release(dtype, side, switch):
    data = _case(dtype)
    data['triangles'][:] = [0, 1, 2]
    data['material'][:] = [[0, 0], [1, 0], [0, 1]]
    data['directions'][:] = np.eye(2)
    data['position'][0, :3] = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    data['inv_mass'][:] = [0, 0, 1, 0]
    data['compliance'][:] = 0
    data['lower'][:] = [1.625, 2.0]
    data['upper'][:] = [1.75 if switch else 2.5, 2.5]
    if side:
        data['lower'], data['upper'] = np.pi - data['upper'], np.pi - data['lower']
    first = _compare(data)
    assert (first.multiplier[0, :, side] > 0).all()
    data['iterations'] = 2
    second = _compare(data)
    # Both faces share node 2, so each face's change is halved. In round two face 1 has pushed the angle past face
    # 0's lower bound: without the switch face 0's solve is zero and its load halves (exactly) toward release; with it
    # the angle is beyond face 0's upper bound, whose solve outweighs the half-released load, so the net load changes
    # sign and only the other side stays positive.
    if switch:
        assert second.multiplier[0, 0, side] == 0 and second.multiplier[0, 0, 1 - side] > 0
    else:
        assert second.multiplier[0, 0, side] == first.multiplier[0, 0, side] / 2
        assert second.multiplier[0, 0, 1 - side] == 0


@pytest.mark.parametrize('mode', ['inside', 'empty', 'disabled', 'padding', 'fixed', 'singular_uv',
                                  'collapsed', 'collinear', 'parallel', 'zero_yarn'])
def test_no_response(dtype, mode):
    data = _case(dtype, faces=int(mode != 'empty'))
    data['iterations'] = 3
    if mode == 'inside':
        data['lower'][:] = 1
    elif mode == 'disabled':
        data['constraint_valid'][:] = False
        for key in ('material', 'directions', 'lower', 'upper', 'compliance'):
            data[key][:] = np.nan
    elif mode == 'padding':
        data['valid'][:, 1] = False
        data['position'][:, 1] = np.nan
    elif mode == 'fixed':
        data['inv_mass'][:] = 0
    elif mode == 'singular_uv':
        data['material'][:, :, 1] = data['material'][:, :, 2]
    elif mode == 'collapsed':
        data['position'][:] = 0
    elif mode == 'collinear':
        data['position'][:, 2] = 2 * data['position'][:, 1]
    elif mode == 'parallel':
        data['directions'][:, :, 0] = -2 * data['directions'][:, :, 1]
    elif mode == 'zero_yarn':
        data['directions'][:, :, 1] = 0
    result = _run(data)
    original = np.where(data['valid'][..., None], data['position'], 0)
    assert result.position.tobytes() == original.tobytes()
    assert not result.velocity.any() and not result.multiplier.any()
    if mode in ('inside', 'fixed'):
        reference_check(result.angle, _replay(**data)[-1])
    else:
        assert not result.angle.any()


@pytest.mark.parametrize('key,value', [('timestep', 0), ('iterations', -1), ('iterations', True), ('upper', 4),
                                       ('lower', 2), ('triangles', -1), ('compliance', -.1), ('directions', np.nan)])
def test_invalid_input(key, value):
    data = _case(np.float64)
    if isinstance(data[key], np.ndarray):
        data[key][:] = value
    else:
        data[key] = value
    with pytest.raises(ValueError):
        pbd_weave_lock(**data)


def _frame(count=1):
    points = np.array([[-0., 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, .25]], np.float32)
    position = np.tile(points, (count, 1, 1))
    shape = (count, 2)
    return dict(timestep=np.float32(.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.tile(np.array([0, 1, .5, 2], np.float32), (count, 1)),
                material=np.tile(points[:3, :2], (*shape, 1, 1)),
                directions=np.tile(np.eye(2, dtype=np.float32), (*shape, 1, 1)),
                lower=np.tile(np.array([1.75, 1.], np.float32), (count, 1)),
                upper=np.tile(np.array([2., 1.25], np.float32), (count, 1)),
                compliance=np.tile(np.array([.125, .375], np.float32), (*shape, 1)),
                triangles=np.array([[0, 1, 2], [3, 2, 1]], np.int32),
                valid=np.ones((count, 4), bool), constraint_valid=np.ones(shape, bool))


def kernel_check(data, iterations, result):
    reference = pbd_weave_lock(**data, iterations=iterations)
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for name, actual, expected in zip(WeaveLockStep._fields, result, reference, strict=True):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
        assert np.isfinite(actual).all(), name
        error = np.abs(actual.astype(float) - expected)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(expected.astype(float)))
        ratio = error / bound
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        exact = fixed if name in ('predicted_position', 'position', 'velocity') else expected == 0
        assert actual[exact].tobytes() == expected[exact].tobytes(), name
    assert (result.multiplier >= 0).all() and not np.all(result.multiplier > 0, axis=-1).any()
    unchanged = (reference.position == reference.predicted_position).all(axis=-1)
    assert result.position[unchanged].tobytes() == reference.position[unchanged].tobytes()


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from nki import _config
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.pbd.material.pbd_weave_lock.kernel import BINDING, WeaveModel, build

    compiled = request.param == 'trn2'
    if compiled:
        compile_trn2 = compiled_support.namespace()['compile_trn2']

    @lru_cache(None)
    def kernel_for(model):
        kernel = build(model)
        assert kernel.reads == BINDING.reads and kernel.writes == WeaveLockStep._fields
        assert 0 < kernel.sbuf_peak <= CAPACITY
        return kernel

    def launch(data, iterations=2):
        count, particles = data['valid'].shape
        faces = len(data['triangles'])
        kernel = kernel_for(WeaveModel(particles, faces, iterations))
        inputs = dict(data, nenv=count, timestep=np.full((count, 3), data['timestep'], np.float32),
                      triangles=np.broadcast_to(data['triangles'], (count, faces, 3)))
        batches = []
        for args in kernel.batches(SimpleNamespace(**inputs)):
            if compiled:
                folder = tmp_path_factory.mktemp('weave')
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
                assert neff and Path(neff).stat().st_size > 0
                assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
                stats = resources(folder)
                assert 0 < stats['sbuf_bytes_per_partition'] <= CAPACITY
                unused = set() if iterations else {'lower', 'upper', 'compliance'}
                assert stats['instructions']['DMA'] == len(set(kernel.reads) - unused) + len(kernel.writes)
            else:
                outputs = kernel.simulate_batch(*args)
            assert [tile.shape for tile in outputs] == [(128, 1, particles, 3)] * 3 + [
                (128, 1, faces, 2), (128, 1, faces, 1)]
            batches.append(outputs)
        assert len(batches) == (count + 127) // 128
        fields = [np.concatenate(parts)[:count, 0] for parts in zip(*batches, strict=True)]
        result = WeaveLockStep(*fields[:4], fields[4][..., 0])
        kernel_check(data, iterations, result)
        return result

    return launch


def test_opposite_bounds(run):
    data = _frame()
    result = run(data, 1)
    assert result.multiplier[0, 0, 0] > 0 and result.multiplier[0, 1, 1] > 0


@pytest.mark.parametrize('side', [0, 1])
def test_release_and_switch(run, side):
    data = _frame(7)
    data['triangles'][:] = [0, 1, 2]
    data['inv_mass'][:] = [0, 0, 1, 0]
    data['compliance'][:] = 0
    data['lower'][:] = [1.625, 2.]
    data['upper'][:] = 2.5
    data['upper'][::2, 0] = 1.75
    if side:
        data['lower'], data['upper'] = np.pi - data['upper'], np.pi - data['lower']
    first = pbd_weave_lock(**data, iterations=1)
    assert (first.multiplier[..., side] > 0).all()
    result = run(data)
    # Each face's change is halved (both share node 2): in round two the switching environments (even) flip face 0's
    # net load to the other side, the others halve it toward release (see test_same_side_release).
    assert not result.multiplier[::2, 0, side].any()
    assert (result.multiplier[::2, 0, 1 - side] > 0).all()
    assert (0 < result.multiplier[1::2, 0, side]).all()
    assert (result.multiplier[1::2, 0, side] < first.multiplier[1::2, 0, side]).all()
    assert not result.multiplier[1::2, 0, 1 - side].any()


def test_bias_cut_shared_nodes(run):
    data = _frame(7)
    data['material'][:] = [[1, -1], [3, 0], [0, 2]]
    data['directions'][:] = [[3, 1], [-1, 2]]
    data['position'][:, 1] = [1.25, .25, .5]
    data['position'][:, 2] = [.5, 1, -.25]
    data['velocity'][:, 2, 0] = np.arange(7) / 32
    data['acceleration'][:, 1, 2] = -.25
    result = run(data, 3)
    assert (result.multiplier.sum(axis=2) > 0).all()


def test_rebind_topology_and_yarns(run):
    data = _frame()
    first = run(data)
    data['directions'][:, 0, 1] = [1, 2]
    second = run(data)
    assert not np.array_equal(first.angle, second.angle)
    data['triangles'][1] = [1, 0, 3]
    third = run(data)
    assert not np.array_equal(second.position, third.position)


def test_degenerate_and_masked(run):
    data = _frame(8)
    data['material'][0, :, 2] = [2, 0]
    data['directions'][1, :, 0] = 0
    data['directions'][2] = [[1, 2], [-2, -4]]
    data['position'][3] = 0
    data['position'][4] = np.arange(4)[:, None] * np.array([1, 2, 3])
    data['constraint_valid'][5] = False
    for name in ('material', 'directions', 'lower', 'upper', 'compliance'):
        data[name][5] = np.nan
    data['valid'][6, 1] = False
    for name in ('position', 'velocity', 'inv_mass', 'acceleration'):
        data[name][6, 1] = np.nan
    data['inv_mass'][7] = 0
    result = run(data)
    assert not result.angle[:7].any() and (result.angle[7] > 0).all()
    assert not result.multiplier.any()


def test_zero_rounds(run):
    data = _frame(7)
    data['velocity'][:] = [.25, -.125, .5]
    data['acceleration'][:] = [0, .25, -.25]
    result = run(data, 0)
    assert not result.multiplier.any() and result.velocity.any()


def test_inside_and_endpoints(run):
    data = _frame(3)
    data['constraint_valid'][:, 1] = False
    data['lower'][:] = 1
    data['upper'][:] = 2
    data['lower'][1, 0] = data['upper'][2, 0] = np.pi / 2
    assert not run(data).multiplier.any()


def test_batch_tail(run):
    data = _frame(129)
    data['position'][:, 1, 1] = np.arange(129) / 512
    data['compliance'][:, 1, 1] += np.arange(129) / 128
    data['constraint_valid'][::3, 0] = False
    result = run(data)
    assert not np.array_equal(result.angle[0], result.angle[-1])


@pytest.mark.simulator
@pytest.mark.parametrize('faces', [0, 1])
def test_nki_standalone(faces):
    from neuron_sim.pbd.material.pbd_weave_lock.kernel import pbd_weave_lock as simulate

    data = _frame(7)
    data['triangles'] = data['triangles'][:faces]
    for name in ('material', 'directions', 'lower', 'upper', 'compliance', 'constraint_valid'):
        data[name] = data[name][:, :faces]
    data['velocity'][:, 1, 0] = .25
    result = simulate(**data, iterations=2)
    reference = pbd_weave_lock(**data, iterations=2)
    assert result._fields == reference._fields
    if faces:
        kernel_check(data, 2, result)
    else:
        for actual, expected in zip(result, reference, strict=True):
            np.testing.assert_array_equal(actual, expected, strict=True)
