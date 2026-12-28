"""Independent differential and scalar replay of material swing constraints, and the same swing-anchor
frames run in NKI and compiled trn2 simulation.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.boundary.pbd_orientation_anchor.reference import _swing, pbd_orientation_anchor
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _case(dtype, count=1, groups=1):
    points = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0], [1, 0, 2]], dtype)
    position = np.tile(points, (count, 1, 1))
    nodes = np.array([[0, 1, 2, 3], [0, 4, 1, 3], [2, 3, 4, 0]])[:groups]
    bary = np.array([[1, 0, 0, 0], [0, .75, 0, .25], [0, 0, .75, .25]], dtype)
    targets = np.array([[.25, -.5, 1], [.5, 1, .25], [0, -1, -.5]], dtype)[:groups]
    return dict(position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=np.tile(np.array([1, .5, 2, 1, .75], dtype), (count, 1)), timestep=dtype(.5),
                nodes=nodes, weights=np.tile(bary, (count, groups, 1, 1)), target_axis=np.tile(targets, (count, 1, 1)),
                compliance=np.full((count, groups), .25, dtype), valid=np.ones(position.shape[:2], bool),
                constraint_valid=np.ones((count, groups), bool), iterations=1)


def _close(actual, expected):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected))
    ratio = (np.abs(actual - expected) / bound).max(initial=0)
    assert ratio <= 1


def _reference(position, velocity, acceleration, inv_mass, timestep, nodes, weights, target_axis,
               compliance, valid, constraint_valid, iterations):
    start = position.astype(float)
    moving = valid & (inv_mass > 0)
    dt = float(timestep)
    predicted = np.where(valid[..., None], start, 0)
    predicted[moving] += dt * (velocity[moving].astype(float) + dt * acceleration[moving].astype(float))
    final = predicted.copy()
    multiplier = np.zeros(compliance.shape)
    displacement = np.zeros((*compliance.shape, nodes.shape[1], 3))
    torque = np.zeros(target_axis.shape)
    for env, current in enumerate(final):
        for _ in range(iterations):
            before = current.copy()
            # Each group's change is scaled by the reciprocal of the largest solved-group count among its nodes,
            # for the multiplier and the motion alike: the plain sum over-shoots a node with several groups, which
            # diverges on a mesh.
            moves = np.zeros_like(current)
            counts = np.zeros(len(current))
            rows = []
            for row, indices in enumerate(nodes):
                if not constraint_valid[env, row] or not valid[env, indices].all():
                    continue
                bary = weights[env, row].astype(float)
                origin, left, right = bary @ before[indices]
                basis = np.column_stack((left - origin, right - origin))
                normal = np.cross(*basis.T)
                normal /= np.linalg.norm(normal)
                target = target_axis[env, row].astype(float)
                target /= np.linalg.norm(target)
                turn = np.cross(normal, target)
                turn /= np.linalg.norm(turn)
                angle = 2 * np.arctan2(np.linalg.norm(target - normal), np.linalg.norm(target + normal))
                coefficients = np.linalg.solve(np.column_stack((basis, normal)), np.cross(turn, normal))
                factors = np.array([-sum(coefficients[:2]), *coefficients[:2]]) @ bary
                gradient = np.outer(factors, normal)
                mass = inv_mass[env, indices].astype(float)
                response = mass @ factors**2
                if not response:
                    continue
                counts[indices] += 1
                rows.append((row, indices, turn, angle, gradient, mass, response))
            for row, indices, turn, angle, gradient, mass, response in rows:
                softness = float(compliance[env, row]) / dt**2
                step = -(angle + softness * multiplier[env, row]) / (response + softness) / counts[indices].max()
                multiplier[env, row] += step
                torque[env, row] += turn * step / dt**2
                delta = mass[:, None] * gradient * step
                displacement[env, row] += delta
                moves[indices] += delta
            current += moves
    recovered = np.zeros_like(final)
    recovered[moving] = (final[moving] - start[moving]) / dt
    return predicted, final, recovered, multiplier, displacement, torque


def _reference_check(case):
    snapshots = {key: value.copy() for key, value in case.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        expected = _reference(**case)
        result = pbd_orientation_anchor(**case)
    for key, original in snapshots.items():
        np.testing.assert_array_equal(case[key], original, strict=True)
    for actual, reference in zip(result, expected, strict=True):
        assert actual.dtype == case['position'].dtype
        _close(actual, reference)
    fixed = case['valid'] & (case['inv_mass'] == 0)
    assert result.position[fixed].tobytes() == case['position'][fixed].tobytes()
    np.testing.assert_array_equal(result.velocity[fixed | ~case['valid']], 0)
    np.testing.assert_array_equal(result.correction[fixed[:, case['nodes']]], 0)
    return result


def test_distributed_gradient(dtype):
    case = _case(dtype)
    points = case['position'][0, :4]
    points[:, 2] = [.25, .5, -.25, .125]
    bary = case['weights'][0, 0]
    target = case['target_axis'][0, 0]
    axis, angle, gradient = _swing(points, bary, target / np.linalg.norm(target))
    assert axis.dtype == angle.dtype == gradient.dtype == dtype

    def measure(sample):
        origin, first, second = bary @ sample
        normal = np.cross(first - origin, second - origin)
        return np.arccos((normal @ target) / np.sqrt((normal @ normal) * (target.astype(np.longdouble) @ target)))

    base = points.astype(np.longdouble)
    origin, first, second = bary @ base
    normal = np.cross(first - origin, second - origin)
    _close(axis, normal / np.linalg.norm(normal))
    step = np.longdouble(1) / 512
    expected = np.empty_like(base)
    for index in np.ndindex(base.shape):
        offset = np.zeros_like(base)
        offset[index] = step
        expected[index] = sum(coef * (measure(base + order * offset) - measure(base - order * offset))
                              for order, coef in enumerate([672, -168, 32, -3], 1)) / (840 * step)
    _close(angle, measure(base))
    _close(gradient, expected)
    _close(gradient.sum(axis=0), np.zeros(3))


@pytest.mark.parametrize('count,rounds', [(1, 1), (7, 0), (7, 4), (129, 3)])
def test_shared_nodes(dtype, count, rounds):
    case = _case(dtype, count, 3)
    rng = np.random.default_rng(330)
    case['iterations'] = rounds
    for field in ('velocity', 'acceleration'):
        case[field][:] = rng.uniform(-.125, .125, case[field].shape)
    case['inv_mass'][1::3, 0] = 0
    case['constraint_valid'][2::4, 1] = False
    case['valid'][3::5, 4] = False
    case['compliance'][:, 1] = .5
    _reference_check(case)


@pytest.mark.parametrize('softness', [0, .125, 1])
def test_small_rotation(dtype, softness):
    case = _case(dtype)
    case['weights'][:] = np.eye(3, 4)
    case['compliance'][:] = softness
    case['target_axis'][:] = [1 / 1024, 0, 1]
    result = _reference_check(case)
    change = -np.arctan(1 / 1024) / (.375 + 4 * softness)
    _close(result.multiplier, [[change]])
    _close(result.reaction_torque, [[[0, 4 * change, 0]]])
    _close(result.correction[0, 0, :, 2], np.array([-.5, .25, 0, 0]) * change)


def test_rigid_transform(dtype):
    case = _case(dtype)
    result = _reference_check(case)
    rotation = np.eye(3, dtype=dtype)[[2, 0, 1]]
    shift = np.array([1, -2, 3], dtype)
    case['position'] = case['position'] @ rotation + shift
    case['target_axis'] = case['target_axis'] @ rotation
    moved = _reference_check(case)
    _close(moved.position, result.position.astype(float) @ rotation + shift)
    _close(moved.reaction_torque, result.reaction_torque.astype(float) @ rotation)
    _close((result.correction[0, 0] / case['inv_mass'][0, :4, None]).sum(axis=0), np.zeros(3))


@pytest.mark.parametrize('mode', ['twist', 'collinear', 'coincident', 'fixed', 'disabled', 'padding', 'empty'])
def test_no_response(dtype, mode):
    case = _case(dtype, groups=0 if mode == 'empty' else 1)
    if mode == 'twist':
        case['target_axis'][:] = [0, 0, 2]
        case['velocity'][:] = [1, 2, -1]
        case['velocity'][0, :, :2] += case['position'][0, :, [1, 0]].T * [-1, 1]
    elif mode == 'collinear':
        case['position'][0, :, 1] = 0
    elif mode == 'coincident':
        case['position'][:] = 1
    elif mode == 'fixed':
        case['inv_mass'][:] = 0
    elif mode == 'disabled':
        case['constraint_valid'][:] = False
        case['target_axis'][:] = np.nan
    elif mode == 'padding':
        case['valid'][0, 2] = False
        case['position'][0, 2] = np.nan
        case['weights'][:] = np.nan
    with np.errstate(all='raise'):
        result = pbd_orientation_anchor(**case)
    np.testing.assert_array_equal(result.position, np.where(case['valid'][..., None],
                                                          case['position'] + .5 * case['velocity'], 0))
    np.testing.assert_array_equal(result.velocity, case['velocity'])
    for field in result[3:]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('height', [2, 4])
def test_target_reversal(dtype, height):
    case = _case(dtype)
    case['position'][0, 2, 1] = height
    case['weights'][:] = np.eye(3, 4)
    case['target_axis'][:] = [0, 0, -1]
    result = pbd_orientation_anchor(**case)
    choice = int(np.argmax(np.abs(result.reaction_torque[0, 0])))
    if height == 2:
        assert choice in ([0, 1] if dtype == np.float32 else [0])
    else:
        assert choice == 1
    derivative = np.array([[1 / height, 0, -1 / height, 0], [-.5, .5, 0, 0]])[choice]
    change = -np.pi / (1 + derivative**2 @ case['inv_mass'][0, :4])
    _close(result.reaction_torque[0, 0], np.eye(3)[choice] * change * 4)
    delta = np.outer(change * derivative * case['inv_mass'][0, :4], [0, 0, 1])
    _close(result.correction[0, 0], delta)
    _close(result.velocity[0, :4], 2 * delta)


@pytest.mark.parametrize('field', ['target_axis', 'weights', 'compliance', 'nodes', 'iterations', 'timestep'])
def test_invalid_input(dtype, field):
    case = _case(dtype)
    if field in ('iterations', 'timestep'):
        case[field] = -1
    else:
        case[field][:] = -1 if field == 'compliance' else 0
    with pytest.raises(ValueError):
        pbd_orientation_anchor(**case)


def _frame(count, mode):
    nodes = np.array([[0, 1, 2, 3], [0, 4, 1, 3], [2, 3, 4, 0]])
    position = np.tile(np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0], [1, 0, 2]],
                                np.float32), (count, 1, 1))
    velocity = np.zeros_like(position)
    acceleration = np.zeros_like(position)
    mass = np.tile(np.array([1, .5, 2, 1, .75], np.float32), (count, 1))
    valid = np.ones_like(mass, bool)
    enabled = np.ones((count, len(nodes)), bool)
    weights = np.tile(np.array([[1, 0, 0, 0], [0, .75, 0, .25], [0, 0, .75, .25]], np.float32),
                      (count, len(nodes), 1, 1))
    target = np.tile(np.array([[.25, -.5, 1], [.5, 1, .25], [0, -1, -.5]], np.float32), (count, 1, 1))
    compliance = np.full(enabled.shape, .25, np.float32)
    iterations = 2
    if mode == 'triangle':
        nodes = nodes[:1, :3]
        weights = np.tile(np.eye(3, dtype=np.float32), (count, 1, 1, 1))
        target = target[:, :1]
        enabled = enabled[:, :1]
        compliance = compliance[:, :1]
        target[::2] *= 2. ** 80
        target[1::2] *= 2. ** -80
        iterations = 1
    elif mode == 'predict':
        iterations = 0
        velocity[:] = [1, 0, -1]
        acceleration[:] = [2, -1, 0]
        mass[:, 2] = 0
    elif mode == 'shared':
        rng = np.random.default_rng(330)
        for field in (velocity, acceleration):
            field[:] = rng.uniform(-.125, .125, field.shape)
        target[:, 0, 0] += np.arange(count) / 256
        weights[::2, 1] = np.eye(3, 4)
        mass[1::3, 0] = 0
        enabled[2::4, 1] = False
        valid[3::5, 4] = False
        compliance[:, 1] = .5
    elif mode == 'masked':
        mass[0] = 0
        mass[1:, 1] = 0
        position[1:, 1, 1] = -0.
        velocity[:, 1] = np.nan
        valid[2::3, 4] = False
        position[~valid] = np.nan
        mass[~valid] = np.nan
        enabled[1::3, 0] = False
        inactive = ~enabled | ~valid[:, nodes].all(axis=-1)
        target[inactive] = weights[inactive] = compliance[inactive] = np.nan
    elif mode == 'free':
        enabled[:, 1:] = False
        target[:, 0] = [0, 0, 2]
        velocity[:] = [1, 2, -1]
        velocity[:, :, :2] += position[:, :, [1, 0]] * [-1, 1]
    elif mode == 'degenerate':
        position[::2, :, 1:] = 0
        position[1::2] = 1
        compliance.fill(0)
    elif mode == 'reverse':
        enabled[:, 1:] = False
        weights[:] = np.eye(3, 4)
        target[:, 0] = [0, 0, -3]
        position[1::2, 2, 1] = 4
    elif mode == 'small':
        enabled[:, 1:] = False
        weights[:] = np.eye(3, 4)
        target[:, 0] = [1 / 1024, 0, 1]
        compliance[::2] = 0
    return dict(timestep=np.float32(.5), position=position, velocity=velocity, acceleration=acceleration,
                inv_mass=mass, nodes=nodes, weights=weights, target_axis=target, compliance=compliance,
                valid=valid, constraint_valid=enabled, iterations=iterations)


def _regular(case):
    if not case['iterations']:
        return np.zeros_like(case['constraint_valid'], np.int32)
    before = pbd_orientation_anchor(**dict(case, iterations=case['iterations'] - 1)).position
    nodes = case['nodes']
    enabled = case['constraint_valid'] & case['valid'][:, nodes].all(axis=-1)
    positions = before[:, nodes][enabled]
    bary = case['weights'][enabled]
    edges = (bary[:, 1:] - bary[:, :1]) @ (positions - positions[:, :1])
    area = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=-1)
    regular = np.zeros_like(enabled, np.int32)
    regular[enabled] = area > np.finfo(np.float32).eps * np.linalg.norm(edges, axis=-1).prod(axis=-1)
    return regular


def _run(kernel, case, backend, folder):
    count = len(case['position'])
    data = SimpleNamespace(**case, nenv=count)
    data.timestep = np.full((count, 3), case['timestep'], np.float32)
    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        if backend == 'nki':
            outputs = kernel.simulate_batch(*args)
        else:
            tools = compiled.namespace()
            art = folder / str(batch)
            art.mkdir()
            neff, outputs = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(art),
                                                  simulate_compiled=True)
            stats = {}
            for line in (art / 'sg00' / 'instruction_stats.txt').read_text().splitlines():
                cells = [cell.strip() for cell in line.split('│')]
                if len(cells) >= 3 and cells[2].isdigit():
                    stats[cells[1]] = stats.get(cells[1], 0) + int(cells[2])
            assert Path(neff).stat().st_size > 0 and sum(stats.values()) > 0
        assert len(outputs) == 7
        chunks.append(outputs)
    return [np.concatenate(parts)[:count] for parts in zip(*chunks, strict=True)]


def _kernel_check(case, outputs):
    expected = pbd_orientation_anchor(**case)
    fixed = ~case['valid'] | (case['inv_mass'] == 0)
    inactive = ~np.any(expected.correction != 0, axis=(-2, -1))
    for name, tile, reference in zip(expected._fields, outputs[:-1], expected, strict=True):
        actual = tile.reshape(reference.shape)
        assert actual.dtype == reference.dtype == np.float32
        exact = fixed if name in expected._fields[:3] else inactive
        assert actual[exact].tobytes() == reference[exact].tobytes(), name
        if name == 'correction':
            locked = fixed[:, case['nodes']]
            np.testing.assert_array_equal(actual[locked], reference[locked])
        value = reference.astype(np.float64)
        error = np.abs(actual - value)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(value)))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    np.testing.assert_array_equal(outputs[-1].reshape(inactive.shape), _regular(case), strict=True)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    return request.param


@pytest.mark.simulator
@pytest.mark.parametrize('mode,count', [('baseline', 1), ('shared', 129), ('masked', 7), ('free', 1),
                                        ('degenerate', 7), ('reverse', 7), ('small', 7),
                                        ('triangle', 7), ('predict', 1)])
def test_projection(backend, mode, count, tmp_path):
    from neuron_sim.pbd.boundary.pbd_orientation_anchor import kernel as anchor
    from neuron_sim.runtime.conv import CAPACITY

    case = _frame(count, mode)
    kernel = anchor.build(case['nodes'], case['position'].shape[1], case['iterations'])
    assert 0 < kernel.sbuf_peak <= CAPACITY
    outputs = _run(kernel, case, backend, tmp_path)
    _kernel_check(case, outputs)
    if mode in ('free', 'degenerate'):
        np.testing.assert_array_equal(outputs[0], outputs[1])
        for tile in outputs[3:6]:
            np.testing.assert_array_equal(tile, 0)
    if mode == 'shared':
        assert not np.array_equal(outputs[1][0], outputs[1][-1])


@pytest.mark.simulator
def test_wrong_axis(backend, tmp_path, monkeypatch):
    from neuron_sim.pbd.boundary.pbd_orientation_anchor import kernel as anchor

    case = _frame(1, 'baseline')
    normal = anchor._normal
    monkeypatch.setattr(anchor, '_normal', lambda cx, first, second, target: normal(cx, second, first, target))
    kernel = anchor.build(case['nodes'], 5, case['iterations'])
    outputs = _run(kernel, case, backend, tmp_path)
    with pytest.raises(AssertionError, match='position'):
        _kernel_check(case, outputs)
