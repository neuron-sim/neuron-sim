"""Closed-form fibers, numerical derivatives and a scalar XPBD replay.

The kernel cases compare both device execution paths against the independent float32 step.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.material.pbd_tet_fiber_strain.reference import run
from tests.support import compiled
from tests.support.chip_probe import resources


def reference_case(dtype, count=1, rounds=0):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=dtype)
    position = np.repeat(reference[None], count, axis=0)
    shape = (count, 2, 2)
    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones(position.shape[:2], dtype),
                reference=reference, tets=np.array([[0, 1, 2, 3], [1, 3, 2, 4]]),
                directions=np.array([[[2, 0, 0], [0, -3, 0]], [[1, 1, 0], [1, -1, 2]]], dtype),
                compression=np.full(shape, 0.25, dtype), extension=np.full(shape, 0.125, dtype),
                compliance=np.zeros(shape, dtype), valid=np.ones(position.shape[:2], bool),
                constraint_valid=np.ones(shape, bool), iterations=rounds)


def _exact(actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True)
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize('matrix', [np.eye(3), np.diag([1.5, 0.25, -1]),
                                    np.array([[1, 0.4, -0.2], [0, 1, 0.3], [0, -0.5, 1]])])
def test_affine_and_gradient(matrix):
    data = reference_case(np.float64)
    rest = data['reference']
    rest[:] = rest @ [[1.2, 0.4, 0], [0.3, 1, -0.2], [0, 0.25, 0.8]] + [1, -2, 3]
    data['position'][0] = rest @ matrix.T + [-1, 3, 2]
    result = run(**data)
    step = np.cbrt(np.finfo(float).eps)
    for element, nodes in enumerate(data['tets']):
        local = data['position'][0, nodes]
        design = np.column_stack((rest[nodes], np.ones(4)))
        for slot, axis in enumerate(data['directions'][element]):
            unit = axis / np.linalg.norm(axis)
            index = (0, element, slot)
            np.testing.assert_allclose(result.stretch[index], np.linalg.norm(matrix @ unit), rtol=4e-15)

            def measure(points, design=design, unit=unit):
                affine = np.linalg.solve(design, points)
                return np.linalg.norm(unit @ affine[:3])

            for corner, component in np.ndindex(4, 3):
                offset = np.zeros_like(local)
                offset[corner, component] = step
                derivative = (measure(local + offset) - measure(local - offset)) / (2 * step)
                np.testing.assert_allclose(result.gradient[index][corner, component], derivative, atol=1e-9, rtol=0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('length,target', [(0.5, 0.75), (0.75, 0.75), (1, 1), (1.125, 1.125), (1.75, 1.125)])
@pytest.mark.parametrize('rounds,softness', [(1, 0), (4, 0.25)])
def test_single_axis(dtype, length, target, rounds, softness):
    data = reference_case(dtype, rounds=rounds)
    # Only the first direction is enabled, so each node of the tet has one solved row and moves by its full share.
    data['constraint_valid'][:, 1] = False
    data['constraint_valid'][:, 0, 1] = False
    data['compliance'].fill(softness)
    data['inv_mass'][0, 1] = 2
    data['position'][0, 1, 0] = length
    result = run(**data)
    impulse = (target - length) / (3 + 4 * softness)
    expected = data['position'].copy()
    expected[0, 0, 0] -= impulse
    expected[0, 1, 0] += 2 * impulse
    multipliers = np.zeros_like(data['compliance'])
    multipliers[0, 0, 0] = impulse
    _exact(result.active, multipliers != 0)
    _exact(result.multiplier, multipliers)
    _exact(result.position, expected)
    _exact(result.velocity, 2 * (expected - data['position']))
    assert result.stretch[0, 0, 0] == length + 3 * impulse


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('length,target', [(0.5, 0.75), (1.75, 1.125)])
def test_second_axis_halves_the_move(dtype, length, target):
    data = reference_case(dtype, rounds=1)
    data['constraint_valid'][:, 1] = False
    data['inv_mass'][0, 1] = 2
    data['position'][0, 1, 0] = length
    result = run(**data)
    impulse = (target - length) / 3
    # The second (-y) direction is solved but within its limits, so every node of the tet counts two rows and the
    # first direction's change is halved, for the impulse and the move alike: the plain sum over-shoots a node with
    # several rows, which diverges on a mesh, and halving the move alone would soften a compliant row.
    expected = data['position'].copy()
    expected[0, 0, 0] -= impulse / 2
    expected[0, 1, 0] += impulse
    multipliers = np.zeros_like(data['compliance'])
    multipliers[0, 0, 0] = impulse / 2
    _exact(result.multiplier, multipliers)
    _exact(result.position, expected)
    assert result.stretch[0, 0, 0] == (length + impulse) + impulse / 2


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['fixed', 'collapsed', 'zero_axis', 'degenerate', 'disabled', 'padding'])
def test_no_response(dtype, mode):
    data = reference_case(dtype, rounds=3)
    data['position'] *= 2
    data['constraint_valid'][:, 1] = False
    if mode == 'fixed':
        data['velocity'].fill(4)
        data['acceleration'].fill(2)
        data['inv_mass'].fill(0)
    elif mode == 'collapsed':
        data['position'].fill(0)
    elif mode == 'zero_axis':
        data['directions'][0] = 0
    elif mode == 'degenerate':
        data['reference'][3] = [1, 1, 0]
    elif mode == 'disabled':
        data['constraint_valid'].fill(False)
        data['compliance'].fill(np.nan)
    else:
        data['valid'][0, 3] = False
        data['inv_mass'][0, 3] = np.nan
        data['position'][0, 3] = np.nan
    with np.errstate(all='raise'):
        result = run(**data)
    _exact(result.position, np.nan_to_num(data['position']))
    for field in (result.active, result.multiplier, result.velocity):
        _exact(field, np.zeros_like(field))
    if mode in ('zero_axis', 'degenerate', 'collapsed'):
        assert not result.stretch[:, 0].any() and not result.gradient[:, 0].any()


# Both x rows of the tet are solved at every node, so each row's change is halved, for the impulse and the move alike
# (the plain sum over-shoots a node with several rows, which diverges on a mesh). Round 1: the clamped impulses are
# -0.125 and -0.5, halved to -0.0625 and -0.25, and node 1 moves from 1.625 by their sum to 1.3125. Round 2: the
# first row's free stretch 1.3125 + 0.0625 is inside its limit, so its clamped impulse is 0 and it moves halfway to
# release (-0.03125); the second row's clamped impulse is 1.125 - (1.3125 + 0.25) = -0.4375, half the change is
# -0.09375 (-0.34375 in all); node 1 moves by 0.03125 - 0.09375 to 1.25.
@pytest.mark.parametrize('rounds,expected,location', [(1, [-0.0625, -0.25], 1.3125),
                                                      (2, [-0.03125, -0.34375], 1.25)])
def test_release_after_shared_correction(rounds, expected, location):
    data = reference_case(np.float64, rounds=rounds)
    data['constraint_valid'][:, 1] = False
    data['inv_mass'][0, 0] = 0
    data['position'][0, 1, 0] = 1.625
    data['directions'][0, 1] = [-1, 0, 0]
    data['compression'].fill(1)
    data['extension'][0, 0, 0] = 0.5
    result = run(**data)
    _exact(result.multiplier[0, 0], np.array(expected))
    _exact(result.active[0, 0], np.array(expected) != 0)
    assert result.position[0, 1, 0] == location


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_degenerate_neighbor(dtype):
    data = reference_case(dtype, rounds=2)
    data['position'][0, 1, 0] = 1.625
    data['inv_mass'][0, 0] = 0
    data['tets'][1, 3] = 1
    with np.errstate(all='raise'):
        result = run(**data)
    # Node 1 counts both solved directions of tet 0 (the degenerate tet solves nothing), so each round halves the x
    # row's change, for the impulse and the move alike (the plain sum over-shoots a node with several rows, which
    # diverges on a mesh): the impulse -0.5 / 2 moves node 1 to 1.375, then the clamped impulse -0.5 again adds
    # (-0.5 + 0.25) / 2, -0.375 in all, and node 1 reaches 1.25.
    assert result.position[0, 1, 0] == 1.25
    assert result.multiplier[0, 0, 0] == -0.375
    for field in result[3:]:
        assert not field[:, 1].any()


@pytest.mark.parametrize('elements,axes', [(0, 2), (2, 0)])
def test_reference_empty(elements, axes):
    data = reference_case(np.float32, rounds=2)
    data['tets'] = data['tets'][:elements]
    data['directions'] = data['directions'][:elements, :axes]
    for name in ('compression', 'extension', 'compliance', 'constraint_valid'):
        data[name] = data[name][:, :elements, :axes]
    data['velocity'].fill(1)
    data['acceleration'].fill(-1)
    result = run(**data)
    _exact(result.position, data['position'] + 0.25)
    _exact(result.velocity, np.full_like(data['velocity'], 0.5))
    assert result.gradient.shape == (1, elements, axes, 4, 3)
    assert all(field.size == 0 for field in result[3:])


@pytest.mark.parametrize('name,value', [('iterations', -1), ('iterations', True), ('timestep', 0),
                                        ('timestep', np.inf), ('compression', 1.5), ('extension', -1),
                                        ('compliance', np.nan), ('tets', -1), ('tets', 5)])
def test_invalid(name, value):
    data = reference_case(np.float64)
    if isinstance(data[name], np.ndarray):
        data[name].flat[0] = value
    else:
        data[name] = value
    with pytest.raises(ValueError):
        run(**data)


def _mixed(dtype, count, rounds):
    data = reference_case(dtype, count, rounds)
    rng = np.random.default_rng(2501)
    data['position'] *= [1.6, 0.5, 1.3]
    for name in ('velocity', 'acceleration'):
        data[name][:] = rng.uniform(-0.05, 0.05, data[name].shape)
    data['inv_mass'][:] = rng.uniform(0.25, 1.5, (count, 5))
    data['inv_mass'][::2, 0] = 0
    data['valid'][2::5, 4] = False
    data['constraint_valid'][1::3, 0, 1] = False
    for name, low, high in [('compression', 0.06, 0.2), ('extension', 0.03, 0.15), ('compliance', 0.1, 0.4)]:
        data[name][:] = rng.uniform(low, high, data[name].shape)
    return data


def _replay(data):
    args = {key: value.astype(float) if isinstance(value, np.ndarray) and value.dtype.kind == 'f' else value
            for key, value in data.items()}
    step = args['timestep']
    mass = args['inv_mass']
    mobile = args['valid'] & (mass > 0)
    predicted = np.where(args['valid'][..., None], args['position'], 0)
    predicted[mobile] += step * (args['velocity'][mobile] + step * args['acceleration'][mobile])
    current = predicted.copy()
    impulse = np.zeros_like(args['compliance'])
    stretch = np.zeros_like(impulse)
    gradient = np.zeros((*stretch.shape, 4, 3))
    near = np.zeros_like(impulse, bool)
    for env in range(len(current)):
        for iteration in range(args['iterations'] + 1):
            # Every direction is its own row and counts at all four nodes. A row's change is scaled by the
            # reciprocal of the largest row count among its nodes, for the impulse and the move alike: the plain sum
            # over-shoots a node with several rows, which diverges on a mesh, and scaling the move alone would
            # soften a compliant row.
            total = np.zeros_like(current[env])
            counts = np.zeros(len(total))
            rows = []
            for element, nodes in enumerate(args['tets']):
                design = np.column_stack((args['reference'][nodes], np.ones(4)))
                for slot, axis in enumerate(args['directions'][element]):
                    index = env, element, slot
                    factors = np.linalg.solve(design.T, np.r_[axis / np.linalg.norm(axis), 0])
                    vector = factors @ current[env, nodes]
                    length = np.linalg.norm(vector)
                    stretch[index] = length
                    grad = np.outer(factors, vector / length)
                    gradient[index] = grad
                    if (iteration == args['iterations'] or not args['constraint_valid'][index]
                            or not args['valid'][env, nodes].all()):
                        continue
                    weight = sum(mass[env, node] * row.dot(row) for node, row in zip(nodes, grad, strict=True))
                    if weight > 0:
                        counts[nodes] += 1
                    rows.append((index, nodes, grad, weight, length))
            for index, nodes, grad, weight, length in rows:
                alpha = args['compliance'][index] / step**2
                old = impulse[index]
                lower = 1 - args['compression'][index]
                upper = 1 + args['extension'][index]
                compression = old - (length - lower + alpha * old) / (weight + alpha)
                tension = old - (length - upper + alpha * old) / (weight + alpha)
                change = (max(0, compression) + min(0, tension) - old) / max(counts[nodes].max(), 1)
                impulse[index] = old + change
                for bound in (lower, upper):
                    near[index] |= abs(length - weight * old - bound) < 16 * np.finfo(np.float32).eps * (bound + 1)
                for node, row in zip(nodes, grad, strict=True):
                    total[node] += mass[env, node] * change * row
            current[env] += total
    velocity = np.zeros_like(current)
    velocity[mobile] = (current[mobile] - args['position'][mobile]) / step
    return (predicted, current, velocity, stretch, gradient, impulse, impulse != 0), near


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('rounds', [0, 1, 5])
def test_shared_replay(dtype, count, rounds):
    data = _mixed(dtype, count, rounds)
    snapshots = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    expected, near = _replay(data)
    result = run(**data)
    for key, snapshot in snapshots.items():
        _exact(data[key], snapshot)
    _exact(result.active, expected[-1])
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for actual, reference in zip(result[:3], expected[:3], strict=True):
        _exact(actual[fixed], reference[fixed].astype(dtype))
    maximum = 0
    for actual, reference in zip(result[:-1], expected[:-1], strict=True):
        assert actual.dtype == dtype and actual.shape == reference.shape
        ratio = abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (1 + abs(reference)))
        assert np.all(ratio <= 1), ratio.max()
        maximum = max(maximum, ratio.max())
    assert near.sum() <= 0.01 * near.size


def test_rigid_motion_and_axis_permutation():
    data = _mixed(np.float64, 7, 4)
    data['valid'].fill(True)
    baseline = run(**data)
    rotation = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])
    offset = np.array([1, -2, 3])
    data['position'] = data['position'] @ rotation + offset
    for name in ('velocity', 'acceleration'):
        data[name] = data[name] @ rotation
    data['directions'] = -data['directions'][:, ::-1]
    for name in ('compression', 'extension', 'compliance', 'constraint_valid'):
        data[name] = data[name][..., ::-1]
    result = run(**data)
    expected = (baseline.predicted_position @ rotation + offset, baseline.position @ rotation + offset,
                baseline.velocity @ rotation, baseline.stretch[..., ::-1], baseline.gradient[:, :, ::-1] @ rotation,
                baseline.multiplier[..., ::-1])
    for actual, reference in zip(result[:-1], expected, strict=True):
        np.testing.assert_allclose(actual, reference, atol=4e-15, rtol=4e-15)
    _exact(result.active, baseline.active[..., ::-1])


def kernel_case(case, nenv):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], np.float32)
    tets = np.array([[0, 1, 2, 3], [1, 3, 2, 4]])
    axes = np.array([[[2, 0, 0], [0, -3, 0]], [[1, 1, 1], [1, 0, -2]]], np.float32)
    position = np.tile(reference, (nenv, 1, 1))
    position *= np.array([1.5, .625, 1.125], np.float32)
    position[:, 1, 0] += np.arange(nenv) / 512
    velocity = np.zeros_like(position)
    velocity[:, 2, 0] = .125
    acceleration = np.zeros_like(position)
    acceleration[:, 4, 2] = -.5
    mass = np.tile(np.array([1, .5, 2, 1, .25], np.float32), (nenv, 1))
    valid = np.ones_like(mass, bool)
    compression = np.full((nenv, 2, 2), .0625, np.float32)
    extension = np.full_like(compression, .125)
    compliance = np.full_like(compression, .03125)
    enabled = np.ones_like(compression, bool)
    if case == 'axes':
        axes[0] = [[-2, 1, 3], [1, 2, 0]]
        axes[1] *= -1
        reference[2, 0] = .25
    elif case == 'degenerate':
        reference[4] = reference[2]
        axes[0, 1] = 0
    elif case == 'collapsed':
        position[:, 1] = position[:, 0]
        enabled[:, 1] = False
    elif case == 'fixed':
        mass[:, [0, 2, 4]] = 0
        mass[0] = 0
        compliance[:] = 0
    elif case == 'masked':
        valid[::2, 0] = False
        position[::2, 0] = np.nan
        mass[::2, 0] = np.nan
        enabled[:, 1, 0] = False
        extension[:, 1, 0] = np.nan
        compliance[::2, 0] = np.nan
    elif case == 'shared':
        mass[::3, 3] = 0
        enabled[1::4, 0, 1] = False
        compliance[:, 1] = .0625
    elif case == 'release':
        enabled[:, 1] = False
        mass[:, 0] = 0
        mass[:, 1] = 1
        # From 1.625 the first row's clamped impulse is zero in round two, the release branch: its scaled change halves
        # its impulse (see the reference release test).
        position[:, 1, 0] = 1.625
        axes[0, 1] = [-1, 0, 0]
        compression.fill(1)
        compliance.fill(0)
        extension[:, 0, 0] = .5
    return dict(position=position, velocity=velocity, acceleration=acceleration, inv_mass=mass, reference=reference,
                tets=tets, directions=axes, compression=compression, extension=extension, compliance=compliance,
                valid=valid, constraint_valid=enabled)


def _launch(kernel, data, level, tmp_path, monkeypatch):
    from nki import _config
    from neuron_sim.runtime.conv import CAPACITY

    if level == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        tools = compiled.namespace()
    batches = []
    for batch, args in enumerate(kernel.batches(data)):
        if level == 'nki':
            result = kernel.simulate_batch(*args)
        else:
            folder = tmp_path / str(batch)
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, result = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                     simulate_compiled=True)
            assert neff and Path(neff).stat().st_size
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
        batches.append(result)
    assert len(batches) == (data.nenv + 127) // 128
    return [np.concatenate(parts)[:data.nenv] for parts in zip(*batches, strict=True)]


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv,iterations', [
    ('prediction', 1, 0), ('mixed', 7, 1), ('axes', 5, 2), ('fixed', 4, 2),
    ('degenerate', 3, 1), ('collapsed', 1, 1), ('masked', 7, 2), ('shared', 129, 4),
    ('release', 1, 2),
])
def test_step(level, case, nenv, iterations, tmp_path, monkeypatch):
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.pbd.material.pbd_tet_fiber_strain.kernel import build

    inputs = kernel_case(case, nenv)
    dt = .25
    expected = run(dt, **inputs, iterations=iterations)
    kernel = build(dt, inputs['reference'], inputs['tets'], inputs['directions'], iterations)
    assert kernel.writes == expected._fields
    assert 0 < kernel.sbuf_peak <= CAPACITY
    data = SimpleNamespace(nenv=nenv, **inputs)
    outputs = _launch(kernel, data, level, tmp_path, monkeypatch)
    fixed = ~data.valid | (data.inv_mass == 0)
    ratios = {}
    for name, tile, target in zip(kernel.writes, outputs, expected, strict=True):
        actual = tile.reshape(target.shape)
        if name == 'active':
            assert actual.dtype == np.int32
            np.testing.assert_array_equal(actual, target, err_msg=name)
            continue
        assert actual.dtype == target.dtype == np.float32
        assert np.isfinite(actual).all(), name
        if name in ('predicted_position', 'position', 'velocity'):
            np.testing.assert_array_equal(actual[fixed], target[fixed], err_msg=name)
        if name == 'multiplier':
            np.testing.assert_array_equal(actual[~expected.active], 0)
        if name in ('gradient', 'stretch'):
            np.testing.assert_array_equal(actual[expected.stretch == 0], 0)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(target.astype(np.float64)))
        ratios[name] = float(np.max(np.abs(actual.astype(np.float64) - target) / bound))
        assert ratios[name] <= 1, ratios
    if case == 'mixed':
        assert np.all(expected.multiplier[:, 0, 0] < 0) and np.all(expected.multiplier[:, 0, 1] > 0)
    if case == 'release':
        np.testing.assert_array_equal(expected.multiplier[0, 0], [-0.03125, -0.34375])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('elements,axes', [(0, 2), (2, 0)])
def test_kernel_empty(level, elements, axes, tmp_path, monkeypatch):
    from neuron_sim.pbd.material.pbd_tet_fiber_strain.kernel import build

    inputs = kernel_case('prediction', 7)
    inputs['tets'] = inputs['tets'][:elements]
    inputs['directions'] = inputs['directions'][:elements, :axes]
    for name in ('compression', 'extension', 'compliance', 'constraint_valid'):
        inputs[name] = inputs[name][:, :elements, :axes]
    expected = run(.5, **inputs, iterations=2)
    kernel = build(.5, inputs['reference'], inputs['tets'], inputs['directions'], 2)
    data = SimpleNamespace(nenv=7, **inputs)
    outputs = _launch(kernel, data, level, tmp_path, monkeypatch)
    assert kernel.output_names == expected._fields[:3]
    assert all(field.size == 0 for field in expected[3:])
    for tile, target in zip(outputs, expected[:3], strict=True):
        np.testing.assert_array_equal(tile.reshape(target.shape), target, strict=True)
