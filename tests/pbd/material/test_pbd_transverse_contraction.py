"""Analytic stretches and independent complex-step tetrahedron replay, then the kernel against the reference.

The kernel cases run identical physical batches through NKI and compiled trn2 simulation.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.material.pbd_tet_shear.reference import _reference_inverse
from neuron_sim.pbd.material.pbd_transverse_contraction.reference import _constraints, pbd_transverse_contraction
from neuron_sim.pbd.material.pbd_transverse_contraction.reference import pbd_transverse_contraction as reference_step
from tests.support import compiled as compiled_support

PRECISION = pytest.mark.parametrize('dtype', [np.float64, np.float32])
CASES = ('analytic', 'rotated', 'skew', 'shared', 'tail', 'collapsed', 'rank_one', 'singular', 'bad',
         'zero_rounds', 'empty')


def _reference_case(dtype, count=1, rounds=1):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], dtype)
    position = np.tile(reference, (count, 1, 1))
    contraction = np.tile(np.array([0.25, 0.5], dtype), (count, 2, 1))
    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=np.ones((count, 5), dtype), reference=reference, contraction=contraction,
                compliance=np.zeros_like(contraction), tets=np.array([[0, 1, 2, 3], [0, 1, 2, 4]]),
                valid=np.ones((count, 5), bool), constraint_valid=np.tile([True, False], (count, 1)), iterations=rounds)


def _reference_compare(name, actual, expected, dtype):
    assert actual.shape == expected.shape and actual.dtype == dtype
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
    assert np.all(ratio <= 1), (name, ratio.max())


def _numerical(reference, points, axes, coefficients):
    system = np.column_stack((reference, np.ones(4)))
    samples = points + 1j * 1e-20 * np.eye(12).reshape(12, 4, 3)
    affine = np.linalg.solve(system, samples)
    mapped = axes @ affine[:, :3]
    lengths = np.sqrt(np.sum(mapped**2, axis=-1))
    residual = lengths[:, 1:] + coefficients * (lengths[:, :1] - 1) - 1
    return residual[0].real, (residual.imag.T / 1e-20).reshape(2, 4, 3)


def _reference(data):
    original = data['position'].astype(float)
    predicted = np.zeros_like(original)
    projected = np.zeros_like(original)
    speed = np.zeros_like(original)
    reaction = np.zeros_like(original)
    multiplier = np.zeros(data['contraction'].shape)
    dt = float(data['timestep'])
    for env, weights in enumerate(data['inv_mass'].astype(float)):
        valid = data['valid'][env]
        moving = valid & (weights > 0)
        predicted[env, valid] = original[env, valid]
        predicted[env, moving] += dt * (data['velocity'][env, moving].astype(float)
                                        + dt * data['acceleration'][env, moving].astype(float))
        current = projected[env]
        current[:] = predicted[env]
        for _ in range(data['iterations']):
            # Both rows of a tet are one joint solve; their changes are scaled by the reciprocal of the largest
            # solved-tet count among the tet's nodes, for the multipliers, the moves and the reaction alike: the plain
            # sum over-shoots a node with several tets, which diverges on a mesh, and scaling the move alone would
            # soften a compliant row. Every enabled tet of these cases has a mobile, regular joint solve.
            load = np.zeros_like(current)
            counts = np.zeros(len(current))
            cells = [(elem, nodes) for elem, nodes in enumerate(data['tets'])
                     if data['constraint_valid'][env, elem] and valid[nodes].all()]
            for _, nodes in cells:
                counts[nodes] += 1
            for elem, nodes in cells:
                axes = data['material_axes'][elem].astype(float) if 'material_axes' in data else np.eye(3)
                residual, gradient = _numerical(data['reference'][nodes], current[nodes], axes,
                                                data['contraction'][env, elem].astype(float))
                alpha = data['compliance'][env, elem].astype(float) / dt**2
                matrix = np.diag(alpha)
                for node, block in zip(nodes, gradient.transpose(1, 0, 2), strict=True):
                    matrix += weights[node] * (block @ block.T)
                old = multiplier[env, elem]
                delta = np.linalg.solve(matrix, -residual - alpha * old) / counts[nodes].max()
                old += delta
                for row in range(2):
                    load[nodes] += delta[row] * gradient[row]
            current[moving] += weights[moving, None] * load[moving]
            reaction[env, ~moving] -= load[~moving] / dt**2
        speed[env, moving] = (current[moving] - original[env, moving]) / dt
    return predicted, projected, speed, multiplier, reaction


def _check(data):
    snapshots = {key: value.tobytes() for key, value in data.items() if isinstance(value, np.ndarray)}
    expected = _reference(data)
    result = pbd_transverse_contraction(**data)
    for key, snapshot in snapshots.items():
        assert data[key].tobytes() == snapshot
    assert result.bad_env.dtype == bool and result.bad_env.shape == (len(data['position']),)
    assert result.no_response.dtype == bool and result.no_response.shape == data['contraction'].shape
    assert not result.bad_env.any() and not result.no_response.any()
    dtype = data['position'].dtype
    for field, actual, target in zip(result._fields[:5], result[:5], expected, strict=True):
        _reference_compare(field, actual, target, dtype)
    static = ~data['valid'] | (data['inv_mass'] == 0)
    for actual, target in zip(result[:3], expected[:3], strict=True):
        assert actual[static].tobytes() == target[static].astype(dtype).tobytes()
    assert not result.multiplier[~data['constraint_valid']].any()
    return result


@PRECISION
@pytest.mark.parametrize('extension', [-0.25, 0, 0.5])
@pytest.mark.parametrize('coefficients', [(0, 0), (0.25, 0.5), (-0.25, 0.125)])
def test_uniform(dtype, extension, coefficients):
    data = _reference_case(dtype)
    data['inv_mass'][:] = [0, 0, 1, 1, 0]
    data['contraction'][:] = coefficients
    data['position'][0, 1, 0] += extension
    data['position'][0, 2, 1] = 1.125
    data['position'][0, 3, 2] = 0.875
    result = _check(data)
    target = 1 - extension * np.array(coefficients)
    np.testing.assert_array_equal(result.position[0, [2, 3], [1, 2]], target)
    np.testing.assert_array_equal(result.multiplier[0, 0], target - [1.125, 0.875])


def _shared(dtype, count, rounds):
    data = _reference_case(dtype, count, rounds)
    rng = np.random.default_rng(6701)
    data['reference'][2, 0] = 0.25
    data['reference'][3, :2] = [-0.125, 0.25]
    data['material_axes'] = np.array([[[0.8, 0.6, 0], [-0.6, 0.8, 0], [0, 0, 1]],
                                      [[0, 0, 1], [1, 0, 0], [0, 1, 0]]], dtype)
    data['position'][:] = data['reference'] @ np.array([[1.3, 0.2, 0], [0.1, 0.8, 0.2], [0.25, 0, 1.1]])
    for field in ('velocity', 'acceleration'):
        data[field][:] = rng.uniform(-0.1, 0.1, data[field].shape)
    data['inv_mass'][:] = [0.5, 0, 1.25, 0.75, 2]
    data['contraction'][:] = rng.uniform(-0.3, 0.55, data['contraction'].shape)
    data['compliance'][:] = rng.uniform(0.25, 0.75, data['compliance'].shape)
    data['constraint_valid'][:] = True
    data['constraint_valid'][1::4, 0] = False
    data['compliance'][1::4, 0] = np.nan
    data['valid'][2::5, 4] = False
    data['position'][2::5, 4] = np.nan
    return data


@PRECISION
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('rounds', [0, 1, 4])
def test_shared(dtype, count, rounds):
    _check(_shared(dtype, count, rounds))


@PRECISION
def test_gradients(dtype):
    data = _shared(dtype, 1, 1)
    for elem, nodes in enumerate(data['tets']):
        reference = data['reference'][nodes].astype(float)
        points = data['position'][0, nodes]
        axes = data['material_axes'][elem]
        coefficients = data['contraction'][0, elem]
        expected, derivative = _numerical(reference, points, axes, coefficients)
        slopes = np.linalg.solve(reference[1:].T - reference[0, :, None], axes.T).T.astype(dtype)
        actual, gradient, defined = _constraints(points[None, None], slopes[None], coefficients[None, None])
        assert defined.all()
        _reference_compare('residual', actual[0, 0], expected, dtype)
        _reference_compare('gradient', gradient[0, 0], derivative, dtype)


@PRECISION
def test_hard_coupling(dtype):
    data = _reference_case(dtype)
    data['inv_mass'][:] = [0, 1, 1, 1, 0]
    data['position'][0, 1, 0] = 1.5
    result = _check(data)
    coefficients = np.array([0.25, 0.5])
    remaining = 0.5 / (1 + coefficients @ coefficients)
    _reference_compare('axial', result.position[0, 1, :1], np.array([1 + remaining]), dtype)
    _reference_compare('lateral', result.position[0, [2, 3], [1, 2]], 1 - coefficients * remaining, dtype)


@PRECISION
def test_singular_neighbor(dtype):
    data = _reference_case(dtype, rounds=2)
    data['reference'][4] = [1, 1, 0]
    data['position'][0, 1, 0] = 1.5
    expected = _reference(data)
    data['constraint_valid'][:] = True
    result = pbd_transverse_contraction(**data)
    np.testing.assert_array_equal(result.no_response, [[[False, False], [True, True]]])
    assert not result.bad_env.any()
    for field, actual, target in zip(result._fields[:5], result[:5], expected, strict=True):
        _reference_compare(field, actual, target, dtype)


@PRECISION
@pytest.mark.parametrize('mode', ['fixed', 'singular', 'dependent', 'collapsed'])
def test_no_response(dtype, mode):
    data = _reference_case(dtype, rounds=3)
    data['position'][0, 1, 0] = 1.5
    data['compliance'][:] = 0.25
    if mode == 'fixed':
        data['inv_mass'][:] = 0
        data['velocity'][:] = 1
    elif mode == 'singular':
        data['reference'][3] = [1, 1, 0]
    elif mode == 'dependent':
        data['inv_mass'][:] = [0, 1, 0, 0, 0]
        data['compliance'][:] = 0
    else:
        data['position'][0, 1] = 0
    with np.errstate(all='raise'):
        result = pbd_transverse_contraction(**data)
    np.testing.assert_array_equal(result.no_response, [[[True, True], [False, False]]])
    assert not result.bad_env.any()
    assert result.position.tobytes() == data['position'].tobytes()
    assert result.predicted_position.tobytes() == data['position'].tobytes()
    for value in result[2:5]:
        assert value.tobytes() == np.zeros_like(value).tobytes()


@PRECISION
@pytest.mark.parametrize('collapsed', [True, False])
def test_only_one_mobile_row(dtype, collapsed):
    data = _reference_case(dtype)
    data['inv_mass'][:] = [0, 0, 0, 1, 0]
    data['position'][0, 2, 1] = 0 if collapsed else 1.25
    data['position'][0, 3, 2] = 1.5
    data['compliance'][:] = 0.25
    result = pbd_transverse_contraction(**data)
    np.testing.assert_array_equal(result.no_response, [[[True, False], [False, False]]])
    np.testing.assert_array_equal(result.multiplier[0, 0], [0, -0.25])
    assert result.position[0, 3, 2] == 1.25 and result.velocity[0, 3, 2] == -0.5


@PRECISION
def test_bad_environment_isolation(dtype):
    data = _shared(dtype, 7, 3)
    good = _reference(data)
    data['inv_mass'][0, 3] = -1
    data['velocity'][1, 2] = np.inf
    data['contraction'][2, 0] = np.nan
    data['compliance'][3, 1] = -1
    with np.errstate(all='raise'):
        result = pbd_transverse_contraction(**data)
    np.testing.assert_array_equal(result.bad_env, np.arange(7) < 4)
    assert not result.no_response.any()
    for field, value, expected in zip(result._fields[:5], result[:5], good, strict=True):
        assert value[:4].tobytes() == np.zeros_like(value[:4]).tobytes()
        _reference_compare(field, value[4:], expected[4:], dtype)


@PRECISION
def test_empty(dtype):
    data = _reference_case(dtype)
    data['velocity'][:] = 0.25
    data['tets'] = data['tets'][:0]
    for field in ('contraction', 'compliance', 'constraint_valid'):
        data[field] = data[field][:, :0]
    _check(data)


@pytest.mark.parametrize('field,value', [('timestep', 0), ('iterations', True), ('iterations', -1),
                                         ('tets', np.array([[0, 1, 2, 5]])), ('material_axes', np.ones((2, 3, 3))),
                                         ('reference', np.full((5, 3), np.inf)), ('contraction', np.ones((1, 2, 3)))])
def test_invalid(field, value):
    data = _reference_case(np.float64)
    data[field] = value
    with pytest.raises(ValueError):
        pbd_transverse_contraction(**data)


def _kernel_case(case, count=None):
    if count is None:
        count = {'analytic': 1, 'tail': 129}.get(case, 7)
    rng = np.random.default_rng(167)
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [.25, .125, -1]], np.float32)
    cells = 2 if case in ('shared', 'tail', 'bad', 'zero_rounds') else int(case != 'empty')
    tets = np.array([[0, 1, 2, 3], [0, 1, 2, 4]], np.int32)[:cells]
    axes = np.array([[[.8, .6, 0], [-.6, .8, 0], [0, 0, 1]],
                     [[0, 0, -1], [1, 0, 0], [0, 1, 0]]], np.float32)[:cells]
    shape = (count, len(reference), 3)
    position = reference + rng.uniform(-.12, .12, shape).astype('f')
    velocity = rng.uniform(-.1, .1, shape).astype('f')
    acceleration = rng.uniform(-.04, .04, shape).astype('f')
    mass = rng.uniform(.5, 1.5, shape[:2]).astype('f')
    mass[::2, 0] = 0
    valid = np.ones_like(mass, bool)
    enabled = np.ones((count, cells), bool)
    contraction = rng.uniform(-.55, .7, (count, cells, 2)).astype('f')
    compliance = rng.uniform(.005, .08, contraction.shape).astype('f')
    rounds = 2
    if case == 'skew':
        reference[1:4] = [[1.2, .1, -.05], [0, .9, .25], [-.1, .25, 1.1]]
        axes[0] = [[0, 1, 0], [.6, 0, .8], [.8, 0, -.6]]
        compliance[::2, :, 0] = 0
    if case in ('analytic', 'collapsed', 'rank_one', 'singular'):
        axes = None
        position[:] = reference * np.array([1.25, .75, 1.125], np.float32)
        velocity.fill(0)
        acceleration.fill(0)
        contraction[:] = [.5, -.25]
        compliance.fill(0)
        mass.fill(1)
        if case == 'analytic':
            mass[:, :2] = 0
            rounds = 1
        elif case == 'collapsed':
            position[::2, 1] = 0
            contraction[::2, 0, 0] = 0
            position[1::2, 2] = 0
            mass[-1] = 0
        elif case == 'rank_one':
            mass.fill(0)
            mass[:, 1] = 1
            compliance[1::2, :, 1] = .1
        else:
            reference[3] = reference[1]
    if case == 'shared':
        rounds = 3
        enabled[2, 1] = False
        valid[3, 3] = False
        mass[4] = 0
    if case == 'bad':
        position[0, 1, 0] = np.nan
        velocity[1, 0, 2] = np.inf
        mass[2, 3] = -1
        contraction[3, 0, 0] = np.inf
        compliance[4, 1, 1] = -.1
        enabled[5, 1] = False
        compliance[5, 1, 1] = np.nan
        valid[6, 3] = False
        acceleration[6, 3] = np.nan
        contraction[6, 0] = np.nan
    if case == 'zero_rounds':
        rounds = 0
    return dict(timestep=np.float32(.37 if case == 'skew' else .5), position=position, velocity=velocity,
                acceleration=acceleration,
                inv_mass=mass, reference=reference, contraction=contraction, compliance=compliance, tets=tets,
                valid=valid, constraint_valid=enabled, iterations=rounds, material_axes=axes)


def _strain(data, result):
    nodes = data['tets']
    slopes = _reference_inverse(data['reference'], nodes).swapaxes(-1, -2)
    if data['material_axes'] is not None:
        slopes = data['material_axes'] @ slopes
    points = result.position[:, nodes]
    mapped = slopes @ (points[:, :, 1:] - points[:, :, :1])
    enabled = data['constraint_valid'] & data['valid'][:, nodes].all(axis=2) & ~result.bad_env[:, None]
    return np.where(enabled[..., None], np.sqrt((mapped * mapped).sum(axis=-1)) - 1, 0)


def _kernel_compare(data, actual):
    expected = reference_step(**data)
    fixed = ~data['valid'] | (data['inv_mass'] == 0) | expected.bad_env[:, None]
    inactive = ~data['constraint_valid'] | ~data['valid'][:, data['tets']].all(axis=2) | expected.bad_env[:, None]
    unchanged_env = (inactive[..., None] | expected.no_response).all(axis=(1, 2)) & (expected.multiplier == 0).all(
        axis=(1, 2))
    names = (*expected._fields, 'strain')
    for name, got, want in zip(names, actual, (*expected, _strain(data, expected)), strict=True):
        if want.dtype == bool:
            np.testing.assert_array_equal(got, want.astype(np.int32), strict=True)
            continue
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        assert np.isfinite(got).all()
        if name in names[:3]:
            assert got[fixed].tobytes() == want[fixed].tobytes(), name
        if name in ('position', 'reaction'):
            assert got[unchanged_env].tobytes() == want[unchanged_env].tobytes(), name
        if name == 'multiplier':
            unchanged = inactive[..., None] | (expected.no_response & (want == 0))
            assert got[unchanged].tobytes() == want[unchanged].tobytes()
        if name == 'reaction':
            assert got[~fixed].tobytes() == want[~fixed].tobytes()
        if not want.size:
            continue
        scale = 1 + np.abs(want.astype(float))
        if name == 'velocity':
            original = np.where(fixed[..., None], 0, data['position']).astype(float)
            scale = 1 + (np.abs(expected.position.astype(float)) + np.abs(original)) / data['timestep']
        ratio = np.abs(got.astype(float) - want) / (16 * np.finfo(np.float32).eps * scale)
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, index, got[index], want[index], ratio.max())


def _run(data, compile_batch=None):
    from neuron_sim.pbd.material.pbd_transverse_contraction import kernel as device
    kernel, state = device.prepare(**data)
    batches = []
    for batch, args in enumerate(kernel.batches(state)):
        output = kernel.simulate_batch(*args) if compile_batch is None else compile_batch(kernel, batch, args)
        assert len(output) == len(kernel.writes)
        assert all(tile.shape[:2] == (128, 1) for tile in output)
        rows = min(128, state.nenv - batch * 128)
        if batch and rows < 128:
            for tile, first in zip(output, batches[0], strict=True):
                np.testing.assert_array_equal(tile[rows:], np.broadcast_to(first[0], tile[rows:].shape))
        batches.append(output)
    assert len(batches) == (state.nenv + 127) // 128
    actual = [np.concatenate(parts)[:state.nenv, 0] for parts in zip(*batches, strict=True)]
    actual[6] = actual[6][:, 0, 0]
    for index in (3, 5, 7):
        actual[index] = actual[index][:, :len(data['tets'])]
    _kernel_compare(data, actual)
    return actual


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', CASES)
def test_projection(level, case, tmp_path, monkeypatch):
    data = _kernel_case(case)
    if level == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        tools = compiled_support.namespace()

        def compiled(kernel, batch, args):
            folder = tmp_path / str(batch)
            folder.mkdir()
            neff, outputs = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
            counts = tools['instruction_counts'](str(folder))
            assert counts['TENSOR_TENSOR'] > 0
            return outputs

        result = _run(data, compiled)
    else:
        result = _run(data)
    if case == 'analytic':
        np.testing.assert_array_equal(result[3][0, 0], [.125, -.0625])
        bound = 16 * np.finfo(np.float32).eps
        np.testing.assert_allclose(result[7][0, 0], [.25, -.125, .0625], atol=bound, rtol=bound)
    elif case == 'bad':
        np.testing.assert_array_equal(result[6], [1, 1, 1, 1, 1, 0, 0])
    elif case == 'rank_one':
        assert result[5][::2].all() and not result[5][1::2].any()
    elif case == 'collapsed':
        np.testing.assert_array_equal(result[5][:2, 0], [[0, 1], [1, 0]])


@pytest.mark.simulator
def test_nki_runtime_frame():
    from neuron_sim.pbd.material.pbd_transverse_contraction import kernel as device
    data = _kernel_case('rotated')
    kernel, state = device.prepare(**data)
    first = kernel.simulate_batch(*next(kernel.batches(state)))
    data['material_axes'] = np.eye(3, dtype='f')[None]
    state.material_axes = np.broadcast_to(data['material_axes'], state.material_axes.shape)
    second = kernel.simulate_batch(*next(kernel.batches(state)))
    assert not np.array_equal(first[3], second[3])
    actual = [tile[:state.nenv, 0] for tile in second]
    actual[6] = actual[6][:, 0, 0]
    _kernel_compare(data, actual)
    public = device.pbd_transverse_contraction(**data)
    for field, result in zip(public, actual[:7], strict=True):
        np.testing.assert_array_equal(field, result.astype(field.dtype), strict=True)
