"""Independent affine interpolation, active-set solves and analytic PBD cases, then the kernel against the reference.

The kernel cases exercise runtime KKT selection on NKI and on the trn2 compiler simulator.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.pbd.material.pbd_principal_limits import reference as numpy_ref
from neuron_sim.pbd.material.pbd_principal_limits.reference import _strain_gradients, pbd_principal_limits
from neuron_sim.pbd.material.pbd_tet_shear.reference import _reference_inverse
from tests.support import compiled

PRECISION = pytest.mark.parametrize('dtype', [np.float32, np.float64])
CASES = ('mixed', 'coupled', 'switch', 'release', 'rank', 'rigid', 'isolation', 'shared', 'permuted', 'tail', 'predict')


def _reference_case(dtype, count=1, rounds=1):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], dtype)
    position = np.tile(reference, (count, 1, 1))
    limits = np.full((count, 2, 3), 0.125, dtype)
    return dict(position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                reference=reference, inv_mass=np.ones((count, 5), dtype), lower=-limits, upper=limits,
                compliance=np.zeros_like(limits), tets=np.array([[0, 1, 2, 3], [0, 1, 2, 4]]),
                valid=np.ones((count, 5), bool), constraint_valid=np.tile([True, False], (count, 1)),
                iterations=rounds, timestep=0.5)


def _affine(reference, points, axes):
    system = np.column_stack((reference, np.ones(4)))
    mapped = axes @ np.linalg.solve(system, points)[:3]
    strain = np.array([(direction @ direction - 1) / 2 for direction in mapped])
    basis = axes @ np.linalg.inv(system)[:3]
    return strain, np.array([np.outer(row, direction) for row, direction in zip(basis, mapped, strict=True)])


def _solve(matrix, strain, low, high, alpha, old):
    side = (strain < low).astype(int) - (strain > high).astype(int)
    for _ in range(10):
        active = np.flatnonzero(side)
        new = np.zeros(3)
        target = np.where(side > 0, low, high)
        rhs = target - strain + matrix @ old
        block = matrix[np.ix_(active, active)] + np.diag(alpha[active])
        new[active] = np.linalg.solve(block, rhs[active])
        trial = strain + matrix @ (new - old)
        next_side = np.where(side * new > 0, side, 0)
        next_side[(side == 0) & (trial < low)] = 1
        next_side[(side == 0) & (trial > high)] = -1
        if np.array_equal(side, next_side):
            return new
        side = next_side
    raise AssertionError('reference active set did not settle')


def _reference(data):
    original = data['position'].astype(float)
    dt = float(data['timestep'])
    predicted = np.zeros_like(original)
    projected = np.zeros_like(original)
    speed = np.zeros_like(original)
    reaction = np.zeros_like(original)
    multipliers = np.zeros(data['lower'].shape)
    for env, weights in enumerate(data['inv_mass'].astype(float)):
        valid = data['valid'][env]
        moving = valid & (weights > 0)
        predicted[env, valid] = original[env, valid]
        for node in np.flatnonzero(moving):
            predicted[env, node] += dt * (data['velocity'][env, node].astype(float)
                                          + dt * data['acceleration'][env, node].astype(float))
        current = projected[env]
        current[:] = predicted[env]
        for _ in range(data['iterations']):
            load = np.zeros_like(current)
            counts = np.zeros(len(current))
            blocks = []
            for elem, nodes in enumerate(data['tets']):
                if not data['constraint_valid'][env, elem] or not valid[nodes].all():
                    continue
                axes = data['material_axes'][elem].astype(float) if 'material_axes' in data else np.eye(3)
                strain, gradient = _affine(data['reference'][nodes], current[nodes], axes)
                matrix = sum(weights[node] * (grad @ grad.T)
                             for node, grad in zip(nodes, gradient.transpose(1, 0, 2), strict=True))
                old = multipliers[env, elem]
                new = _solve(matrix, strain, data['lower'][env, elem], data['upper'][env, elem],
                             data['compliance'][env, elem].astype(float) / dt**2, old)
                counts[nodes] += np.any(np.diag(matrix) > 0)
                blocks.append((nodes, gradient, old, new))
            # Each tet's block change is scaled by the reciprocal of the largest count of enabled tets with a
            # response (binding or not) among its nodes, for the multipliers and the loads alike: the plain sum
            # over-shoots a node with several tets, which diverges on a mesh, and scaling only the motion would
            # soften a compliant block.
            for nodes, gradient, old, new in blocks:
                change = (new - old) / max(counts[nodes].max(), 1)
                for axis in range(3):
                    load[nodes] += change[axis] * gradient[axis]
                old += change
            current[moving] += weights[moving, None] * load[moving]
            reaction[env, ~moving] -= load[~moving] / dt**2
        speed[env, moving] = (current[moving] - original[env, moving]) / dt
    return predicted, projected, speed, multipliers, reaction


def _reference_check(data):
    before = {key: value.tobytes() for key, value in data.items() if isinstance(value, np.ndarray)}
    expected = _reference(data)
    result = pbd_principal_limits(**data)
    for key, snapshot in before.items():
        assert data[key].tobytes() == snapshot
    dtype = data['position'].dtype
    assert not result.bad_env.any() and not result.no_response.any()
    assert result.bad_env.shape == (len(data['position']),) and result.bad_env.dtype == bool
    assert result.no_response.shape == data['constraint_valid'].shape and result.no_response.dtype == bool
    for field, actual, target in zip(result._fields[:5], result[:5], expected, strict=True):
        assert actual.shape == target.shape and actual.dtype == dtype
        ratio = np.abs(actual.astype(float) - target) / (16 * np.finfo(dtype).eps * (1 + np.abs(target)))
        assert np.all(ratio <= 1), (field, ratio.max())
    static = ~data['valid'] | (data['inv_mass'] == 0)
    for actual, target in zip(result[:3], expected[:3], strict=True):
        assert actual[static].tobytes() == target[static].astype(dtype).tobytes()
    return result


@PRECISION
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('rounds', [0, 1, 4])
def test_shared(dtype, count, rounds):
    data = _reference_case(dtype, count, rounds)
    rng = np.random.default_rng(513)
    data['reference'][2, 0] = 0.25
    data['reference'][3, :2] = [-0.125, 0.25]
    data['material_axes'] = np.array([[[0.8, 0.6, 0], [-0.6, 0.8, 0], [0, 0, 1]], np.eye(3)], dtype)
    data['position'][:] = data['reference'] @ np.array([[1.4, 0.3, 0], [0, 0.65, 0.2], [0.2, 0, 1.25]])
    for field in ('velocity', 'acceleration'):
        data[field][:] = rng.uniform(-0.08, 0.08, data[field].shape)
    data['inv_mass'][:] = [0.5, 0, 1.25, 0.75, 2]
    data['compliance'][:] = rng.uniform(0.25, 0.75, data['lower'].shape)
    data['constraint_valid'][:] = True
    data['constraint_valid'][1::4, 0] = False
    data['compliance'][1::4, 0] = np.nan
    data['valid'][2::5, 4] = False
    data['position'][2::5, 4] = np.nan
    _reference_check(data)


@pytest.mark.parametrize('element', [0, 1])
def test_gradient_difference(element):
    data = _reference_case(np.float64)
    reference = data['reference']
    reference[1, 1] = -0.25
    reference[2, 2] = 0.5
    nodes = data['tets'][element]
    points = reference[nodes] @ np.array([[1.5, 0.25, 0.125], [-0.25, 0.5, 0], [0, 0.25, 1]])
    axes = np.array([[0.6, 0.8, 0], [-0.8, 0.6, 0], [0, 0, 1]])
    slopes = axes @ _reference_inverse(reference, nodes[None]).swapaxes(1, 2)
    strain, gradients = _strain_gradients(points[None, None], slopes)
    expected, _ = _affine(reference[nodes], points, axes)
    np.testing.assert_allclose(strain[0, 0], expected, atol=16 * np.finfo(float).eps, rtol=0)
    for node, coord in np.ndindex(4, 3):
        shift = np.zeros_like(points)
        shift[node, coord] = 0.125
        plus, _ = _affine(reference[nodes], points + shift, axes)
        minus, _ = _affine(reference[nodes], points - shift, axes)
        np.testing.assert_allclose(gradients[0, 0, :, node, coord], (plus - minus) / 0.25,
                                   atol=16 * np.finfo(float).eps, rtol=0)


@PRECISION
def test_joint_mixed_bounds(dtype):
    data = _reference_case(dtype)
    data['position'][0, 1:4] = [[1.5, 0.25, 0.125], [0.125, 0.5, 0], [0.375, 0, 1.25]]
    data['compliance'][0, 0] = [0, 0.125, 0.25]
    data['inv_mass'][0, 3] = 0
    result = _reference_check(data)
    np.testing.assert_array_equal(np.sign(result.multiplier[0, 0]), [-1, 1, -1])
    assert np.linalg.norm(result.reaction) > 0


@PRECISION
def test_rotation_covariance(dtype):
    data = _reference_case(dtype, rounds=3)
    data['timestep'] = 0.25
    data['position'][0, 1:4] = [[1.5, 0.25, 0], [0.25, 0.5, 0.25], [0.5, 0, 1.25]]
    data['inv_mass'][0, 2] = 0
    data['compliance'][:] = 0.25
    data['velocity'][0, 0] = [0.25, 0, 0.5]
    data['acceleration'][0, 3] = [0, -1, 0.5]
    baseline = _reference_check(data)
    rotation = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype)
    for field in ('position', 'velocity', 'acceleration'):
        data[field] = data[field] @ rotation
    rotated = _reference_check(data)
    for field in ('position', 'velocity', 'reaction'):
        np.testing.assert_allclose(getattr(rotated, field), getattr(baseline, field) @ rotation,
                                   rtol=16 * np.finfo(dtype).eps, atol=16 * np.finfo(dtype).eps)


@PRECISION
def test_rank_deficient_feasible_subset(dtype):
    data = _reference_case(dtype)
    data['inv_mass'][0, 1:] = 0
    data['position'][0, 1:4] = [[2, 0, 0], [2, 0, 0], [0, 0, 0]]
    data['upper'][0, 0, 1] = 0.25
    result = pbd_principal_limits(**data)
    assert not result.no_response.any() and not result.bad_env.any()
    np.testing.assert_array_equal(result.multiplier[0, 0], [-0.34375, 0, 0])
    np.testing.assert_array_equal(result.position[0, 0], [0.6875, 0, 0])
    np.testing.assert_array_equal(result.reaction[0, 1], [2.75, 0, 0])
    assert not result.reaction[0, 2:].any()


@PRECISION
def test_coupling_releases_violated_axis(dtype):
    data = _reference_case(dtype)
    data['position'][0, 1:3] = [[1.5, 0, 0], [1, 0.625, 0]]
    result = _reference_check(data)
    assert result.multiplier[0, 0, 0] < 0
    assert result.multiplier[0, 0, 1] == 0


@PRECISION
def test_release_previous_multiplier(dtype):
    data = _reference_case(dtype, rounds=2)
    data['position'][0, 1, 0] = 1.5
    data['inv_mass'][0, 0] = 0
    data['constraint_valid'][:] = True
    data['lower'][:] = -0.4
    # Both tets share their free nodes (count 2), so each block takes half its change: the looser upper bound of
    # tet 0 binds in the first round and is released in the second, once the move toward tet 1's tighter bound
    # clears it; the release is a half step back toward zero, so the multiplier halves, exactly, keeping its side.
    data['upper'][0, 0] = 0.5
    data['iterations'] = 1
    first = _reference_check(data)
    assert first.multiplier[0, 0, 0] < 0 and first.multiplier[0, 1, 0] < 0
    data['iterations'] = 2
    result = _reference_check(data)
    np.testing.assert_array_equal(result.multiplier[0, 0], first.multiplier[0, 0] / 2)
    assert result.multiplier[0, 1, 0] < 0
    assert result.position[0, 1, 0] > 1


@PRECISION
@pytest.mark.parametrize('kind', ['rotation', 'exact', 'empty', 'disabled'])
def test_inactive(dtype, kind):
    data = _reference_case(dtype, rounds=3)
    if kind == 'rotation':
        data['position'][:] = data['reference'] @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]) + [2, 3, 4]
    elif kind == 'exact':
        data['position'][0, 1, 0] = 1.5
        data['upper'][0, 0, 0] = 0.625
        data['position'][0, 2, 1] = 0.5
        data['lower'][0, 0, 1] = -0.375
    elif kind == 'empty':
        for field in ('lower', 'upper', 'compliance', 'constraint_valid'):
            data[field] = data[field][:, :0]
        data['tets'] = data['tets'][:0]
    else:
        data['position'] *= 2
        data['constraint_valid'][:] = False
        data['lower'][:] = np.nan
    result = _reference_check(data)
    assert result.position.tobytes() == data['position'].tobytes()
    assert not any(array.any() for array in result[2:])


@PRECISION
@pytest.mark.parametrize('kind', ['fixed', 'singular', 'collapsed', 'inconsistent'])
def test_no_response(dtype, kind):
    data = _reference_case(dtype, rounds=2)
    data['position'] *= 2
    if kind == 'fixed':
        data['inv_mass'][:] = 0
        data['compliance'][:] = 1
    elif kind == 'singular':
        data['reference'][3] = data['reference'][1]
    elif kind == 'collapsed':
        data['position'][:] = 3
    else:
        data['inv_mass'][0, 1:] = 0
        data['position'][0, 1:4] = [[2, 0, 0], [0.5, 0, 0], [0, 0, 0]]
    result = pbd_principal_limits(**data)
    np.testing.assert_array_equal(result.no_response, [[True, False]])
    assert result.position.tobytes() == data['position'].tobytes()
    assert not any(array.any() for array in (*result[2:5], result.bad_env))


@PRECISION
def test_compliance_restores_rank(dtype):
    data = _reference_case(dtype)
    data['inv_mass'][0, 1:] = 0
    data['position'][0, 1:4] = [[2, 0, 0], [0.5, 0, 0], [0, 0, 1]]
    data['compliance'][:] = 0.25
    result = _reference_check(data)
    assert result.multiplier[0, 0, 0] < 0 < result.multiplier[0, 0, 1]


@PRECISION
def test_bad_environment_isolation(dtype):
    data = _reference_case(dtype, 129, 3)
    data['position'][:, 1, 0] = np.linspace(1.25, 2, 129)
    good = _reference_check(data)
    data['position'][1, 0, 0] = np.nan
    data['inv_mass'][4, 0] = -1
    data['upper'][64, 0, 1] = -1
    data['compliance'][127, 0, 2] = np.inf
    bad = np.isin(np.arange(129), [1, 4, 64, 127])
    with np.errstate(all='raise'):
        mixed = pbd_principal_limits(**data)
    np.testing.assert_array_equal(mixed.bad_env, bad)
    for actual, expected in zip(mixed[:-1], good[:-1], strict=True):
        assert actual[~bad].tobytes() == expected[~bad].tobytes()
        assert not actual[bad].any()


def _kernel_case(name):
    count = 129 if name == 'tail' else (1 if name in ('mixed', 'coupled', 'release') else 7)
    rounds = {'predict': 0, 'release': 2, 'shared': 3, 'permuted': 3, 'tail': 2}.get(name, 1)
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], np.float32)
    nodes = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
    position = np.tile(reference, (count, 1, 1))
    velocity, acceleration = np.zeros_like(position), np.zeros_like(position)
    mass = np.ones(position.shape[:2], np.float32)
    valid = np.ones_like(mass, bool)
    enabled = np.tile([True, False], (count, 1))
    upper = np.full((count, 2, 3), 0.125, np.float32)
    lower, compliance = -upper, np.zeros_like(upper)
    axes = None
    if name == 'mixed':
        position[0, 1:4] = [[1.5, 0.25, 0.125], [0.125, 0.5, 0], [0.375, 0, 1.25]]
        mass[0, 3] = 0
        compliance[0, 0] = [0, 0.125, 0.25]
    elif name == 'coupled':
        position[0, 1:3] = [[1.5, 0, 0], [1, 0.625, 0]]
    elif name == 'switch':
        position[:, 1, 0] = [0.5, 1, 1.5, 1.5, 1.5, 0.5, 0.5]
        upper[3, 0, 0] = 0.625
        lower[4, 0, 0], upper[4, 0, 0] = 0.75, 1
        lower[5, 0, 0] = -0.375
        lower[6, 0, 0], upper[6, 0, 0] = -0.5, -0.45
    elif name == 'release':
        enabled[:] = True
        mass[0, 0] = 0
        position[0, 1, 0] = 1.5
        lower[:] = -0.4
        upper[0, 0] = 0.5
    elif name == 'rank':
        mass[:, 1:] = 0
        position[:, 1:4] = [[2, 0, 0], [2, 0, 0], [0, 0, 0]]
        upper[0, 0, 1] = 0.25
        position[1:, 2, 0] = 0.5
        compliance[2:, 0, :2] = np.linspace(0.125, 0.75, 5)[:, None]
    elif name == 'rigid':
        position *= 2
        reference[3] = reference[1]
        enabled[:] = True
        mass[::2] = 0
        position[1] = 3
        enabled[3] = False
    elif name == 'isolation':
        position[:, 1, 0] = 1.375
        position[0, 1, 1] = np.nan
        mass[1, 0] = -1
        upper[2, 0, 0] = -2
        compliance[3, 0, 1] = np.inf
        velocity[4, 0, 2] = -np.inf
        compliance[5, 0, 2] = -0.1
        lower[:, 1] = np.nan
    else:
        rng = np.random.default_rng(151)
        reference[2, 0] = 0.25
        reference[3, :2] = [-0.125, 0.25]
        axes = np.array([[[0.8, 0.6, 0], [-0.6, 0.8, 0], [0, 0, 1]], np.eye(3)], np.float32)
        position[:] = reference @ np.array([[1.4, 0.3, 0], [0, 0.65, 0.2], [0.2, 0, 1.25]], np.float32)
        velocity[:] = rng.uniform(-0.08, 0.08, velocity.shape)
        acceleration[:] = rng.uniform(-0.08, 0.08, acceleration.shape)
        mass[:] = [0.5, 0, 1.25, 0.75, 2]
        compliance[:] = rng.uniform(0.25, 0.75, lower.shape)
        enabled[:] = True
        enabled[1::4, 0] = False
        compliance[1::4, 0] = np.nan
        valid[2::5, 4] = False
        position[2::5, 4] = np.nan
        if name == 'tail':
            position[-1, 1, 0] = 1.875
            acceleration[127, 1, 0] = np.nan
        if name == 'permuted':
            order = [3, 0, 4, 2, 1]
            reference = reference[order]
            nodes = np.argsort(order)[nodes[::-1, [2, 0, 3, 1]]]
            axes = axes[::-1, [2, 0, 1]]
            position, velocity, acceleration, mass, valid = (
                field[::-1, order] for field in (position, velocity, acceleration, mass, valid))
            enabled = enabled[::-1, ::-1]
            lower, upper, compliance = (field[::-1, ::-1, [2, 0, 1]] for field in (lower, upper, compliance))
    return dict(timestep=0.5, position=position, velocity=velocity, acceleration=acceleration, inv_mass=mass,
                reference=reference, lower=lower, upper=upper, compliance=compliance, tets=nodes, valid=valid,
                constraint_valid=enabled, iterations=rounds, material_axes=axes)


def _kernel_check(name, data, result):
    expected = numpy_ref.pbd_principal_limits(**data)
    assert result._fields == expected._fields
    for field, actual, target in zip(expected._fields, result, expected, strict=True):
        assert actual.shape == target.shape and actual.dtype == target.dtype
        if target.dtype == np.bool_:
            np.testing.assert_array_equal(actual, target, err_msg=field)
            continue
        assert np.isfinite(actual).all()
        reference = target.astype(np.float64)
        ratio = np.abs(actual - reference) / ((1 + np.abs(reference)) * 2.**-19)
        where = np.unravel_index(ratio.argmax(), ratio.shape)
        report = f'{name} {field} limit_fraction={ratio.max():.9g} at {tuple(map(int, where))}'
        assert ratio.max() <= 1, report
        enabled = data['constraint_valid'] & data['valid'][:, data['tets']].all(axis=2)
        exact = expected.bad_env | (expected.no_response | ~enabled).all(axis=1)
        assert actual[exact].tobytes() == target[exact].tobytes()
        if field in ('position', 'predicted_position', 'velocity'):
            fixed = (data['inv_mass'] == 0) | ~data['valid']
            assert actual[fixed].tobytes() == target[fixed].tobytes()
        if field == 'multiplier':
            assert actual[expected.no_response].tobytes() == target[expected.no_response].tobytes()
            np.testing.assert_array_equal(np.sign(actual), np.sign(target))
    if name == 'mixed':
        np.testing.assert_array_equal(np.sign(result.multiplier[0, 0]), [-1, 1, -1])
        assert result.reaction.any()
    elif name == 'coupled':
        assert result.multiplier[0, 0, 0] < 0 and result.multiplier[0, 0, 1] == 0
    elif name == 'switch':
        np.testing.assert_array_equal(np.sign(result.multiplier[:, 0, 0]), [1, 0, -1, 0, 1, 0, -1])
    elif name == 'release':
        # Released in round two: a half step (both tets share their free nodes) back toward zero halves the
        # first round's multiplier (the reference's, within the kernel bound above), which keeps its side.
        first = numpy_ref.pbd_principal_limits(**dict(data, iterations=1)).multiplier[0, 0, 0].astype(float)
        assert first < 0 and not result.multiplier[0, 0, 1:].any()
        assert abs(result.multiplier[0, 0, 0] - first / 2) <= (1 + abs(first / 2)) * 2.**-19
        assert result.multiplier[0, 1, 0] < 0 and result.position[0, 1, 0] > 1
    elif name == 'rank':
        np.testing.assert_array_equal(result.no_response[:, 0], [False, True, False, False, False, False, False])
        assert np.all(result.multiplier[2:, 0, :2] != 0)
    elif name == 'isolation':
        assert result.bad_env[:6].all() and not result.bad_env[-1]
    elif name == 'tail':
        assert result.bad_env[127] and not result.bad_env[128]
        assert not np.array_equal(result.position[128], result.position[0])


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
def test_nki(name):
    from neuron_sim.pbd.material.pbd_principal_limits import kernel
    from neuron_sim.runtime import executor
    data = _kernel_case(name)
    before = {key: value.tobytes() for key, value in data.items() if isinstance(value, np.ndarray)}
    with patch.object(numpy_ref, 'pbd_principal_limits', side_effect=AssertionError('host fallback')), \
            patch.object(executor, 'launch', wraps=executor.launch) as launched:
        result = kernel.pbd_principal_limits(**data)
        assert launched.call_count == (len(data['position']) + 127) // 128
    assert all(data[key].tobytes() == value for key, value in before.items())
    _kernel_check(name, data, result)


def _lattice(cells=(6, 3, 2), spacing=0.25):
    """Voxel lattice split into six positive tetrahedra per voxel: reference (P,3) and tets (T,4)."""
    index = np.arange(np.prod(np.add(cells, 1))).reshape(np.add(cells, 1))
    grid = np.stack(np.meshgrid(*(np.arange(n + 1) for n in cells), indexing='ij'), -1).reshape(-1, 3)
    reference = (grid * spacing).astype(np.float32)
    tets = []
    for i, j, k in np.ndindex(*cells):
        corner = [index[i + (bit & 1), j + (bit >> 1 & 1), k + (bit >> 2 & 1)] for bit in range(8)]
        for first, second in ((1, 3), (1, 5), (2, 3), (2, 6), (4, 5), (4, 6)):
            tets.append((corner[0], corner[first], corner[second], corner[7]))
    tets = np.array(tets, np.int32)
    points = reference[tets].astype(float)
    volume = np.einsum('ij,ij->i', np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]),
                       points[:, 3] - points[:, 0])
    tets[volume < 0] = tets[volume < 0][:, [0, 2, 1, 3]]
    return reference, tets


def _mesh_case(elements, count=3, rounds=2):
    reference, tets = _lattice()
    tets = tets[:elements]
    rng = np.random.default_rng(31)
    position = (reference + rng.uniform(-0.04, 0.04, (count, *reference.shape))).astype(np.float32)
    mass = np.ones(position.shape[:2], np.float32)
    mass[:, reference[:, 0] == 0] = 0
    shape = (count, len(tets), 3)
    upper = np.full(shape, 0.02, np.float32)
    compliance = np.zeros(shape, np.float32)
    compliance[1::2] = 1e-3
    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=mass, reference=reference, lower=-upper,
                upper=upper, compliance=compliance, tets=tets, valid=np.ones_like(mass, bool),
                constraint_valid=np.ones(shape[:2], bool), iterations=rounds)


@pytest.mark.simulator
def test_chunked_capacity():
    """200 tetrahedra do not fit one partition's SBUF at once; build solves each round's blocks in chunks."""
    pytest.importorskip('nki')
    from neuron_sim.runtime import conv
    from neuron_sim.pbd.material.pbd_principal_limits import kernel
    data = _mesh_case(200)
    particles = len(data['reference'])
    with pytest.raises(conv.CapacityError):
        kernel._emit(data['tets'], particles, data['iterations'], 1, None)
    assert kernel.build(data['tets'], particles, data['iterations']).sbuf_peak <= conv.CAPACITY


@pytest.mark.simulator
def test_nki_chunked_mesh():
    """A 200-tet lattice solved in chunks against the reference; bounds bind and blocks share nodes."""
    from neuron_sim.pbd.material.pbd_principal_limits import kernel
    data = _mesh_case(200)
    result = kernel.pbd_principal_limits(**data)
    _kernel_check('chunked', data, result)
    assert (result.multiplier != 0).mean() > 0.25 and not result.no_response.any()


@pytest.mark.simulator
def test_nki_empty_constraints():
    from neuron_sim.pbd.material.pbd_principal_limits import kernel
    data = _kernel_case('shared')
    for field in ('lower', 'upper', 'compliance', 'constraint_valid'):
        data[field] = data[field][:, :0]
    for field in ('material_axes', 'tets'):
        data[field] = data[field][:0]
    result = kernel.pbd_principal_limits(**data)
    for actual, target in zip(result, numpy_ref.pbd_principal_limits(**data), strict=True):
        np.testing.assert_array_equal(actual, target, strict=True)


@pytest.mark.simulator
def test_nki_reject_diagonal_only(monkeypatch):
    from neuron_sim.pbd.material.pbd_principal_limits import kernel
    original = kernel._geometry

    def uncoupled(cx, *args):
        strain, gradients, response = original(cx, *args)
        for row in range(3):
            for col in range(3):
                if row != col:
                    tile = response[row][col]
                    cx.issue('fill', tile, tile, 0.)
        return strain, gradients, response

    monkeypatch.setattr(kernel, '_geometry', uncoupled)
    data = _kernel_case('coupled')
    result = kernel.pbd_principal_limits(**data)
    with pytest.raises(AssertionError, match='limit_fraction'):
        _kernel_check('coupled', data, result)


@pytest.mark.compiled
@pytest.mark.parametrize('name', CASES)
def test_trn2(name, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.pbd.material.pbd_principal_limits import kernel
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    helper = compiled.namespace()
    data = _kernel_case(name)
    count = len(data['position'])
    program = kernel.build(data['tets'], len(data['reference']), data['iterations'])
    assert program.writes == numpy_ref.PrincipalLimitsStep._fields and 0 < program.sbuf_peak <= _conv.CAPACITY
    packed = SimpleNamespace(nenv=count, **data)
    packed.timestep = np.full((count, 3), data['timestep'], np.float32)
    packed.reference = np.broadcast_to(data['reference'], data['position'].shape)
    axes = np.eye(3, dtype=np.float32) if data['material_axes'] is None else data['material_axes']
    packed.material_axes = np.broadcast_to(axes, (count, len(data['tets']), 3, 3))
    batches = []
    for index, args in enumerate(program.batches(packed)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = helper['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                               simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        counts = helper['instruction_counts'](str(folder))
        assert counts['TENSOR_TENSOR'] > 0 and counts['COPY_PREDICATED'] > 0
        assert len(outputs) == 7
        for tile in outputs[5:]:
            assert tile.dtype == np.int32 and np.isin(tile, [0, 1]).all()
        batches.append(outputs)
    assert len(batches) == (count + 127) // 128
    fields = [np.concatenate(parts)[:count, 0] for parts in zip(*batches, strict=True)]
    result = kernel.PrincipalLimitsStep(*fields[:5], fields[5][..., 0].astype(bool), fields[6][:, 0, 0].astype(bool))
    _kernel_check(name, data, result)
