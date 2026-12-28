"""Dense Jacobian replay and closed forms for centroid projection, then both NKI execution levels compared
with the float32 centroid solver.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_region_centroid.reference import pbd_region_centroid
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _case(dtype, environments=1):
    rng = np.random.default_rng(29)
    shape = (environments, 5)
    membership = np.array([[1, 1, 1, 0, 0], [0, 1, 1, 1, 1], [0, 0, 0, 0, 0]], bool)
    regions = (environments, len(membership), 3)
    fixed = np.zeros(shape, bool)
    fixed[:, 1] = True
    valid = np.ones(shape, bool)
    valid[::2, 4] = False
    return dict(timestep=dtype(0.5), position=rng.uniform(-1, 1, (*shape, 3)).astype(dtype),
                velocity=rng.uniform(-0.5, 0.5, (*shape, 3)).astype(dtype),
                acceleration=rng.uniform(-1, 1, (*shape, 3)).astype(dtype),
                mass=rng.uniform(0.5, 3, shape).astype(dtype), membership=membership,
                target=rng.uniform(-1, 1, regions).astype(dtype),
                compliance=rng.uniform(0.125, 0.75, regions).astype(dtype),
                fixed=fixed, valid=valid, iterations=3)


def _dense(timestep, position, velocity, acceleration, mass, membership, target, compliance, fixed, valid, iterations):
    dt = float(timestep)
    moving = valid & ~fixed
    predicted = np.where(valid[..., None], position, 0).astype(float)
    predicted[moving] += dt * (velocity[moving].astype(float) + dt * acceleration[moving].astype(float))
    final = predicted.copy()
    center = np.zeros(target.shape)
    error = np.zeros_like(center)
    multiplier = np.zeros_like(center)
    reaction = np.zeros_like(final)
    magnitude = np.zeros_like(final)
    inactive = np.ones(target.shape[:2], bool)
    for env, points in enumerate(final):
        inverse = np.zeros(points.size)
        for node in np.flatnonzero(moving[env]):
            inverse[3 * node:3 * node + 3] = 1 / float(mass[env, node])
        metric = np.diag(inverse)
        jacobian = np.zeros((3 * len(membership), points.size))
        rows = []
        for region, members in enumerate(membership):
            nodes = np.flatnonzero(members & valid[env])
            if not len(nodes):
                continue
            total = sum(float(mass[env, node]) for node in nodes)
            block = jacobian[3 * region:3 * region + 3]
            for node in nodes:
                block[:, 3 * node:3 * node + 3] = np.eye(3) * (float(mass[env, node]) / total)
            rows.append(region)
            inactive[env, region] = not moving[env, nodes].any()
        system = jacobian @ metric @ jacobian.T
        # A region's change is scaled by the reciprocal of the largest solved-region count among its mobile members,
        # for the multiplier, the reaction and the motion alike: the plain sum over-shoots a node with several
        # regions, which diverges on a mesh, and scaling only the motion would soften a compliant region.
        counts = np.zeros(len(points))
        for region in np.flatnonzero(~inactive[env]):
            counts[membership[region] & moving[env]] += 1
        for _ in range(iterations):
            change = np.zeros_like(multiplier[env])
            for region in np.flatnonzero(~inactive[env]):
                axes = slice(3 * region, 3 * region + 3)
                softness = np.diag(compliance[env, region].astype(float)) / dt**2
                rhs = target[env, region] - jacobian[axes] @ points.ravel() - softness @ multiplier[env, region]
                share = counts[membership[region] & moving[env]].max()
                change[region] = np.linalg.solve(system[axes, axes] + softness, rhs) / share
            points += (metric @ jacobian.T @ change.ravel()).reshape(points.shape)
            multiplier[env] += change
        center[env] = (jacobian @ points.ravel()).reshape(-1, 3)
        error[env, rows] = center[env, rows] - target[env, rows]
        supports = fixed[env] & valid[env]
        terms = -jacobian.T * multiplier[env].ravel() / dt**2
        reaction[env, supports] = terms.sum(axis=1).reshape(points.shape)[supports]
        magnitude[env, supports] = abs(terms).sum(axis=1).reshape(points.shape)[supports]
    recovered = np.zeros_like(final)
    recovered[moving] = (final[moving] - position[moving]) / dt
    return (predicted, final, recovered, center, error, multiplier, reaction, inactive), magnitude


def _compare(actual, reference, scale=None):
    if scale is None:
        scale = 1 + abs(reference)
    ratio = abs(actual - reference) / (16 * np.finfo(actual.dtype).eps * scale)
    assert ratio.max(initial=0) <= 1


def _check(inputs):
    snapshots = {key: value.copy() for key, value in inputs.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        expected, magnitude = _dense(**inputs)
        result = pbd_region_centroid(**inputs)
    for key, original in snapshots.items():
        np.testing.assert_array_equal(inputs[key], original, strict=True)
    dtype = inputs['position'].dtype
    for name, actual, reference in zip(result._fields[:-1], result[:-1], expected[:-1], strict=True):
        assert actual.shape == reference.shape and actual.dtype == dtype
        scale = None
        if name == 'support_reaction':
            scale = max(1, inputs['iterations']) * (1 + magnitude)
        _compare(actual, reference, scale)
    np.testing.assert_array_equal(result.no_response, expected[-1], strict=True)
    valid, fixed = inputs['valid'], inputs['fixed']
    for positions in (result.predicted_position, result.position):
        assert positions[fixed & valid].tobytes() == inputs['position'][fixed & valid].tobytes()
        np.testing.assert_array_equal(positions[~valid], 0)
    np.testing.assert_array_equal(result.velocity[~valid | fixed], 0)
    np.testing.assert_array_equal(result.support_reaction[~valid | ~fixed], 0)
    np.testing.assert_array_equal(result.multiplier[result.no_response], 0)
    return result


@pytest.mark.parametrize('environments', [1, 7, 129])
@pytest.mark.parametrize('rounds', [0, 1, 5])
def test_overlap(dtype, environments, rounds):
    inputs = _case(dtype, environments)
    inputs['iterations'] = rounds
    inputs['fixed'][2::4, 2] = True
    inputs['valid'][3::5, :3] = False
    inputs['position'][~inputs['valid']] = np.nan
    inputs['mass'][~inputs['valid']] = np.nan
    inputs['target'][:, 2] = np.nan
    inputs['compliance'][:, 2] = np.nan
    result = _check(inputs)
    np.testing.assert_array_equal(result.centroid[:, 2], 0)
    np.testing.assert_array_equal(result.error[:, 2], 0)
    if not rounds:
        np.testing.assert_array_equal(result.position, result.predicted_position)
        np.testing.assert_array_equal(result.multiplier, 0)


def _single(dtype):
    inputs = _case(dtype)
    inputs['membership'][1:] = False
    inputs['fixed'][:] = False
    inputs['position'][:] = 0
    inputs['position'][0, 2] = [2, -2, 4]
    inputs['mass'][0, :3] = [1, 3, 4]
    inputs['velocity'][:] = inputs['acceleration'][:] = 0
    inputs['target'][0, 0] = [3, 1, -2]
    inputs['compliance'][:] = 0
    return inputs


@pytest.mark.parametrize('shift', [(0, 0, 0), (4, -2, 1)])
def test_mass_weighted_translation(dtype, shift):
    inputs = _single(dtype)
    inputs['position'] += shift
    inputs['target'] += shift
    inputs['compliance'][0, 0] = [0, 1 / 32, 3 / 32]
    result = _check(inputs)
    delta = result.position - result.predicted_position
    np.testing.assert_array_equal(delta[0, :3], np.tile([2, 1, -1], (3, 1)))
    np.testing.assert_array_equal(delta[0, 3:], 0)
    np.testing.assert_array_equal(result.multiplier[0, 0], [16, 8, -8])
    np.testing.assert_array_equal(result.error[0, 0], [0, -1, 3])
    np.testing.assert_array_equal(result.support_reaction, 0)


def test_shared_rigid_round(dtype):
    inputs = _single(dtype)
    inputs.update(timestep=dtype(0.25), iterations=1)
    inputs['position'][:] = 0
    inputs['membership'][0, 2] = False
    inputs['membership'][1, 1:3] = True
    inputs['target'][0, :2] = [[1, 0, 0], [-2, 0, 0]]
    result = _check(inputs)
    # Region 0 (nodes 0, 1) alone would translate by 1, region 1 (nodes 1, 2) by -2. Node 1 carries both, so each
    # region's change is halved, for its multiplier and its motion alike (the plain sum over-shoots a node with
    # several regions, which diverges on a mesh): node 0 moves 0.5, node 1 0.5 - 1, node 2 -1.
    displacement = np.array([0.5, -0.5, -1, 0, 0], float)
    _compare(result.position[0, :, 0], displacement)
    _compare(result.velocity[0, :, 0], 4 * displacement)


def test_support_balance(dtype):
    inputs = _single(dtype)
    inputs['fixed'][0, 2] = True
    inputs['position'][0, 2, 1] = -0.0
    result = _check(inputs)
    np.testing.assert_array_equal(result.error, 0)
    np.testing.assert_array_equal(result.multiplier[0, 0], [32, 16, -64])
    np.testing.assert_array_equal(result.support_reaction[0, 2], [-64, -32, 128])
    impulse = inputs['mass'][..., None] * (result.position - result.predicted_position)
    np.testing.assert_array_equal(impulse.sum(axis=1), result.multiplier.sum(axis=1)
                                  + inputs['timestep']**2 * result.support_reaction.sum(axis=1))


def test_target_reversal(dtype):
    inputs = _single(dtype)
    inputs['compliance'][0, 0] = 1 / 32
    first = _check(inputs)
    inputs.update(position=first.position, velocity=first.velocity)
    inputs['target'] *= -1
    second = _check(inputs)
    assert np.all(first.multiplier[0, 0] * second.multiplier[0, 0] < 0)


@pytest.mark.parametrize('mode', ['fixed', 'empty', 'padding', 'zero_regions'])
def test_no_response(dtype, mode):
    inputs = _case(dtype, 7)
    if mode == 'fixed':
        inputs['fixed'][:] = True
        inputs['compliance'][:, 0] = 0
    elif mode == 'empty':
        inputs['membership'][:] = False
    elif mode == 'padding':
        inputs['valid'][:] = False
    else:
        inputs['membership'] = inputs['membership'][:0]
        for key in ('target', 'compliance'):
            inputs[key] = inputs[key][:, :0]
    result = _check(inputs)
    assert result.no_response.all()
    np.testing.assert_array_equal(result.position, result.predicted_position)
    np.testing.assert_array_equal(result.support_reaction, 0)
    if mode != 'fixed':
        np.testing.assert_array_equal(result.error, 0)


@pytest.mark.parametrize('key,value', [('timestep', 0), ('iterations', -1), ('iterations', True),
                                       ('mass', 0), ('mass', np.nan), ('compliance', -1),
                                       ('compliance', np.inf), ('target', np.nan)])
def test_invalid_input(dtype, key, value):
    inputs = _case(dtype)
    if isinstance(inputs[key], np.ndarray):
        inputs[key].flat[0] = value
    else:
        inputs[key] = value
    with pytest.raises(ValueError):
        pbd_region_centroid(**inputs)


def _inputs(case):
    count = {'overlap': 1, 'boundary': 129}.get(case, 7)
    rng = np.random.default_rng(129)
    shape = (count, 5)
    vectors = (*shape, 3)
    regions = (count, 3, 3)
    fixed = np.zeros(shape, bool)
    fixed[:, 1] = True
    valid = np.ones(shape, bool)
    valid[::2, 4] = False
    members = np.array([[1, 1, 1, 0, 0], [0, 1, 1, 1, 1], [0, 0, 0, 0, 0]], bool)
    inputs = dict(timestep=np.float32(0.5), position=rng.uniform(-1, 1, vectors).astype(np.float32),
                  velocity=rng.uniform(-0.5, 0.5, vectors).astype(np.float32),
                  acceleration=rng.uniform(-1, 1, vectors).astype(np.float32),
                  mass=rng.uniform(0.5, 3, shape).astype(np.float32), membership=members,
                  target=rng.uniform(-1, 1, regions).astype(np.float32),
                  compliance=rng.uniform(0.125, 0.75, regions).astype(np.float32),
                  fixed=fixed, valid=valid, iterations=3)
    if case == 'overlap':
        for name in ('position', 'velocity', 'acceleration', 'compliance', 'target'):
            inputs[name].fill(0)
        inputs['target'][0, :2, 0] = [1, 2]
        inputs['mass'].fill(1)
        inputs['iterations'] = 1
    elif case == 'immobile':
        fixed[:] = True
        inputs['compliance'].fill(0)
    elif case == 'empty':
        members[:] = False
        inputs['target'].fill(np.nan)
        inputs['compliance'].fill(np.nan)
    elif case == 'padding':
        valid[0] = False
        for name in ('mass', 'position', 'velocity', 'acceleration'):
            inputs[name][~valid] = np.nan
        members[2, 4] = True
    elif case == 'zero':
        inputs['iterations'] = 0
    elif case == 'axes':
        inputs['compliance'][:] = [0, 0.25, 1]
        members[2, 1] = True
    return inputs


def _run(kernel, inputs, level, folder):
    from neuron_sim.pbd.shape.pbd_region_centroid import kernel as device

    count = len(inputs['position'])
    data = device.pack_inputs(**{name: inputs[name] for name in kernel.reads})
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        if level == 'nki':
            outputs = kernel.simulate_batch(*args)
        else:
            artifacts = folder / str(index)
            artifacts.mkdir(parents=True)
            compile_trn2 = compiled.namespace()['compile_trn2']
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
        assert len(outputs) == 8
        batches.append(outputs)
    expected = pbd_region_centroid(**inputs)
    assert kernel.writes == expected._fields
    result = {}
    for name, parts, reference in zip(kernel.writes, zip(*batches, strict=True), expected, strict=True):
        mask = name == 'no_response'
        for part in parts:
            assert part.shape == (128, kernel.G, *reference.shape[1:], *((1,) if mask else ()))
            assert part.dtype == (np.int32 if mask else np.float32)
        actual = np.concatenate(parts).reshape(-1, *reference.shape[1:])[:count]
        result[name] = actual
        if mask:
            np.testing.assert_array_equal(actual, reference.astype(np.int32), strict=True)
            continue
        assert reference.dtype == np.float32
        assert np.isfinite(actual).all()
        error = np.abs(actual.astype(float) - reference)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(reference.astype(float)))
        ratio = (error / bound).max()
        assert ratio <= 1, (name, ratio, np.unravel_index((error / bound).argmax(), error.shape))
    for name in ('predicted_position', 'position'):
        pinned = inputs['fixed'] | ~inputs['valid']
        assert result[name][pinned].tobytes() == getattr(expected, name)[pinned].tobytes()
    np.testing.assert_array_equal(result['velocity'][inputs['fixed'] | ~inputs['valid']], 0)
    np.testing.assert_array_equal(result['multiplier'][expected.no_response], 0)
    np.testing.assert_array_equal(result['support_reaction'][~inputs['fixed'] | ~inputs['valid']], 0)
    return result


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiler', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('group', [1, 2])
@pytest.mark.parametrize('case', ['overlap', 'boundary', 'immobile', 'empty', 'padding', 'zero', 'axes', 'switch'])
def test_region(level, group, case, tmp_path, monkeypatch):
    from neuron_sim.pbd.shape.pbd_region_centroid import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    inputs = _inputs(case)
    kernel = device.build((5, 3, inputs['iterations']), G=group)
    first = _run(kernel, inputs, level, tmp_path / 'first')
    if case == 'overlap':
        # Node 2 carries both regions (full changes 4.5 and 9, moves 1.5 and 3), so each region's change is halved,
        # for the multipliers and the motion alike (the plain sum 4.5 over-shoots a node with several regions, which
        # diverges on a mesh): node 2 moves 0.75 + 1.5, and the fixed node 1, a third of each region, carries
        # -(2.25 + 4.5) / 3 / 0.25.
        np.testing.assert_allclose(first['position'][0, 2, 0], 2.25, rtol=16 * np.finfo(np.float32).eps)
        np.testing.assert_allclose(first['support_reaction'][0, 1, 0], -9, rtol=16 * np.finfo(np.float32).eps)
    if case == 'switch':
        inputs['position'], inputs['velocity'] = first['position'], first['velocity']
        inputs['timestep'] = np.float32(0.3)
        inputs['membership'][:] = [[0, 1, 0, 0, 0], [1, 0, 1, 0, 1], [0, 0, 1, 1, 0]]
        inputs['mass'] = inputs['mass'][:, ::-1].copy()
        inputs['target'] *= -1
        second = _run(kernel, inputs, level, tmp_path / 'second')
        assert not np.array_equal(first['no_response'], second['no_response'])
        assert not np.array_equal(first['position'], second['position'])
