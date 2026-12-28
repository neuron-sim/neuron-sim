"""Independent dense KKT solves and impulse ledgers for grid constraints.

Exercise the same runtime inputs through NKI and the trn2 compiler simulator.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_velocity_constraints.reference import mpm_velocity_constraints
from neuron_sim.mpm.domain.mpm_velocity_constraints import reference as numpy_ref

LIMIT = 16 * np.finfo(np.float32).eps
CASES = [('empty', 1), ('moving', 7), ('joint', 7), ('locked', 1), ('split', 7), ('conflict', 7),
         ('plane', 7), ('overdetermined', 7), ('switch', 7), ('tail', 129), ('subnormal', 4)]


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(actual, expected, dtype, terms=None):
    assert actual.dtype == dtype and actual.shape == expected.shape
    scale = np.abs(expected) if terms is None else terms
    limit = (16 if dtype == np.float32 else 256) * np.finfo(dtype).eps * (1 + scale)
    ratio = np.max(np.abs(actual.astype(np.float64) - expected) / limit, initial=0)
    assert ratio <= 1, ratio
    return ratio


def dense(data):
    mass, momentum, direction, wall, enabled, index, weight, valid, neighbor = data
    velocity = np.zeros_like(momentum, dtype=np.float64)
    impulse = np.zeros_like(velocity)
    reactions = np.zeros((*enabled.shape, 3))
    rank = np.zeros_like(mass, dtype=np.int32)
    redundant = np.zeros_like(mass, dtype=bool)
    conflict = np.zeros_like(redundant)
    for env, node in np.ndindex(mass.shape):
        inertia = float(mass[env, node])
        if not inertia:
            continue
        initial = momentum[env, node].astype(np.float64)
        velocity[env, node] = initial / inertia
        slots = np.flatnonzero(enabled[env, node])
        if not slots.size:
            continue
        rows = direction[env, node, slots].astype(np.float64)
        rows /= np.sqrt((rows**2).sum(axis=1))[:, None]
        target = np.array([axis @ wall[env, node, slot] for axis, slot in zip(rows, slots, strict=True)])
        rank[env, node] = np.linalg.matrix_rank(rows)
        if np.linalg.matrix_rank(np.column_stack((rows, target))) > rank[env, node]:
            conflict[env, node] = True
            continue
        redundant[env, node] = rank[env, node] < slots.size
        matrix = np.block([[inertia * np.eye(3), rows.T], [rows, np.zeros((slots.size, slots.size))]])
        solution = np.linalg.lstsq(matrix, np.r_[initial, target], rcond=None)[0]
        velocity[env, node] = solution[:3]
        impulse[env, node] = inertia * solution[:3] - initial
        reactions[env, node, slots] = rows * solution[3:, None]
    particle = np.zeros((*valid.shape, 3))
    for env, point, slot in np.ndindex(index.shape):
        key = (env, point, slot)
        if valid[env, point] and neighbor[key] and weight[key]:
            particle[env, point] += weight[key] * velocity[env, index[key]]
    return velocity, impulse, reactions, rank, redundant, conflict, particle


def verify(data):
    mass, momentum, _, _, enabled, *_ = data
    dtype = mass.dtype
    velocity, impulse, reactions, rank, redundant, conflict, particle = dense(data)
    result = mpm_velocity_constraints(*data)
    for actual, expected in zip(result[4:7], (rank, redundant, conflict), strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
    unchanged = conflict | ~enabled.any(axis=-1) | (mass == 0)
    np.testing.assert_array_equal(result.momentum[unchanged], momentum[unchanged])
    np.testing.assert_array_equal(result.velocity[unchanged], velocity.astype(dtype)[unchanged])
    np.testing.assert_array_equal(result.impulse[unchanged], 0)
    np.testing.assert_array_equal(result.reaction[~(enabled & ~unchanged[..., None]).any(axis=1)], 0)
    budget = np.abs(reactions).sum(axis=1)
    balance = result.impulse.astype(float).sum(axis=1) + result.reaction.astype(float).sum(axis=1)
    limit = 16 * np.finfo(dtype).eps * (1 + budget.sum(axis=1) + np.abs(impulse).sum(axis=1))
    maximum = max(
        check(result.velocity, velocity, dtype),
        check(result.momentum, momentum + impulse, dtype),
        check(result.impulse, impulse, dtype, np.abs(momentum) + np.abs(momentum + impulse)),
        check(result.reaction, reactions.sum(axis=1), dtype, budget),
        check(result.particle_velocity, particle, dtype),
        np.max(np.abs(balance) / limit, initial=0),
    )
    assert maximum <= 1
    return result


XYZ = np.eye(3, dtype=int).tolist()


@pytest.mark.parametrize(('directions', 'walls'), [
    pytest.param([], [], id='free'),
    pytest.param([[0, -3, 0]], [[9, 2, 8]], id='moving'),
    pytest.param([[1, 2, 3]], [[0, 0, 0]], id='inclined'),
    pytest.param(XYZ[:2], [[1, 0, 0], [0, 2, 0]], id='orthogonal'),
    pytest.param([[1, 1, 0], [1, 0, 0]], [[2, 1, 8], [1, 3, 2]], id='joint'),
    pytest.param(XYZ, XYZ, id='locked'),
    pytest.param([[2, 0, 0], [-3, 0, 0]], [[1, 2, 3], [1, 3, 4]], id='duplicate'),
    pytest.param([[1, 0, 0], [1, 0, 0]], [[1, 0, 0], [2, 0, 0]], id='conflict'),
    pytest.param([*XYZ[:2], [1, 1, 0]], [[1, 0, 0], [0, 2, 0], [3, 0, 0]], id='dependent'),
    pytest.param([*XYZ, [1, 1, 1]], [*XYZ, [0, 0, 0]], id='incompatible'),
    pytest.param([XYZ[0], XYZ[1], XYZ[0]], [[1, 0, 0], [0, 1e6, 0], [2, 0, 0]], id='mixed-scales'),
    pytest.param([*XYZ, [1, 1, 1], [2, -1, 0]], [[1, 2, -1]] * 5, id='overdetermined'),
])
def test_directions(dtype, directions, walls):
    shape = (1, 1, len(directions))
    data = (
        np.array([[2]], dtype), np.array([[[3, -4, 5]]], dtype),
        np.array(directions, dtype).reshape(*shape, 3), np.array(walls, dtype).reshape(*shape, 3),
        np.ones(shape, bool), np.zeros((1, 1, 1), int), np.ones((1, 1, 1), dtype),
        np.ones((1, 1), bool), np.ones((1, 1, 1), bool),
    )
    verify(data)


def batch(dtype, size):
    rng = np.random.default_rng(580)
    mass = rng.uniform(0.5, 2, (size, 6)).astype(dtype)
    mass[:, 4] = 0
    momentum = rng.uniform(-2, 2, (*mass.shape, 3)).astype(dtype)
    rows = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1], [-2, -2, 0]], dtype)
    direction = np.tile(rows, (size, 6, 1, 1))
    direction[:, 0, 0] = rng.normal(size=(size, 3)).astype(dtype)
    wall = np.repeat(rng.uniform(-1, 1, (size, 6, 1, 3)).astype(dtype), 4, axis=2)
    wall[::2, 3, 3, 0] += 2
    enabled = np.arange(4) < np.tile([1, 2, 3, 4, 4, 0], (size, 1))[..., None]
    direction[:, 4:] = 0
    wall[:, 4:] = np.nan
    index = np.tile([[0, 1, 0, -1], [2, 3, 4, 5], [-1, -1, -1, -1]], (size, 1, 1))
    weight = np.tile(np.array([[.25, .5, .25, 1], [.1, .2, .3, .4], [1, 1, 1, 1]], dtype), (size, 1, 1))
    valid = np.tile([True, True, False], (size, 1))
    neighbor = np.ones_like(index, bool)
    neighbor[:, 0, 3] = False
    return mass, momentum, direction, wall, enabled, index, weight, valid, neighbor


@pytest.mark.parametrize('size', [1, 7, 129])
def test_batch(dtype, size):
    data = batch(dtype, size)
    for field in data:
        field.setflags(write=False)
    result = verify(data)
    order = np.random.default_rng(17).permutation(size)
    permuted = mpm_velocity_constraints(*(field[order] for field in data))
    for actual, original in zip(permuted, result, strict=True):
        np.testing.assert_array_equal(actual, original[order])


def test_shared_duplicate_split(dtype):
    data = list(batch(dtype, 7))
    data[0][:] = 1
    data[1][:] = 0
    data[2] = np.array([[1, 0, 0], [-4, 0, 0]], dtype)
    data[3] = np.zeros((7, 2, 3), dtype)
    data[3][:, :, 0] = np.arange(1, 8)[:, None]
    data[4] = np.ones((7, 6, 2), bool)
    result = mpm_velocity_constraints(*data)
    assert result.redundant.all() and not result.conflict.any()
    check(result.reaction, -3 * data[3].astype(float), dtype)


def test_active_zero_direction(dtype):
    data = batch(dtype, 1)
    data[2][0, 0, 0] = 0
    with pytest.raises(ValueError, match='nonzero'):
        mpm_velocity_constraints(*data)


def test_particle_momentum(dtype):
    particle_mass = np.array([2, 4], dtype)
    initial = np.array([[1, -2, 3], [-1, 2, 1]], dtype)
    weights = np.array([[.25, .75], [.5, .5]], dtype)
    momentum = particle_mass[:, None] * initial
    index = np.array([[[0, 1], [0, 1]]])
    result = mpm_velocity_constraints(
        (weights.T @ particle_mass)[None], (weights.T @ momentum)[None],
        np.array([[1, -1, 0], [0, 1, 1]], dtype), np.array([[1, 0, 0], [0, 0, -1]], dtype),
        np.array([[[False, True], [True, True]]]), index, weights[None], np.ones((1, 2), bool),
        np.ones_like(index, bool),
    )
    final = particle_mass[:, None] * result.particle_velocity[0].astype(float)
    residual = final.sum(axis=0) + result.reaction[0].astype(float).sum(axis=0) - momentum.sum(axis=0)
    limit = 16 * np.finfo(dtype).eps * (1 + np.abs(momentum).sum(axis=0))
    ratio = np.max(np.abs(residual) / limit)
    assert ratio <= 1
    assert result.rank.tolist() == [[1, 2]]


def _case(case, count, step=0):
    rng = np.random.default_rng(158)
    mass = rng.uniform(.5, 2, (count, 6)).astype(np.float32)
    mass[:, 4] = 0
    momentum = rng.uniform(-1, 1, (*mass.shape, 3)).astype(np.float32)
    rows = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1], [-2, -2, 0]], np.float32)
    direction = np.tile(rows, (*mass.shape, 1, 1))
    direction[:, 0, 0] = rng.normal(size=(count, 3))
    wall = np.repeat(rng.uniform(-.5, .5, (*mass.shape, 1, 3)).astype(np.float32), 4, axis=2)
    enabled = np.arange(4) < np.tile([1, 2, 3, 4, 4, 0], (count, 1))[..., None]
    wall[::2, 3, 3, 0] += 2
    direction[:, 4:] = 0
    wall[:, 4:] = np.nan
    if case == 'empty':
        direction, wall, enabled = direction[:, :, :0], wall[:, :, :0], enabled[:, :, :0]
    elif case == 'moving':
        enabled[..., 1:] = False
        wall[..., 0, :] = [1, -.25, .5]
    elif case == 'joint':
        enabled[:, :4] = [True, True, False, False]
        direction[:, :4, :2] = [[1, 1, 0], [1, 0, 0]]
        wall[:, :4, :2] = [[2, 1, 8], [1, 3, 2]]
    elif case == 'locked':
        direction = np.eye(3, dtype=np.float32)
        wall = np.array([[1, 3, 4], [2, -2, 1], [0, 1, .5]], np.float32)
        enabled = np.ones((*mass.shape, 3), bool)
    elif case in ('split', 'conflict'):
        direction = np.array([[1, 0, 0], [-4, 0, 0]], np.float32)
        wall = np.zeros((count, 2, 3), np.float32)
        wall[:, :, 0] = np.arange(count)[:, None] / 4
        if case == 'conflict':
            wall[:, 1, 0] += 1
        enabled = np.ones((*mass.shape, 2), bool)
    elif case == 'plane':
        direction = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [2, -3, 0]], np.float32)
        enabled[:, :4] = True
        wall[1::2, 2, 2, 0] += 3
    elif case == 'overdetermined':
        direction = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [2, -1, 0]], np.float32)
        wall = np.tile(np.array([.5, -.25, 1], np.float32), (5, 1))
        enabled = np.ones((*mass.shape, 5), bool)
    elif case == 'subnormal':
        # subnormal node masses under one, two and three constraints, the smallest subnormal and exactly the smallest
        # normal mass: empty, velocity 0, constraints ignored; the kernel's reciprocal of them overflowed (2026-12-28)
        mass[:, 0] = 1e-40
        mass[:, 1] = 3e-39
        mass[:, 2] = 2.**-149
        mass[::2, 3] = np.finfo(np.float32).tiny
        momentum[:, :4] *= np.float32(1e-39)
    elif case == 'switch':
        direction[:, 1, 1] = [1, 1, 0] if step else [0, 1, 1]
        wall[::2, 1, 1, 0] += step
        enabled[:, 2, 2] = (np.arange(count) + step) % 2 == 0
    index = np.tile([[0, 1, 0, -1], [2, 3, 4, 5], [-1] * 4, [5, 1, 2, -1]], (count, 1, 1))
    weight = np.tile(np.array([[.25, .5, .25, 1], [.1, .2, .3, .4], [1] * 4, [1, -.25, .5, 0]],
                              np.float32), (count, 1, 1))
    valid = np.tile([True, True, False, True], (count, 1))
    neighbor = np.ones_like(index, bool)
    neighbor[:, 0, 3] = False
    index[:, 0, 1] = np.arange(count) % 6
    return mass, momentum, direction, wall, enabled, index, weight, valid, neighbor


def _compiled(leaf, state, path):
    from neuron_sim.mpm.domain.mpm_velocity_constraints import kernel
    from tests.support.compiled import compile_trn2, instruction_counts

    chunks = []
    for batch, args in enumerate(leaf.batches(state)):
        folder = path / str(batch)
        folder.mkdir(parents=True)
        neff, outputs = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = instruction_counts(folder)
        assert stats['GATHER'] == 3
        assert len(outputs) == len(leaf.writes)
        for value in outputs[4:7]:
            assert value.dtype == np.int32
        for value in outputs[5:7]:
            assert np.isin(value, [0, 1]).all()
        chunks.append(outputs)
    assert len(chunks) == (state.nenv + 127) // 128
    result = []
    for name, parts in zip(leaf.writes, zip(*chunks, strict=True), strict=True):
        field = getattr(state, name)
        actual = np.concatenate(parts).reshape(-1, *field.shape[1:])
        padding = actual[state.nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(actual[0], padding.shape))
        result.append(actual[:state.nenv].astype(field.dtype, copy=False))
    return kernel.Projection(*result)


def _check(actual, expected, data):
    mass, momentum, _, _, enabled, _, _, valid, _ = data
    empty = mass <= np.finfo(np.float32).tiny  # mpm_grid_update.static.held
    unchanged = empty | expected.conflict | ~enabled.any(axis=-1)
    for name in ('rank', 'redundant', 'conflict'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True)
    for name, mask in [('momentum', unchanged), ('impulse', unchanged), ('velocity', empty),
                       ('reaction', ~(enabled & ~unchanged[..., None]).any(axis=1)), ('particle_velocity', ~valid)]:
        got, ref = getattr(actual, name)[mask], getattr(expected, name)[mask]
        np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32), err_msg=name)
    worst = (0., '')
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        if ref.dtype != np.float32:
            continue
        assert got.dtype == ref.dtype and got.shape == ref.shape and np.isfinite(got).all()
        scale = abs(ref.astype(float))
        if name == 'impulse':
            scale = abs(momentum.astype(float)) + abs(expected.momentum.astype(float))
        ratio = abs(got.astype(float) - ref) / (LIMIT * (1 + scale))
        worst = max(worst, (float(ratio.max(initial=0)), name))
        assert worst[0] <= 1, (worst, np.unravel_index(ratio.argmax(), ratio.shape))
    balance = actual.impulse.astype(float).sum(1) + actual.reaction.astype(float).sum(1)
    budget = abs(expected.impulse.astype(float)).sum(1) + abs(expected.reaction.astype(float)).sum(1)
    ledger = np.max(abs(balance) / (LIMIT * (1 + budget)))
    assert ledger <= 1


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'count'), CASES)
def test_projection(level, case, count, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.domain.mpm_velocity_constraints import kernel

    leaf = None
    for step in range(2 if case == 'switch' else 1):
        data = _case(case, count, step)
        expected = numpy_ref.mpm_velocity_constraints(*data)
        with monkeypatch.context() as guard:
            guard.setattr(numpy_ref, 'mpm_velocity_constraints',
                          lambda *args: pytest.fail('called the NumPy reference'))
            model, state = kernel.prepare(*data)
            if leaf is None:
                leaf = kernel.build(model)
                assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
            if level == 'trn2':
                actual = _compiled(leaf, state, tmp_path / str(step))
                actual = actual._replace(reaction=actual.reaction[:, :data[4].shape[-1]])
            elif case == 'switch':
                result = leaf.simulate(state)
                actual = kernel.Projection(*(getattr(result, name) for name in leaf.writes))
            else:
                actual = kernel.run(*data)
        _check(actual, expected, data)
        if case == 'switch':
            assert (actual.rank[:, 1] == 2 - step).all()
            assert (actual.conflict[::2, 1] == bool(step)).all()
        elif case == 'split':
            np.testing.assert_array_equal(actual.reaction[:, 0], actual.reaction[:, 1])
        elif case == 'conflict':
            assert actual.conflict[data[0] > 0].all()
        elif case == 'plane':
            assert (actual.rank[:, :4] == 2).all()
            assert actual.redundant[::2, 2].all() and actual.conflict[1::2, 2].all()
        elif case == 'tail':
            assert not np.array_equal(actual.velocity[0], actual.velocity[128])
        elif case == 'subnormal':
            light = (data[0] > 0) & (data[0] <= np.finfo(np.float32).tiny)
            assert light.sum() == 14
            np.testing.assert_array_equal(expected.velocity[light], 0)
            np.testing.assert_array_equal(actual.velocity[light], 0)
            np.testing.assert_array_equal(actual.momentum[light], data[1][light])


@pytest.mark.simulator
def test_nki_wrong_reaction_sign(monkeypatch):
    from neuron_sim.mpm.domain.mpm_velocity_constraints import kernel

    data = _case('split', 7)
    expected = numpy_ref.mpm_velocity_constraints(*data)
    original = kernel._reaction

    def reversed_sign(cx, axes, multiplier, mass):
        result = original(cx, axes, multiplier, mass)
        cx.issue('neg', result, result)
        return result

    monkeypatch.setattr(kernel, '_reaction', reversed_sign)
    actual = kernel.run(*data)
    with pytest.raises(AssertionError, match='reaction'):
        _check(actual, expected, data)


@pytest.mark.simulator
def test_invalid_inputs():
    from neuron_sim.mpm.domain.mpm_velocity_constraints import kernel

    data = _case('moving', 1)
    data[5][0, 0, 0] = -1
    with pytest.raises(IndexError, match='outside grid'):
        kernel.prepare(*data)
    data[5][0, 0, 0] = 0
    data[2][0, 0, 0] = 0
    with pytest.raises(ValueError, match='nonzero'):
        kernel.prepare(*data)
