"""Closed forms and independent midpoint integration on the union of arc cuts, then the kernel.

The kernel cases replay the same dynamic cable frames in NKI and trn2 instruction simulation.
"""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cable.core.cable_remesh import reference as numpy_ref
from neuron_sim.cable.core.cable_remesh.reference import CableMesh, Material, run

REFERENCE_FEED = Material(0.75, 3, [6, -3, 9], 0.125, 0.25)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def cable(dtype, points, capacity=8, anchors=(0,), count=1):
    size = len(points)
    arc = np.zeros((count, capacity), dtype)
    arc[:, :size] = points
    ids = np.full(arc.shape, -1, np.int64)
    ids[:, :size] = 10 + np.arange(size) * 2
    fixed = np.zeros(arc.shape, bool)
    fixed[:, anchors] = True
    weights = np.zeros((count, capacity - 1), dtype)
    weights[:, :size - 1] = np.arange(1, size, dtype=dtype) ** 2
    material = Material(2 * weights, 3 * weights, weights[..., None] * np.array([1, -2, 4], dtype),
                        weights / 4, weights / 8)
    return CableMesh(arc, ids, fixed, np.full(count, 100), material)


def topology(result, points, keys, env=0):
    size = len(points)
    capacity = result.mesh.arc.shape[1]
    equal(result.node_valid[env], np.arange(capacity) < size)
    equal(result.edge_valid[env], np.arange(capacity - 1) < size - 1)
    equal(result.mesh.arc[env, :size], points)
    equal(result.mesh.node_id[env], [*keys, *([-1] * (capacity - size))])
    equal(result.edges[env, :size - 1, 0], np.arange(size - 1))
    equal(result.edges[env, :size - 1, 1], np.arange(1, size))
    equal(result.edges[env, size - 1:], -1)
    for field in result.mesh.material:
        equal(field[env, size - 1:], 0)


@pytest.mark.parametrize(('points', 'step', 'target', 'keys', 'weights'), [
    ([0, 4], 1, [0, 1, 2, 3, 4], [10, 100, 101, 102, 12], [0.25] * 4),
    ([0, 1, 2, 3, 4], 4, [0, 4], [10, 18], [30]),
    ([0, 0.5, 1, 3, 4], 1, [0, 1, 2, 3, 4], [10, 14, 100, 16, 18], [5, 4.5, 4.5, 16]),
    ([0, 2, 4], 2, [0, 2, 4], [10, 12, 14], [1, 4]),
])
def test_history_and_events(dtype, points, step, target, keys, weights):
    mesh = cable(dtype, points)
    result = run(mesh, 4, step, REFERENCE_FEED)
    topology(result, target, keys)
    expected = np.array(weights, dtype)
    state = result.mesh.material
    equal(state.plastic_stretch[0, :len(weights)], expected / 4)
    equal(state.internal_extension[0, :len(weights)], expected / 8)
    equal(state.reference_length[0, :len(weights)], expected * 2)
    equal(state.mass[0, :len(weights)], expected * 3)
    equal(state.momentum[0, :len(weights)], expected[:, None] * [1, -2, 4])
    equal(result.created, np.where(result.mesh.node_id >= 100, result.mesh.node_id, -1))
    equal(result.removed, np.where(np.isin(mesh.node_id, keys), -1, mesh.node_id))
    equal(result.mesh.next_id, [100 + sum(key >= 100 for key in keys)])
    for field in (*result.incoming, *result.outgoing):
        equal(field, 0)


def test_anchor_reordered_and_protected(dtype):
    mesh = cable(dtype, [0, 0.5, 1.25, 2, 3], anchors=(0, 2, 4))
    result = run(mesh, 4, 2, REFERENCE_FEED)
    topology(result, [0, 1.25, 2, 3, 4], [10, 14, 16, 18, 100])
    equal(result.mesh.fixed, [[True, True, False, True, False, False, False, False]])
    stopped = run(result.mesh, 2.5, 1, REFERENCE_FEED)
    equal(stopped.blocked, [True])
    equal(stopped.overflow, [False])
    unchanged(result.mesh, stopped, 0)


def test_shifted_unchanged_segment(dtype):
    mesh = cable(dtype, [0, 0.3, 1, 2, 2.7], anchors=(0, 3))
    for field in mesh.material:
        field[0, 2] = dtype(0.731)
    result = run(mesh, 2.7, 1, REFERENCE_FEED)
    topology(result, [0, 1, 2, dtype(2.7)], [10, 14, 16, 18])
    for before, after in zip(mesh.material, result.mesh.material, strict=True):
        equal(after[0, 1:3], before[0, 2:4], strict=True)
    repeated = run(result.mesh, 2.7, 1, REFERENCE_FEED)
    unchanged(result.mesh, repeated, 0)


def unchanged(mesh, result, env):
    for before, after in zip((*mesh[:4], *mesh.material), (*result.mesh[:4], *result.mesh.material), strict=True):
        equal(before[env], after[env], strict=True)
    equal(result.created[env], -1)
    equal(result.removed[env], -1)
    for field in (*result.incoming, *result.outgoing):
        equal(field[env], 0)


def test_capacity_atomic_per_environment(dtype):
    mesh = cable(dtype, [0, 0.5, 2], capacity=5, count=3)
    mesh.fixed[1, 1] = True
    result = run(mesh, [4, 4, 1000000], [1, 1, 0.001], REFERENCE_FEED)
    equal(result.overflow, [False, True, True])
    equal(result.blocked, False)
    topology(result, [0, 1, 2, 3, 4], [10, 100, 14, 101, 102])
    for env in (1, 2):
        unchanged(mesh, result, env)
        topology(result, [0, 0.5, 2], [10, 12, 14], env)


def test_sparse_invalid_slots(dtype):
    mesh = cable(dtype, [0, 1, 2, 3], capacity=5, count=2)
    mesh.node_id[:, 1] = -1
    mesh.arc[:, [1, 4]] = np.nan
    for field in mesh.material:
        field[:, [1, 3]] = np.nan
    with np.errstate(all='raise'):
        result = run(mesh, [3, 6], 1, REFERENCE_FEED)
    topology(result, [0, 1, 2, 3], [10, 100, 14, 16])
    equal(result.mesh.material.mass[0], [1.5, 1.5, 27, 0])
    unchanged(mesh, result, 1)
    equal(result.edges[1], [[0, 2], [-1, -1], [2, 3], [-1, -1]])
    equal(result.edge_valid[1], [True, False, True, False])
    equal(result.node_valid[1], [True, False, True, True, False])


def test_empty_and_reissue(dtype):
    mesh = cable(dtype, [0, 1, 2])
    empty = run(mesh, 0, 1, REFERENCE_FEED)
    topology(empty, [0], [10])
    for actual, field in zip(empty.outgoing, mesh.material, strict=True):
        equal(actual, field.sum(axis=1))
    paid = run(empty.mesh, 2, 1, REFERENCE_FEED)
    topology(paid, [0, 1, 2], [10, 100, 101])
    for actual, field, density in zip(paid.incoming, paid.mesh.material, REFERENCE_FEED, strict=True):
        equal(actual[0], 2 * np.asarray(density))
        equal(field[0, 0], density)
        equal(field[0, 1], density)


def check(actual, expected, dtype, scale=None):
    assert actual.dtype == dtype and actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + scale))
    assert np.max(ratio) <= 1, ratio


def integrate(points, target, old, feed):
    cuts = sorted(set(points) | set(target))
    parts = np.zeros((len(target) - 1, 7))
    scale = np.zeros_like(parts)
    incoming = np.zeros(7)
    outgoing = np.zeros(7)
    out_scale = np.zeros(7)
    for left, right in zip(cuts[:-1], cuts[1:], strict=True):
        middle = (left + right) / 2
        if middle > points[-1]:
            amount = (right - left) * feed
            incoming += amount
        else:
            index = next(pos for pos, end in enumerate(points[1:]) if end > middle)
            amount = old[index] / (points[index + 1] - points[index]) * (right - left)
        if middle > target[-1]:
            outgoing += amount
            out_scale += abs(amount)
        else:
            index = next(pos for pos, end in enumerate(target[1:]) if end > middle)
            parts[index] += amount
            scale[index] += abs(amount)
    return parts, scale, incoming, outgoing, out_scale


def matrix(material, env):
    return np.column_stack([field[env] for field in material])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_continuous_balance(dtype, count):
    rng = np.random.default_rng(38038)
    mesh = cable(dtype, [0, 0.37, 1.25, 2.71, 3.5], capacity=13, anchors=(0, 2), count=count)
    for field in mesh.material:
        field[:, :4] = rng.uniform(-3 if field.ndim == 3 else 0.01, 4, field[:, :4].shape)
    feed = Material(rng.uniform(0.7, 1.2, count).astype(dtype), rng.uniform(1, 3, count).astype(dtype),
                    rng.normal(size=(count, 3)).astype(dtype), np.full(count, 0.03, dtype), np.full(count, 0.11, dtype))
    for base, step in [(4.75, 0.5), (2.25, 0.75), (3.75, 1), (1.5, 0.5)]:
        lengths = (base + rng.uniform(0.03, 0.19, count)).astype(dtype)
        steps = (step + (np.arange(count) % 3) / 8).astype(dtype)
        snapshot = [field.copy() for field in (*mesh[:4], *mesh.material)]
        result = run(mesh, lengths, steps, feed)
        equal(result.blocked | result.overflow, False)
        for field, before in zip((*mesh[:4], *mesh.material), snapshot, strict=True):
            equal(field, before, strict=True)
        for env in range(count):
            valid = mesh.node_id[env] >= 0
            points = mesh.arc[env, valid].astype(float).tolist()
            prior = dict(zip(points, mesh.node_id[env, valid], strict=True))
            tip = float(lengths[env])
            width = float(steps[env])
            target = sorted({1.25, tip} | {index * width for index in range(13) if index * width < tip})
            fresh = iter(range(int(mesh.next_id[env]), int(mesh.next_id[env]) + 13))
            keys = [prior[point] if point in prior else next(fresh) for point in target]
            topology(result, target, keys, env)
            equal(result.mesh.next_id[env], next(fresh))
            equal(result.mesh.node_id[env, result.mesh.fixed[env]], [10, 14])
            old = matrix(mesh.material, env)[:len(points) - 1].astype(float)
            density = np.hstack([field[env] for field in feed]).astype(float)
            expected, scale, incoming, outgoing, out_scale = integrate(points, target, old, density)
            actual = matrix(result.mesh.material, env)[:len(target) - 1]
            added = np.hstack([field[env] for field in result.incoming])
            taken = np.hstack([field[env] for field in result.outgoing])
            check(actual, expected, dtype, scale)
            check(added, incoming, dtype)
            check(taken, outgoing, dtype, out_scale)
            check(actual.sum(axis=0) + taken - added, old.sum(axis=0), dtype,
                  abs(expected).sum(axis=0) + abs(outgoing) + abs(incoming))
        mesh = result.mesh


@pytest.mark.parametrize(('length', 'spacing'), [(-1, 1), (2, 0), (np.inf, 1), (2, np.nan)])
def test_bad_request(dtype, length, spacing):
    with pytest.raises(ValueError, match='spacing'):
        run(cable(dtype, [0, 1]), length, spacing, REFERENCE_FEED)


def test_invalid_active_segment(dtype):
    with pytest.raises(ValueError, match='arc'):
        run(cable(dtype, [0, 1, 1]), 2, 1, REFERENCE_FEED)
    mesh = cable(dtype, [0, 1, 2])
    mesh.material.mass[0, 1] = np.nan
    with pytest.raises(ValueError, match='material'):
        run(mesh, 2, 1, REFERENCE_FEED)


CAPACITY = 6
KERNEL_FEED = numpy_ref.Material(0.81, 2.25, [1.7, -0.93, 3.14], 0.37, 0.12)


def _initial(count, points, *, slots=None, anchors=(0,)):
    slots = np.arange(len(points)) if slots is None else np.asarray(slots)
    arc = np.full((count, CAPACITY), np.nan, np.float32)
    arc[:, slots] = points
    ids = np.full(arc.shape, -1, np.int64)
    ids[:, slots] = 2**35 + np.arange(count)[:, None] * 100 + slots * 3
    fixed = np.zeros_like(ids, bool)
    fixed[:, slots[list(anchors)]] = True
    counter = np.full(count, 2**60 - 1, np.int64)
    values = np.full((count, CAPACITY - 1, 7), np.nan, np.float32)
    rng = np.random.default_rng(138)
    values[:, slots[:-1]] = rng.uniform(0.01, 4, (count, len(slots) - 1, 7))
    values[:, ::2, 3:5] *= -1
    material = numpy_ref.Material(values[..., 0], values[..., 1], values[..., 2:5], values[..., 5], values[..., 6])
    return numpy_ref.CableMesh(arc, ids, fixed, counter, material)


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.cable.core.cable_remesh import kernel as device

    return device.build(CAPACITY)


def _compiled(kernel, data, directory):
    from tests.support import compiled

    chunks = []
    for index, args in enumerate(kernel.batches(data)):
        folder = directory / str(index)
        folder.mkdir(parents=True)
        path, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert Path(path).stat().st_size > 0
        chunks.append(outputs)
    fields = {}
    for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
        value = np.concatenate(parts)[:, 0]
        assert value.shape[1:] == getattr(data, name).shape[1:] and value.dtype == getattr(data, name).dtype
        equal(value[data.nenv:], np.broadcast_to(value[0], value[data.nenv:].shape))
        fields[name] = value[:data.nenv]
    return data.replace(**fields)


def _fields(result):
    return (*result.mesh[:4], *result.mesh.material, *result[1:8], *result.incoming, *result.outgoing)


def _compare(actual, expected, mesh, selected):
    peak = 0.
    for got, want in zip(_fields(actual), _fields(expected), strict=True):
        assert got.dtype == want.dtype and got.shape == want.shape
        if got.dtype != np.float32 or got is actual.mesh.arc:
            equal(got[selected], want[selected])
        else:
            equal(np.isnan(got[selected]), np.isnan(want[selected]))
            equal(np.isinf(got[selected]), np.isinf(want[selected]))
            finite = np.isfinite(want[selected])
            ref = want[selected][finite].astype(np.float64)
            error = np.abs(got[selected][finite] - ref) / (1 + np.abs(ref))
            ratio = error.max(initial=0) / (16 * np.finfo(np.float32).eps)
            assert ratio <= 1, (ratio, got, want)
            peak = max(peak, ratio)
    frozen = ~selected | expected.blocked | expected.overflow
    for got, before in zip((*actual.mesh[:4], *actual.mesh.material), (*mesh[:4], *mesh.material), strict=True):
        if got.dtype == np.float32:
            got, before = got.view(np.uint32), before.view(np.uint32)
        equal(got[frozen], before[frozen])
    equal(actual.created[frozen], -1)
    equal(actual.removed[frozen], -1)
    for value in (*actual.incoming, *actual.outgoing):
        equal(value[frozen], 0)
    equal(actual.blocked[~selected], False)
    equal(actual.overflow[~selected], False)
    equal(actual.node_valid, actual.mesh.node_id >= 0)
    for env in np.flatnonzero(~selected):
        slots = np.flatnonzero(mesh.node_id[env] >= 0)
        edges = np.full_like(actual.edges[env], -1)
        edges[slots[:-1]] = np.column_stack((slots[:-1], slots[1:]))
        equal(actual.edges[env], edges)
        equal(actual.edge_valid[env], edges[:, 0] >= 0)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def advance(request, kernel, tmp_path, monkeypatch):
    from neuron_sim.cable.core.cable_remesh import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    frames = iter(range(100))

    def step(mesh, length, spacing, selected=True, program=kernel):
        selected = np.broadcast_to(selected, (len(mesh.arc),))
        expected = numpy_ref.run(mesh, length, spacing, KERNEL_FEED)
        data = device.bind(mesh, length, spacing, KERNEL_FEED, selected)
        if request.param == 'nki':
            output = program.simulate(data)
        else:
            output = _compiled(program, data, tmp_path / str(next(frames)))
        actual = device.unpack(output)
        _compare(actual, expected, mesh, selected)
        return actual
    return step


@pytest.mark.simulator
@pytest.mark.parametrize(('points', 'length', 'spacing'), [
    ([0, 4], 4, 1),
    ([0, 0.3, 1, 2.7, 4], 4, 4),
    ([0, 0.5, 1, 3, 4], 4, 1),
    ([0, 1.1, 2.9], 4.25, 0.9),
    ([0, 1.1, 2.9], 0, 1),
    ([0], 2.2, 0.5),
    ([0, 1, 2, 3], 3, 1),
])
def test_intervals(advance, points, length, spacing):
    result = advance(_initial(1, points), length, spacing)
    assert not result.blocked.any() and not result.overflow.any()


@pytest.mark.simulator
def test_sparse_atomic(advance):
    mesh = _initial(7, [0, 0.75, 2.3, 3], slots=[0, 2, 4, 5], anchors=(0, 1, 2))
    result = advance(mesh, [4, 1, 3, 2.3, 2, 5, 3], [1, 1, 1, 1, 0.25, 1, 2])
    equal(result.blocked, [False, True, False, False, True, False, False])
    equal(result.overflow, [True, False, False, False, True, True, False])


@pytest.mark.simulator
def test_tail_reuse(advance):
    mesh = _initial(7, [0, 1, 2, 3, 4, 5])
    short = advance(mesh, 1.4, 1)
    full = advance(short.mesh, 5, 1)
    assert np.all(full.mesh.node_id[:, 5] > mesh.node_id[:, 5])
    rejected = advance(full.mesh, 5.01, 1)
    assert rejected.overflow.all()
    advance(rejected.mesh, 2.7, 0.75)


@pytest.mark.simulator
def test_switch_last_environment(advance):
    mesh = _initial(129, [0, 1.25, 2, 3], slots=[0, 1, 3, 5])
    rows = np.arange(129)
    first = advance(mesh, 2.1 + rows * 0.01, 0.85, rows % 3 != 0)
    second = advance(first.mesh, 1.3, 0.5, rows == 128)
    assert second.created[128, 1] >= 0
    equal(second.created[:128], -1)


@pytest.mark.simulator
def test_wrong_fraction(advance, monkeypatch):
    from neuron_sim.cable.core.cable_remesh import kernel as device

    reciprocal = device.emit_recip

    def wrong(cx, widths, **options):
        return cx.binary('scale', reciprocal(cx, widths, **options), 0.5)

    monkeypatch.setattr(device, 'emit_recip', wrong)
    with pytest.raises(AssertionError, match='array'):
        advance(_initial(1, [0, 4]), 4, 1, program=device.build(CAPACITY))
