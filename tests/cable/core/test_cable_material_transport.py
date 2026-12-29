"""Check the remap by cutting the material line at every discontinuity, then the same dynamic transport frames in both NKI execution levels."""

import inspect
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cable.core.cable_material_transport import reference as numpy_ref
from neuron_sim.cable.core.cable_material_transport.reference import Inflow, run
from tests.support.compiled import fresh


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def integrate(length, mass, momentum, marker, scalar, payout, inflow, new_length):
    count = len(length)
    old = np.r_[0, np.cumsum(length)] + payout
    new = np.r_[0, np.cumsum(new_length)]
    cuts = np.union1d(old, new)
    segments = np.zeros((count, 5 + marker.shape[1]))
    incoming = np.zeros((2, segments.shape[1]))
    outgoing = np.zeros_like(incoming)
    initial = np.zeros_like(segments)
    for index in range(count):
        if length[index] and mass[index]:
            initial[index] = np.r_[mass[index], momentum[index], mass[index] * marker[index],
                                   mass[index] * scalar[index]]
    for low, high in zip(cuts[:-1], cuts[1:], strict=True):
        mid = (low + high) / 2
        if old[0] < mid < old[-1]:
            donor = np.searchsorted(old, mid) - 1
            piece = initial[donor] / length[donor] * (high - low)
        else:
            end = int(mid > old[-1])
            density, velocity, labels, tracer = inflow
            piece = density[end] * (high - low) * np.r_[1, velocity[end], labels[end], tracer[end]]
            incoming[end] += piece
        if new[0] < mid < new[-1]:
            segments[np.searchsorted(new, mid) - 1] += piece
        else:
            outgoing[int(mid > new[-1])] += piece

    nodes = np.zeros((count + 1, 4))
    for node in range(count + 1):
        nodes[node] = segments[max(0, node - 1):node + 1, :4].sum(axis=0) / 2
        if nodes[node, 0]:
            nodes[node, 1:] /= nodes[node, 0]
    return initial, segments, nodes, incoming, outgoing


def packed(flux):
    return np.concatenate((flux.mass[..., None], flux.momentum, flux.marker_mass, flux.scalar_mass[..., None]), axis=-1)


def reference_check(actual, expected, scale=None):
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (np.abs(expected) if scale is None else scale))
    ratio = np.abs(actual.astype(np.float64) - expected) / bound
    assert ratio.max() <= 1, (ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))


def verify(length, mass, momentum, marker, scalar, payout, inflow, new_length):
    args = (length, mass, momentum, marker, scalar, payout)
    inputs = (*args, *inflow, new_length)
    copies = [value.copy() for value in inputs]
    with np.errstate(all='raise'):
        result = run(*args, inflow, new_length)
    for value, original in zip(inputs, copies, strict=True):
        np.testing.assert_array_equal(value, original, strict=True)
    for value in (*result[:6], *result.incoming, *result.outgoing):
        assert value.dtype == mass.dtype
        assert np.isfinite(value).all()

    rounded = (item.astype(np.float64) for item in inputs)
    rows = [integrate(*row[:6], row[6:10], row[10]) for row in zip(*rounded, strict=True)]
    initial, segments, nodes, incoming, outgoing = map(np.stack, zip(*rows, strict=True))
    specific = segments[..., 4:] / np.where(segments[..., :1] > 0, segments[..., :1], 1)
    reference_check(result.mass, segments[..., 0])
    reference_check(result.momentum, segments[..., 1:4])
    reference_check(result.marker, specific[..., :-1])
    reference_check(result.scalar, specific[..., -1])
    reference_check(result.node_mass, nodes[..., 0])
    reference_check(result.velocity, nodes[..., 1:])
    reference_check(packed(result.incoming), incoming)
    reference_check(packed(result.outgoing), outgoing)
    empty = segments[..., 0] == 0
    for value in result[:4]:
        np.testing.assert_array_equal(value[empty], 0)
    np.testing.assert_array_equal(result.velocity[nodes[..., 0] == 0], 0)

    weights = result.mass[..., None].astype(np.float64)
    stored = np.concatenate((weights, result.momentum, weights * result.marker, weights * result.scalar[..., None]),
                            axis=2)
    balance = (stored.sum(axis=1) + packed(result.outgoing).sum(axis=1, dtype=np.float64)
               - packed(result.incoming).sum(axis=1, dtype=np.float64) - initial.sum(axis=1))
    scale = sum(np.abs(term).sum(axis=1) for term in (initial, segments, incoming, outgoing))
    reference_check(balance.astype(mass.dtype), np.zeros_like(balance), scale)
    nodal = np.concatenate((result.node_mass[..., None], result.node_mass[..., None] * result.velocity), axis=2)
    reference_check(nodal.sum(axis=1), segments[..., :4].sum(axis=1), np.abs(segments[..., :4]).sum(axis=1))
    return result


def exercise(dtype, length, payout, new_length):
    rng = np.random.default_rng(25025)
    size, count = length.shape
    mass = length * rng.uniform(0.2, 2.5, length.shape).astype(dtype)
    momentum = mass[..., None] * rng.normal(size=(*length.shape, 3)).astype(dtype)
    labels = np.broadcast_to(np.eye(count + 2, dtype=dtype), (size, count + 2, count + 2))
    scalar = rng.uniform(-2, 2, length.shape).astype(dtype)
    inflow = Inflow(rng.uniform(0.5, 2, (size, 2)).astype(dtype), rng.normal(size=(size, 2, 3)).astype(dtype),
                    labels[:, -2:], rng.normal(size=(size, 2)).astype(dtype))
    result = verify(length, mass, momentum, labels[:, :count], scalar, payout, inflow, new_length)
    return result, inflow


@pytest.mark.parametrize(('length', 'payout', 'new_length'), [
    pytest.param([1, 2, 1], 0, None, id='stationary'),
    pytest.param([0.7, 1.3, 0.9], 0.31, [0.6, 1.1, 1.2], id='fractional-boundaries'),
    pytest.param([1], 0.375, None, id='single'),
    pytest.param([1, 2, 1], -0.25, None, id='reverse-partial'),
    pytest.param([1, 1, 1], 1, None, id='one-segment'),
    pytest.param([1, 0.5, 1, 3], 2.75, None, id='many-segments'),
    pytest.param([1, 0.5, 1, 3], -3.75, None, id='reverse-many'),
    pytest.param([0, 1, 0, 2, 0], 1.25, None, id='inactive'),
    pytest.param([1, 2], 4.5, None, id='through'),
    pytest.param([1, 2], -4.5, None, id='reverse-through'),
    pytest.param([1, 2], 0.75, [2, 3], id='both-feed'),
    pytest.param([1, 2], -0.75, [0.25, 1], id='both-drain'),
    pytest.param([1, 2, 0], 0, [0, 1, 2], id='repartition'),
    pytest.param([0, 0], 0.5, [1, 1], id='activate'),
    pytest.param([1, 2], -1.5, [0, 0], id='deactivate'),
    pytest.param([0, 0], 0, None, id='empty'),
])
def test_intervals(dtype, length, payout, new_length):
    exercise(dtype, np.array([length], dtype), np.array([payout], dtype),
             np.array([length if new_length is None else new_length], dtype))


def test_marker_follows_mass(dtype):
    labels = np.eye(4, dtype=dtype)
    inflow = Inflow([2, 3], [0, 0, 0], labels[2:], [8, 9])
    result = run([1, 1], np.array([[3, 1]], dtype), 0, labels[:2], [2, -2], 0.5, inflow)
    np.testing.assert_array_equal(result.marker[0, 1], [0.75, 0.25, 0, 0])
    np.testing.assert_array_equal(result.scalar[0, 1], 1)
    np.testing.assert_array_equal(result.outgoing.marker_mass[0, 1], [0, 0.5, 0, 0])


def test_stationary_with_stale_slots(dtype):
    rng = np.random.default_rng(2525)
    length = np.array([[0.3, 0, 0, 0.7, 1.1, 0.5]], dtype)
    mass = rng.uniform(0.2, 2.5, length.shape).astype(dtype)
    mass[0, -1] = 0
    momentum = rng.normal(size=(1, 6, 3)).astype(dtype)
    marker = rng.dirichlet([1, 2, 3], size=(1, 6)).astype(dtype)
    scalar = rng.normal(size=length.shape).astype(dtype)
    inflow = Inflow(np.ones((1, 2), dtype), momentum[:, :2], marker[:, :2], scalar[:, :2])
    result = verify(length, mass, momentum, marker, scalar, np.zeros(1, dtype), inflow, length)
    active = (length > 0) & (mass > 0)
    for actual, original in zip(result[:4], (mass, momentum, marker, scalar), strict=True):
        np.testing.assert_array_equal(actual[active], original[active], strict=True)
    for flux in (result.incoming, result.outgoing):
        np.testing.assert_array_equal(packed(flux), 0)


def test_mixed_batch_and_reversal(dtype):
    rng = np.random.default_rng(12925)
    length = rng.integers(0, 17, (129, 6)).astype(dtype) / 8
    payout = rng.integers(-48, 49, 129).astype(dtype) / 8
    payout[[0, 64, 128]] = [0, -2.5, 3.25]
    result, inflow = exercise(dtype, length, payout, length)
    verify(length, *result[:4], -payout, inflow, length)


LIMIT = 16 * np.finfo(np.float32).eps


def sample(length, payout, nenv, new_length=None):
    from neuron_sim.cable.core.cable_material_transport import kernel as transport

    rng = np.random.default_rng(125)
    count = len(length)
    lengths = np.tile(np.array(length, np.float32), (nenv, 1))
    if payout is None:
        lengths = rng.integers(0, 17, (nenv, count)).astype(np.float32) / 8
        payout = rng.uniform(-6, 6, nenv).astype(np.float32)
        payout[[0, -1]] = 0, -2.75
    mass = rng.uniform(.2, 2.5, lengths.shape).astype(np.float32)
    mass[1::3, -1] = 0
    momentum = rng.normal(size=(*lengths.shape, 3)).astype(np.float32)
    labels = np.eye(count + 2, dtype=np.float32)
    scalar = rng.normal(size=lengths.shape).astype(np.float32)
    feed = transport.Inflow(rng.uniform(.25, 2, (nenv, 2)).astype(np.float32),
                            rng.normal(size=(nenv, 2, 3)).astype(np.float32), labels[-2:], [-3., 4.])
    marker = np.broadcast_to(labels[:count], (nenv, count, count + 2)).copy()
    marker[2::4] = rng.dirichlet(np.ones(count + 2), size=marker[2::4].shape[:2])
    return lengths, mass, momentum, marker, scalar, payout, feed, new_length


def launch(kernel, inputs, folder):
    import nki
    from neuron_sim.cable.core.cable_material_transport import kernel as transport

    data = transport.pack(*inputs)
    if folder is None:
        with patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
            result = kernel.simulate(data)
        assert simulate.call_count == (data.nenv + 127) // 128
        return transport.unpack(result)

    compiler = fresh()
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    updates = {}
    for name, chunks in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        shape = getattr(data, name).shape
        updates[name] = np.concatenate(chunks).reshape(-1, *shape[1:])[:data.nenv]
    return transport.unpack(data.replace(**updates))


def conserved(mass, momentum, marker, scalar):
    weight = mass[..., None].astype(np.float64)
    return np.concatenate((weight, momentum, weight * marker, weight * scalar[..., None]), axis=-1)


def flux(pair):
    return np.concatenate((pair.mass[..., None], pair.momentum, pair.marker_mass, pair.scalar_mass[..., None]), axis=-1)


def kernel_check(actual, expected, inputs):
    worst = (0., '', 0)
    for name, got, want in zip(actual._fields, actual, expected, strict=True):
        if name in ('incoming', 'outgoing'):
            got, want = flux(got), flux(want)
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        assert np.isfinite(got).all()
        reference = want.astype(np.float64)
        ratio = np.abs(got - reference) / ((np.abs(reference) + 1) * LIMIT)
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        worst = max(worst, (float(ratio[index]), name, int(index[0])))
        assert ratio[index] <= 1, (name, index, got[index], want[index], ratio[index])
        np.testing.assert_array_equal(got[want == 0], 0)
    for got, want in ((actual.mass, expected.mass), (actual.node_mass, expected.node_mass),
                      (actual.marker, expected.marker), (actual.incoming.mass, expected.incoming.mass),
                      (actual.outgoing.mass, expected.outgoing.mass)):
        np.testing.assert_array_equal(got > 0, want > 0)
    length, mass, momentum, marker, scalar, payout, _, new_length = inputs
    if new_length is None and np.all(np.asarray(payout) == 0):
        for got, want in zip(actual[:4], expected[:4], strict=True):
            np.testing.assert_array_equal(got, want)
    initial = np.where(((length > 0) & (mass > 0))[..., None], conserved(mass, momentum, marker, scalar), 0)
    stored = conserved(*actual[:4])
    balance = (stored.sum(1) + flux(actual.outgoing).sum(1, dtype=np.float64)
               - initial.sum(1) - flux(actual.incoming).sum(1, dtype=np.float64))
    scale = sum(np.abs(term).sum(1, dtype=np.float64) for term in (
        initial, conserved(*expected[:4]), flux(expected.incoming), flux(expected.outgoing)))
    residual = np.max(np.abs(balance) / ((scale + 1) * LIMIT))
    assert residual <= 1


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('length', 'payout', 'nenv', 'new_length'), [
    pytest.param([.3, 0, .7, 1.1], 0, 7, None, id='stationary-stale'),
    pytest.param([1], .375, 1, None, id='single'),
    pytest.param([.7, 1.3, .9], .31, 7, [.6, 1.1, 1.2], id='fractional'),
    pytest.param([1, .5, 1, 3], 2.75, 7, None, id='many'),
    pytest.param([1, .5, 1, 3], -3.75, 7, None, id='reverse-many'),
    pytest.param([0, 1, 0, 2], 1.25, 7, [1, 0, 2, 0], id='zero-length'),
    pytest.param([1, 2], 4.5, 1, None, id='through'),
    pytest.param([1, 2], -4.5, 1, None, id='reverse-through'),
    pytest.param([1, 2], .75, 7, [2, 3], id='both-feed'),
    pytest.param([1, 2], -.75, 7, [.25, 1], id='both-drain'),
    pytest.param([1, 2], -1.5, 7, [0, 0], id='empty-target'),
    pytest.param([0, 0], 0, 7, None, id='empty-chain'),
    pytest.param([0, 0], .5, 7, [1, 1], id='reactivate'),
    pytest.param([1, 1, 1], 1, 7, None, id='whole-segment'),
    pytest.param([1, 2, 0], 0, 7, [0, 1, 2], id='repartition'),
    pytest.param([1] * 4, None, 129, None, id='mixed-reversal'),
])
def test_transport(level, length, payout, nenv, new_length, tmp_path):
    from neuron_sim.cable.core.cable_material_transport import kernel as transport

    inputs = sample(length, payout, nenv, new_length)
    expected = numpy_ref.run(*inputs)
    with patch.object(numpy_ref, 'run', side_effect=AssertionError):
        kernel = transport.build(len(length), len(length) + 2)
        actual = launch(kernel, inputs, tmp_path / 'first' if level == 'trn2' else None)
    kernel_check(actual, expected, inputs)
    if payout is None:
        reverse = (-inputs[5], inputs[6], None)
        second = (inputs[0], *actual[:4], *reverse)
        expected = numpy_ref.run(inputs[0], *expected[:4], *reverse)
        with patch.object(numpy_ref, 'run', side_effect=AssertionError):
            actual = launch(kernel, second, tmp_path / 'reverse' if level == 'trn2' else None)
        kernel_check(actual, expected, second)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['drop-outgoing', 'keep-marker'])
def test_nki_detect_bad_commit(monkeypatch, fault):
    from neuron_sim.cable.core.cable_material_transport import kernel as transport

    inputs = sample([1, 1, 2], 2.5, 7)
    expected = numpy_ref.run(*inputs)
    emit = transport.emit

    def broken(cx):
        original = cx.fields['marker']
        emit(cx)
        if fault == 'drop-outgoing':
            pair = cx.fields['outgoing']
            cx.issue('fill', pair, pair, 0.)
        else:
            cx.issue('copy', cx.fields['marker'], original)

    monkeypatch.setattr(transport, 'emit', broken)
    # build() keeps one kernel per shape, and the chip rerun wraps it once more: the undecorated builder makes this
    # one from ``broken`` and leaves the kept kernels alone.
    data = transport.pack(*inputs)
    result = transport.unpack(inspect.unwrap(transport.build)(*data.marker.shape[1:]).simulate(data))
    with pytest.raises(AssertionError, match='outgoing' if fault == 'drop-outgoing' else 'marker'):
        kernel_check(result, expected, inputs)
