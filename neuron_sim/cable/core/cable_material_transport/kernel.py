"""Stream source intervals across all cable destinations in SBUF."""

from functools import lru_cache
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class


class Inflow(NamedTuple):
    density: np.ndarray
    velocity: np.ndarray
    marker: np.ndarray
    scalar: np.ndarray


class Flux(NamedTuple):
    mass: np.ndarray
    momentum: np.ndarray
    marker_mass: np.ndarray
    scalar_mass: np.ndarray


class CableMaterialTransport(NamedTuple):
    mass: np.ndarray
    momentum: np.ndarray
    marker: np.ndarray
    scalar: np.ndarray
    node_mass: np.ndarray
    velocity: np.ndarray
    incoming: Flux
    outgoing: Flux


BINDING = Binding('cable_material_transport',
                  ('length', 'mass', 'momentum', 'marker', 'scalar', 'payout', 'density', 'feed_velocity',
                   'feed_marker', 'feed_scalar', 'new_length'), CableMaterialTransport._fields)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _inverse(cx, value):
    empty = cx.binary('le', value, 0.)
    positive = cx.binary('lt', empty, 1.)
    cx.release(empty)
    result = emit_recip_or(cx, value, positive, 0.)
    cx.release(positive)
    return result


def _extreme(cx, first, second, maximum):
    larger = cx.binary('greater', first, second)
    result = cx.select(larger, first, second) if maximum else cx.select(larger, second, first)
    cx.release(larger)
    return result


def _edges(cx, length):
    count = length.shape[0]
    edges = cx.temp(count + 3, 1)
    cx.issue('fill', edges.rows(1, 1), edges.rows(1, 1), 0.)
    for index in range(count):
        cx.issue('add', edges.rows(index + 2, 1), edges.rows(index + 1, 1), length.rows(index, 1))
    return edges


def _ends(cx, tile):
    rows, width = tile.shape
    pair = cx.temp(2, width)
    for side, index in enumerate((0, rows - 1)):
        cx.issue('copy', pair.rows(side, 1), tile.rows(index, 1))
    return pair


def _sources(cx, widths):
    fields = cx.fields
    count, labels = fields['marker'].shape
    feed = _ends(cx, widths)
    cx.issue('mul', feed, feed, fields['density'])
    totals = cx.temp(count + 2, 5 + labels)
    for is_feed, mass, vector, marker, scalar in (
        (False, fields['mass'], fields['momentum'], fields['marker'], fields['scalar']),
        (True, feed, fields['feed_velocity'], fields['feed_marker'], fields['feed_scalar']),
    ):
        empty = cx.binary('le', mass, 0.)
        zero = cx.binary('fill', mass, 0.)
        channels = [mass, *(vector.cols(axis) for axis in range(3)),
                    *(marker.cols(label) for label in range(labels)), scalar]
        for column, value in enumerate(channels):
            specific = column >= 4 or (is_feed and column > 0)
            work = cx.binary('mul', mass, value) if specific else cx.binary('copy', value)
            cx.issue('copy_if', work, zero, empty)
            target = totals.cols(column)
            if is_feed:
                for side, index in enumerate((0, count + 1)):
                    cx.issue('copy', target.rows(index, 1), work.rows(side, 1))
            else:
                cx.issue('copy', target.rows(1, count), work)
            cx.release(work)
        cx.release(empty)
        cx.release(zero)
    cx.release(feed)
    return totals


def _remap(cx, old, new, widths, totals):
    rows, channels = totals.shape
    inverse = _inverse(cx, widths)
    moved = cx.binary('fill', totals, 0.)
    ones = cx.binary('fill', widths, 1.)
    for index in range(rows):
        start = cx.binary('mul_rows', ones, old.rows(index, 1))
        stop = cx.binary('mul_rows', ones, old.rows(index + 1, 1))
        lower = _extreme(cx, start, new.rows(0, rows), True)
        upper = _extreme(cx, stop, new.rows(1, rows), False)
        overlap = cx.binary('sub', upper, lower)
        for tile in (start, stop, lower, upper):
            cx.release(tile)
        empty = cx.binary('le', overlap, 0.)
        span = cx.binary('mul_rows', ones, widths.rows(index, 1))
        partial = cx.binary('greater', span, overlap)
        fraction = cx.binary('mul_rows', overlap, inverse.rows(index, 1))
        weight = cx.select(partial, fraction, 1.)
        cx.issue('fill', span, span, 0.)
        cx.issue('copy_if', weight, span, empty)
        for tile in (overlap, empty, span, partial, fraction):
            cx.release(tile)
        for column in range(channels):
            contribution = cx.binary('mul_rows', weight, totals.rows(index, 1).cols(column))
            cx.issue('add', moved.cols(column), moved.cols(column), contribution)
            cx.release(contribution)
        cx.release(weight)
    cx.release(ones)
    cx.release(inverse)
    return moved


def _nodes(cx, state):
    count = state.shape[0]
    half = cx.binary('scale', state.cols(0, 4), .5)
    nodes = cx.temp(count + 1, 4)
    cx.issue('fill', nodes, nodes, 0.)
    cx.issue('copy', nodes.rows(0, count), half)
    cx.issue('add', nodes.rows(1, count), nodes.rows(1, count), half)
    cx.release(half)
    mass = cx.binary('copy', nodes.cols(0))
    velocity = cx.temp(count + 1, 3)
    inverse = _inverse(cx, mass)
    for axis in range(3):
        cx.issue('mul', velocity.cols(axis), nodes.cols(axis + 1), inverse)
    cx.release(inverse)
    cx.release(nodes)
    cx.fields.update(node_mass=mass, velocity=velocity)


def emit(cx):
    """Use common exterior edges so through-flow also lands in a drain."""
    fields = cx.fields
    count, labels = fields['marker'].shape
    old = _edges(cx, fields['length'])
    new = _edges(cx, fields['new_length'])
    for index in range(1, count + 2):
        edge = new.rows(index, 1)
        cx.issue('sub', edge, edge, fields['payout'])
    for index, end in ((1, 0), (count + 1, count + 2)):
        outer = _extreme(cx, old.rows(index, 1), new.rows(index, 1), end != 0)
        for edges in (old, new):
            cx.issue('copy', edges.rows(end, 1), outer)
        cx.release(outer)
    widths = cx.binary('sub', old.rows(1, count + 2), old.rows(0, count + 2))
    totals = _sources(cx, widths)
    moved = _remap(cx, old, new, widths, totals)
    fields.update(incoming=_ends(cx, totals), outgoing=_ends(cx, moved))
    cx.release(totals)
    cx.release(widths)
    state = moved.rows(1, count)
    _nodes(cx, state)
    mass = cx.binary('copy', state.cols(0))
    inverse = _inverse(cx, mass)
    delta = cx.binary('sub', old.rows(1, count + 1), new.rows(1, count + 1))
    same = cx.binary('lt', delta, 0.)
    cx.issue('le', delta, delta, 0.)
    cx.issue('sub', same, delta, same)
    unchanged = cx.binary('mul', same.rows(0, count), same.rows(1, count))
    empty = cx.binary('le', mass, 0.)
    zero = cx.binary('fill', mass, 0.)
    cx.issue('copy_if', unchanged, zero, empty)
    carried = cx.temp(count, labels)
    scalar = cx.temp(count, 1)
    for column in range(labels + 1):
        dst = carried.cols(column) if column < labels else scalar
        original = fields['marker'].cols(column) if column < labels else fields['scalar']
        cx.issue('mul', dst, state.cols(4 + column), inverse)
        cx.issue('copy_if', dst, original, unchanged)
    fields.update(mass=mass, momentum=cx.binary('copy', state.cols(1, 3)), marker=carried, scalar=scalar)
    for tile in (old, new, moved, inverse, delta, same, unchanged, empty, zero):
        cx.release(tile)


@lru_cache(maxsize=32)
def build(nseg=1, nlabel=1, G=1):
    """Specialize only segment count, label count and physical group width. One kernel per specialization: the
    device caches its compiled program by the kernel function, so a new function per call would compile on
    every trainium launch."""
    if type(nseg) is not int or nseg < 1 or type(nlabel) is not int or nlabel < 1:
        raise ValueError('expected positive segment and label counts')
    cx = _conv.Context(G)
    specs = ((nseg, 1), (nseg, 1), (nseg, 3), (nseg, nlabel), (nseg, 1), (1, 1),
             (2, 1), (2, 3), (2, nlabel), (2, 1), (nseg, 1))
    for name, shape in zip(BINDING.reads, specs, strict=True):
        cx.fields[name] = cx.temp(*shape)
    emit(cx)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(specs) + len(outputs)

    @nki.jit
    def kernel(length, mass, momentum, marker, scalar, payout, density, feed_velocity, feed_marker, feed_scalar,
               new_length):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        inputs = (length, mass, momentum, marker, scalar, payout, density, feed_velocity, feed_marker, feed_scalar,
                  new_length)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(specs)])


def pack(length, mass, momentum, marker, scalar, payout, inflow, new_length=None):
    if mass.ndim != 2 or mass.dtype != np.float32:
        raise ValueError('expected float32 mass of shape (nenv, nseg)')
    nenv, count = mass.shape
    labels = np.shape(marker)[-1]

    def field(value, *shape):
        array = np.broadcast_to(np.asarray(value, np.float32), (nenv, *shape))
        if not np.isfinite(array).all():
            raise ValueError('expected finite material data')
        return array

    length = field(length, count)
    new_length = length if new_length is None else field(new_length, count)
    density = field(inflow.density, 2)
    if not np.isfinite(mass).all() or not all((value >= 0).all() for value in (mass, length, new_length, density)):
        raise ValueError('expected finite nonnegative lengths, masses and densities')
    return _Data(nenv, mass.dtype, length, mass, field(momentum, count, 3), field(marker, count, labels),
                 field(scalar, count), field(payout), density, field(inflow.velocity, 2, 3),
                 field(inflow.marker, 2, labels), field(inflow.scalar, 2), new_length,
                 np.empty((nenv, count + 1), np.float32), np.empty((nenv, count + 1, 3), np.float32),
                 np.empty((nenv, 2, labels + 5), np.float32), np.empty((nenv, 2, labels + 5), np.float32))


def unpack(data):
    def flux(pair):
        return Flux(pair[..., 0], pair[..., 1:4], pair[..., 4:-1], pair[..., -1])

    return CableMaterialTransport(data.mass, data.momentum, data.marker, data.scalar, data.node_mass, data.velocity,
                                  flux(data.incoming), flux(data.outgoing))


def run(length, mass, momentum, marker, scalar, payout, inflow, new_length=None):
    data = pack(length, mass, momentum, marker, scalar, payout, inflow, new_length)
    return unpack(build(*data.marker.shape[1:]).simulate(data))
