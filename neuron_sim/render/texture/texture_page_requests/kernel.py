"""Runtime texture demand, one independent request queue per environment."""

from collections import namedtuple
from dataclasses import dataclass, field
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.render.export.render_draw_batches import kernel as render_draw_batches
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('texture_page_requests', ('samples', 'importance', 'visible', 'resident'),
                  ('pages', 'weights', 'count', 'overflow', 'overflow_count'))
TexturePageRequests = namedtuple('TexturePageRequests', BINDING.writes)
_Frame = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class RequestSpec:
    samples: int
    residents: int
    capacity: int
    _kernels: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def bind(pages, weights, visible, resident, capacity):
    shape = weights.shape
    if len(shape) < 2 or pages.shape != (*shape, 4) or visible.shape != shape:
        raise ValueError('expected matching camera samples and four-component keys')
    env = shape[0]
    if resident.ndim != 3 or resident.shape[::2] != (env, 4):
        raise ValueError('expected resident pages (env, slots, 4)')
    if weights.dtype != np.float32 or visible.dtype != np.bool_:
        raise TypeError('expected float32 weights and boolean visibility')
    for keys in (pages, resident):
        if keys.dtype.kind != 'i' or (keys < -2147483648).any() or (keys > 2147483647).any():
            raise ValueError('page keys must fit signed int32')
    if isinstance(capacity, bool) or not isinstance(capacity, (int, np.integer)) or capacity < 0:
        raise ValueError('expected nonnegative integer capacity')
    spec = RequestSpec(prod(shape[1:]), resident.shape[1], int(capacity))
    if not spec.samples:
        pages = np.zeros((env, 1, 4), pages.dtype)
        weights = np.zeros((env, 1), np.float32)
        visible = np.zeros((env, 1), bool)
    if not spec.residents:
        resident = np.full((env, 1, 4), -1, np.int32)
    frame = _Frame(env, np.float32, pages, weights, visible, resident,
                   np.empty((env, capacity, 4), pages.dtype), np.empty((env, capacity), np.float32),
                   np.empty(env, np.int32), np.empty(env, bool), np.empty(env, np.int32))
    return spec, frame


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'finite':
            nisa.activation(dst=_conv._view(slots, dest), data=_conv._view(slots, left), op=nl.is_finite)
        elif kind == 'length':
            dst = _conv._view(slots, dest)
            source = _conv._view(slots, left).broadcast(2, dst.shape[2])
            nisa.tensor_copy(dst=dst, src=source, engine=nisa.vector_engine)
        elif kind == 'limit':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.minimum, operand0=right, engine=nisa.vector_engine)
        else:
            render_draw_batches._execute(slots, (instruction,))


def emit(cx, model, ordinal):
    """Compare blocks of pivots with all runtime keys, then invert retained ranks."""
    fields = cx.fields
    size, slots, capacity = max(model.samples, 1), max(model.residents, 1), model.capacity

    def release(*tiles):
        for tile in tiles:
            cx.release(tile)

    def op(kind, shape, left, right=None, dtype=nl.float32):
        result = cx.temp(*shape, dtype)
        arg = right.ref() if isinstance(right, _conv.Tile) else right
        cx.ops.append((kind, result.ref(), left.ref(), arg))
        engine = {'finite': 'Scalar', 'gather': 'GpSimd', 'lt_int': 'GpSimd', 'eq': 'GpSimd'}.get(kind, 'Vector')
        cx.instructions[engine] += cx.G if kind == 'gather' else 1
        return result

    def blocks(length):
        limit = max(1, 2048 // ((size + slots) * cx.G))
        parts = (length + limit - 1) // limit
        step = (length + parts - 1) // parts
        for start in range(0, length, step):
            yield start, min(step, length - start)

    def pair(tile, start, rows):
        shape = (rows, size)
        return op('across', shape, tile), op('down', shape, tile.rows(start, rows))

    def invert(rank, length):
        index = cx.temp(length, 1, nl.uint32)
        for start, rows in blocks(length):
            shape = (rows, size)
            indices = op('across', shape, rank)
            targets = op('down', shape, ordinal.rows(start, rows))
            hit = op('match', shape, indices, targets)
            release(indices, targets)
            numbers = op('across', shape, ordinal)
            cx.issue('mul', hit, hit, numbers)
            cx.issue('sum_cols', index.rows(start, rows), hit)
            release(numbers, hit)
        return index

    def gather(tile, index):
        return op('gather', index.shape, tile, index, cx.dtypes[tile.slot])

    raw = fields['importance']
    active = op('finite', raw.shape, raw)
    cx.issue('mul', active, active, fields['visible'])
    for component in range(2):
        valid = cx.binary('ge', fields['samples'].cols(component), 0.)
        cx.issue('mul', active, active, valid)
        cx.release(valid)
    clean = cx.select(active, raw, 0.)
    cx.release(active)
    nonpositive = cx.binary('le', clean, 0.)
    cx.issue('lt', nonpositive, nonpositive, 1.)
    cx.issue('mul', clean, clean, nonpositive)
    cx.release(nonpositive)

    def ranks(values, secondary, descending):
        rank = cx.temp(size, 1)
        for start, rows in blocks(size):
            column, pivot = pair(secondary, start, rows)
            earlier = cx.binary('greater', pivot, column)
            release(column, pivot)
            column, pivot = pair(values, start, rows)
            tied = op('match', column.shape, column, pivot)
            better = cx.binary('greater', column, pivot) if descending else cx.binary('greater', pivot, column)
            release(column, pivot)
            cx.issue('mul', earlier, earlier, tied)
            cx.issue('add', earlier, earlier, better)
            cx.issue('sum_cols', rank.rows(start, rows), earlier)
            release(earlier, tied, better)
        return rank

    sequence = ordinal.rows(0, size)
    position = ranks(clean, sequence, False)
    order = invert(position, size)
    cx.release(position)
    weights = gather(clean, order)
    cx.release(clean)
    keys = []
    for component in range(4):
        source = cx.temp(size, 1, nl.int32)
        cx.issue('copy', source, fields['samples'].cols(component))
        keys.append(gather(source, order))
        cx.release(source)
    cx.release(order)
    totals, lexical = cx.temp(size, 1), cx.temp(size, 1)
    for start, rows in blocks(size):
        shape = (rows, size + slots)
        same, earlier = cx.temp(*shape), cx.temp(*shape)
        cx.issue('fill', same, same, 1.)
        cx.issue('fill', earlier, earlier, 0.)
        for component, key in enumerate(keys):
            combined = cx.temp(size + slots, 1, nl.int32)
            cx.issue('copy', combined.rows(0, size), key)
            cx.issue('copy', combined.rows(size, slots), fields['resident'].cols(component))
            column = op('across', shape, combined, dtype=nl.int32)
            pivot = op('down', shape, key.rows(start, rows), dtype=nl.int32)
            equal = op('eq', shape, column, pivot, nl.int32)
            smaller = op('lt_int', shape, column, pivot, nl.int32)
            release(combined, column, pivot)
            cx.issue('mul', smaller, smaller, same)
            cx.issue('add', earlier, earlier, smaller)
            cx.issue('mul', same, same, equal)
            release(equal, smaller)
        cx.issue('sum_cols', lexical.rows(start, rows), earlier)
        cx.release(earlier)
        matches = same.cols(0, size)
        column, pivot = pair(sequence, start, rows)
        previous = cx.binary('greater', pivot, column)
        release(column, pivot)
        cx.issue('mul', previous, previous, matches)
        duplicate, loaded = cx.temp(rows, 1), cx.temp(rows, 1)
        cx.issue('sum_cols', duplicate, previous)
        cx.issue('sum_cols', loaded, same.cols(size, slots))
        cx.issue('add', duplicate, duplicate, loaded)
        cx.issue('lt', duplicate, duplicate, 1.)
        release(previous, loaded)
        values = op('across', matches.shape, weights)
        cx.issue('mul', values, values, matches)
        subtotal = cx.temp(rows, 1)
        cx.issue('sum_cols', subtotal, values)
        total = totals.rows(start, rows)
        cx.issue('fill', total, total, 0.)
        cx.issue('copy_if', total, subtotal, duplicate)
        release(same, values, duplicate, subtotal)
    cx.release(weights)

    missing = cx.binary('le', totals, 0.)
    cx.issue('lt', missing, missing, 1.)
    mask = op('across', (1, size), missing)
    found = cx.temp(1, 1)
    cx.issue('sum_cols', found, mask)
    cx.release(mask)
    count = op('limit', found.shape, found, float(capacity))
    cx.issue('copy', fields['count'], count)
    cx.issue('sub', fields['overflow_count'], found, count)
    cx.issue('greater', fields['overflow'], found, count)
    cx.release(found)
    if capacity:
        rank = ranks(totals, lexical, True)
        retained = cx.select(missing, rank, -1.)
        index = invert(retained, capacity)
        release(rank, retained)
        length = op('length', (capacity, 1), count)
        valid = cx.binary('greater', length, ordinal.rows(0, capacity))
        cx.release(length)
        for component, key in enumerate([*keys, totals]):
            value = gather(key, index)
            dest = fields['weights'] if component == 4 else fields['pages'].cols(component)
            cx.issue('fill', dest, dest, 0. if component == 4 else -1.)
            cx.issue('copy_if', dest, value, valid)
            cx.release(value)
        release(valid, index)
    release(count, missing, lexical, totals, *keys)


def _build(model, group):
    cx = _conv.Context(group)
    size, slots, capacity = max(1, model.samples), max(1, model.residents), model.capacity
    ports = ((size, 4), (size, 1), (size, 1), (slots, 4), (capacity, 4), (capacity, 1), (1, 1), (1, 1), (1, 1))
    outputs = BINDING.writes if capacity else BINDING.writes[2:]
    for name, (rows, width) in zip(BINDING.reads + BINDING.writes, ports, strict=True):
        if rows:
            cx.fields[name] = cx.temp(rows, width, nl.float32 if name in ('importance', 'weights') else nl.int32)
    ordinal = cx.temp(max(size, capacity), 1)
    table = np.broadcast_to(np.arange(max(size, capacity), dtype=np.float32)[:, None], cx.shapes[ordinal.slot]).copy()
    emit(cx, model, ordinal)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    constant = ordinal.slot
    targets = tuple(range(4, constant))
    cx.instructions['DMA'] = 5 + len(targets)

    @nki.jit
    def kernel(samples, importance, visible, resident):
        tiles = [nl.ndarray(shapes[num], dtypes[num], buffer=nl.sbuf) for num in range(len(shapes))]
        nisa.dma_copy(dst=tiles[0], src=samples)
        nisa.dma_copy(dst=tiles[1], src=importance)
        nisa.dma_copy(dst=tiles[2], src=visible)
        nisa.dma_copy(dst=tiles[3], src=resident)
        nisa.dma_copy(dst=tiles[constant], src=_conv.shared_constant(table))
        _execute(tiles, ops)
        results = tuple(nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm) for num in targets)
        for index, num in enumerate(targets):
            nisa.dma_copy(dst=results[index], src=tiles[num])
        return results

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:4], (np.int32, np.float32, np.int32, np.int32), output_names=outputs)


def build(m: RequestSpec, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def texture_page_requests(pages, weights, visible, resident, capacity):
    spec, frame = bind(pages, weights, visible, resident, capacity)
    result = build(spec).simulate(frame)
    return TexturePageRequests(*(getattr(result, name) for name in BINDING.writes))
