"""Resident contact compaction and field-streamed compaction for large layouts."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.slots import contact_sensor_gather as _contact_sensor_gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import Binding

_WIDTH = dict(dist=1, pos=3, frame=9, cand=1, geom=2, dim=1, includemargin=1,
              friction=5, solref=2, solreffriction=2, solimp=5)
_INT = {'flags', 'overflow_count', 'ncon', 'pair_hit', 'contact_cand', 'contact_geom', 'contact_dim'}
_FLOAT_FIELDS = tuple(name for name in _WIDTH if 'contact_' + name not in _INT)
_INT_FIELDS = ('cand', 'geom', 'dim')
BLOCK = 256
BINDING = Binding('_contact_compact', ('cand_dist', 'cand_pos', 'cand_frame', 'pair_hit', 'flags', 'overflow_count'),
                  tuple('contact_' + name for name in _WIDTH) + ('ncon', 'flags', 'overflow_count'))


def _fill(cx, tile, value):
    cx.issue('fill', tile, tile, value)


def execute_ops(slots, ops, lower=_conv.execute_ops):
    """Lower a fused stream, delegating everything except exact counter addition."""
    for instruction in ops:
        op, dst, left, right = instruction
        if op == 'compact_add_int32':
            nisa.tensor_tensor(dst=_conv._view(slots, dst), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.add, engine=nisa.engine.gpsimd)
        else:
            lower(slots, (instruction,))


def _repeat(cx, scalar, dest):
    width = dest.shape[1]
    cx.issue('copy', dest.cols(0), scalar)
    done = 1
    while done < width:
        count = min(done, width - done)
        cx.issue('copy', dest.cols(done, count), dest.cols(0, count))
        done += count


def _parts(record, names):
    offset = 0
    for name in names:
        width = _WIDTH[name]
        yield name, record.cols(offset, width)
        offset += width


def _record(cx, fields, params, index, valid, parts):
    for name, field in parts:
        width = field.shape[1]
        if name in ('dist', 'pos', 'frame', 'cand'):
            if name == 'cand':
                source = cx.temp(1, 1, nl.int32)
                _fill(cx, source, index)
            else:
                source = fields['cand_' + name].rows(index, 1)
            _fill(cx, field, {'dist': CONTACT_INACTIVE_DIST, 'cand': -1}.get(name, 0))
            mask = valid
            if width > 1:
                mask = cx.temp(1, width)
                _repeat(cx, valid, mask)
            cx.issue('copy_if', field, source, mask)
            if width > 1:
                cx.release(mask)
            if name == 'cand':
                cx.release(source)
        else:
            for component, value in enumerate(getattr(params, name)[index].flat):
                _fill(cx, field.cols(component), int(value) if name in _INT_FIELDS else float(np.float32(value)))


def _packets(cx, count):
    return [(names, cx.temp(count, sum(_WIDTH[key] for key in names), dtype))
            for names, dtype in ((_FLOAT_FIELDS, nl.float32), (_INT_FIELDS, nl.int32))]


def _ranked(cx, fields, params, candidates, slots, active, kept):
    """Reduce distance, then reduce original ordinal among remaining ties."""
    count = len(candidates)
    banks, output = _packets(cx, count), _packets(cx, 1)
    depth, ordinal, hits = (cx.temp(1, count) for _ in range(3))
    for local, index in enumerate(candidates):
        valid = active.rows(index, 1)
        for names, bank in banks:
            _record(cx, fields, params, index, valid, _parts(bank.rows(local, 1), names))
        _fill(cx, depth.cols(local), float('inf'))
        cx.issue('copy_if', depth.cols(local), fields['cand_dist'].rows(index, 1), valid)
        _fill(cx, ordinal.cols(local), local)
        cx.issue('copy', hits.cols(local), valid)

    best = cx.temp(1, 1)
    scores, worse, tied = (cx.temp(1, count) for _ in range(3))
    predicate = cx.temp(1, max(bank.shape[1] for _, bank in banks))
    for slot in slots:
        cx.issue('min_cols', best, depth)
        _repeat(cx, best, scores)
        cx.issue('greater', worse, depth, scores)
        cx.issue('copy', scores, ordinal)
        _fill(cx, tied, count)
        cx.issue('copy_if', scores, tied, worse)
        cx.issue('min_cols', best, scores)
        _repeat(cx, best, tied)
        cx.issue('greater', worse, scores, tied)
        cx.issue('lt', tied, worse, 1)
        _fill(cx, scores, count)
        cx.issue('copy_if', ordinal, scores, tied)
        _fill(cx, scores, float('inf'))
        cx.issue('copy_if', depth, scores, tied)
        cx.issue('mul', scores, hits, tied)
        cx.issue('sum_cols', best, scores)
        cx.issue('add', kept, kept, best)
        for (_, bank), (_, record) in zip(banks, output, strict=True):
            cx.issue('copy', record, bank.rows(0, 1))
        for local in range(1, count):
            _repeat(cx, tied.cols(local), predicate)
            for (_, bank), (_, record) in zip(banks, output, strict=True):
                cx.issue('copy_if', record, bank.rows(local, 1), predicate.cols(0, record.shape[1]))
        for names, record in output:
            for name, part in _parts(record, names):
                cx.issue('copy', fields['contact_' + name].rows(slot, 1), part)
    for _, tile in banks + output:
        cx.release(tile)
    for tile in (depth, ordinal, hits, best, scores, worse, tied, predicate):
        cx.release(tile)


def emit_compact(cx, layout, params, fields=None, *, validity=()):
    """Update resident output and diagnostic tiles in place; empty input is a no-op.

    fields defaults to cx.fields. Field rows are slots, columns are flattened
    components; overflow_count has one row. Each (slots, detected) group maps
    static candidate indices in row-major order to rows of a resident one-column
    0/1 tile. Later groups take precedence. No inputs or outputs are released.
    Lower the fused stream with this module's execute_ops (as in _convex).
    """
    if not layout.ncand:
        return
    fields = cx.fields if fields is None else fields
    covered = {}
    for slots, detected in validity:
        indices = np.asarray(slots).ravel()
        if detected.shape != (len(indices), 1):
            raise ValueError('one detection bit per candidate required')
        for row, index in enumerate(indices):
            if not 0 <= index < layout.ncand:
                raise ValueError('validity candidate index outside layout')
            covered[index] = detected.rows(row, 1)
    active = cx.temp(layout.ncand, 1)
    truncated = layout.ncon_max < layout.ncand
    if truncated:
        total = cx.temp(1, 1)
        _fill(cx, total, 0)
    kept = cx.temp(1, 1)
    _fill(cx, kept, 0)
    passing = cx.temp(1, 1)
    for entries in layout.candidates.values():
        for pair, start, width in entries:
            for index in range(start, start + width):
                valid = active.rows(index, 1)
                if index in covered:
                    cx.issue('copy', passing, covered[index])
                else:
                    margin = float(np.float32(params.includemargin[index]))
                    cx.issue('lt', passing, fields['cand_dist'].rows(index, 1), margin)
                _fill(cx, valid, 0)
                cx.issue('copy_if', valid, passing, fields['pair_hit'].rows(pair, 1))
                if truncated:
                    cx.issue('add', total, total, valid)
    cx.release(passing)
    for dim in sorted(set(params.dim)):
        candidates = [index for index, value in enumerate(params.dim) if value == dim]
        slots = [slot for slot, value in enumerate(layout.contact_dim) if value == dim]
        if len(candidates) == len(slots):
            for index, slot in zip(candidates, slots, strict=True):
                valid = active.rows(index, 1)
                parts = ((name, fields['contact_' + name].rows(slot, 1)) for name in _WIDTH)
                _record(cx, fields, params, index, valid, parts)
                cx.issue('add', kept, kept, valid)
        elif slots:
            _ranked(cx, fields, params, candidates, slots, active, kept)
    _finish(cx, fields, kept, total if truncated else None)
    cx.release(active)


def _finish(cx, fields, kept, total):
    cx.issue('copy', fields['ncon'], kept)
    if total is not None:
        cx.issue('sub', total, total, kept)
        delta = cx.temp(1, 1, nl.int32)
        cx.issue('copy', delta, total)
        counter = fields['overflow_count'].cols(flags.counter_index('contact_overflow'))
        cx.ops.append(('compact_add_int32', counter.ref(), counter.ref(), delta.ref()))
        cx.instructions['GpSimd'] += 1
        cx.issue('or_mask', delta, fields['flags'], 1 << flags.bit('CONTACT_OVERFLOW'))
        cx.issue('copy_if', fields['flags'], delta, total)
        cx.release(delta)
        cx.release(total)
    cx.release(kept)


def _constant(cx, values):
    dtype = nl.int32 if values.dtype.kind == 'i' else nl.float32
    tile = cx.temp(len(values), values.size // len(values), dtype)
    array = values.astype(np.int32 if dtype == nl.int32 else np.float32).reshape(tile.shape)
    cx.ops.append(('constant', tile.ref(), np.broadcast_to(array, cx.shapes[tile.slot]).copy(), None))
    cx.instructions['DMA'] += 1
    return tile


def _gather(cx, source, indices):
    width = source.shape[1]
    result = cx.temp(indices.shape[0], width, cx.dtypes[source.slot])
    offsets = cx.temp(*result.shape, nl.uint32)
    for component in range(width):
        cx.ops.append(('contact_offset', offsets.cols(component).ref(), indices.ref(), (width, component)))
        cx.instructions['Vector'] += 1
    cx.ops.append(('contact_gather', result.ref(), source.ref(), offsets.ref()))
    cx.instructions['GpSimd'] += cx.G
    cx.release(offsets)
    return result


def _vector(cx, op, dst, source, scalar=None):
    cx.ops.append((op, dst.ref(), source.ref(), scalar.ref() if scalar else None))
    cx.instructions['Vector'] += 1


def _select_sources(cx, layout, params, dist, active):
    """Keep global indices, not payload banks, live across stable top-k reductions."""
    selected = cx.temp(layout.ncon_max, 1, nl.int32)
    for dim in np.unique(layout.contact_dim):
        indices = np.flatnonzero(params.dim == dim)
        slots = np.flatnonzero(layout.contact_dim == dim)
        ordinal = _constant(cx, indices.astype(np.float32))
        if len(indices) == len(slots):
            cx.issue('copy', selected.rows(int(slots[0]), len(slots)), ordinal)
        else:
            hits = _gather(cx, active, ordinal)
            values = _gather(cx, dist, ordinal)
            depth = cx.select(hits, values, float('inf'))
            cx.release(values)
            cx.release(hits)
            best = cx.temp(1, 1)
            mask, scores = (cx.temp(len(indices), 1) for _ in range(2))
            for slot in slots:
                _vector(cx, 'minimum', best, depth)
                _vector(cx, 'equal_rows', mask, depth, best)
                _fill(cx, scores, layout.ncand)
                cx.issue('copy_if', scores, ordinal, mask)
                _vector(cx, 'minimum', best, scores)
                cx.issue('copy', selected.rows(int(slot), 1), best)
                _vector(cx, 'equal_rows', mask, ordinal, best)
                _fill(cx, scores, layout.ncand)
                cx.issue('copy_if', ordinal, scores, mask)
                _fill(cx, scores, float('inf'))
                cx.issue('copy_if', depth, scores, mask)
            for tile in (best, mask, scores, depth):
                cx.release(tile)
        cx.release(ordinal)
    return selected


def _blocks(count):
    for start in range(0, count, BLOCK):
        yield start, min(BLOCK, count - start)


def _stream_ops(slots, ops, inputs, outputs):
    for instruction in ops:
        op, dest, left, right = instruction
        if op == 'load':
            nisa.dma_copy(dst=_conv._view(slots, dest), src=inputs[left][:, :, dest[1]:dest[2], :])
        elif op == 'store':
            nisa.dma_copy(dst=outputs[left][:, :, right:right+dest[2]-dest[1], :], src=_conv._view(slots, dest))
        elif op == 'constant':
            nisa.dma_copy(dst=_conv._view(slots, dest), src=_conv.shared_constant(left))
        elif op in ('minimum', 'sum'):
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, left), axis=(2, 3),
                               op=nl.min if op == 'minimum' else nl.add, engine=nisa.vector_engine)
        elif op == 'equal_rows':
            dst = _conv._view(slots, dest)
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left), op=nl.equal,
                               data2=_conv._view(slots, right).broadcast(2, dst.shape[2]), engine=nisa.vector_engine)
        else:
            _contact_sensor_gather.execute_ops(slots, (instruction,), execute_ops)


def streamed(model, group, probe=False):
    """Stage one candidate field at a time and drain selected rows in bounded blocks."""
    layout, params = make_contact_layout(model), make_contact_params(model)
    cx = _conv.Context(group)
    dims = {'contact_' + key: (layout.ncon_max, width) for key, width in _WIDTH.items()}
    dims.update(cand_dist=(layout.ncand, 1), cand_pos=(layout.ncand, 3), cand_frame=(layout.ncand, 9),
                pair_hit=(layout.npair, 1), flags=(1, 1), ncon=(1, 1), has_contact=(1, 1),
                overflow_count=(1, getattr(model, 'noverflow', max(1, flags.counter_count()))))
    reads = BINDING.reads
    writes = tuple(name for name in BINDING.writes if dims[name][0])
    if probe:
        writes += ('has_contact',)

    def load(name):
        tile = cx.temp(*dims[name], nl.int32 if name in _INT else nl.float32)
        for start, count in _blocks(tile.shape[0]):
            cx.ops.append(('load', tile.rows(start, count).ref(), reads.index(name), None))
            cx.instructions['DMA'] += 1
        return tile

    def store(name, tile, start=0):
        cx.ops.append(('store', tile.ref(), writes.index(name), start))
        cx.instructions['DMA'] += 1
        cx.release(tile)

    owners = np.empty(layout.ncand, np.int32)
    for entries in layout.candidates.values():
        for pair, start, width in entries:
            owners[start:start + width] = pair
    hits, mapping = load('pair_hit'), _constant(cx, owners)
    gate = _gather(cx, hits, mapping)
    cx.release(hits)
    cx.release(mapping)
    dist, margin = load('cand_dist'), _constant(cx, params.includemargin)
    active = cx.binary('greater', margin, dist)
    cx.issue('mul', active, active, gate)
    cx.release(margin)
    cx.release(gate)
    total = None
    if layout.ncon_max < layout.ncand:
        total = cx.temp(1, 1)
        _vector(cx, 'sum', total, active)
    kept = cx.temp(1, 1)
    if layout.ncon_max:
        selected = _select_sources(cx, layout, params, dist, active)
        valid = _gather(cx, active, selected)
        _vector(cx, 'sum', kept, valid)
        cx.release(active)
        for name, width in _WIDTH.items():
            if name == 'cand':
                source = selected
            elif name == 'dist':
                source = dist
            elif name in ('pos', 'frame'):
                source = load('cand_' + name)
            else:
                source = _constant(cx, getattr(params, name))
            for start, count in _blocks(layout.ncon_max):
                indices = selected.rows(start, count)
                block = indices if name == 'cand' else _gather(cx, source, indices)
                if name in ('cand', 'dist', 'pos', 'frame'):
                    output = cx.temp(count, width, cx.dtypes[source.slot])
                    _fill(cx, output, {'cand': -1, 'dist': CONTACT_INACTIVE_DIST}.get(name, 0))
                    predicate = valid.rows(start, count)
                    if width > 1:
                        predicate = cx.temp(count, width)
                        _repeat(cx, valid.rows(start, count), predicate)
                    cx.issue('copy_if', output, block, predicate)
                    if width > 1:
                        cx.release(predicate)
                    if name != 'cand':
                        cx.release(block)
                    block = output
                store('contact_' + name, block, start)
            if name != 'cand':
                cx.release(source)
        cx.release(selected)
        cx.release(valid)
    else:
        _fill(cx, kept, 0)
        cx.release(active)
        cx.release(dist)
    fields = dict(flags=load('flags'), overflow_count=load('overflow_count'), ncon=cx.temp(1, 1, nl.int32))
    _finish(cx, fields, kept, total)
    if probe:
        fields['has_contact'] = cx.temp(1, 1, nl.int32)
        cx.issue('ge', fields['has_contact'], fields['ncon'], 1)
    for name, tile in fields.items():
        store(name, tile)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    output_shapes = tuple((128, group, *dims[name]) for name in writes)
    output_types = tuple(nl.int32 if name in _INT or name == 'has_contact' else nl.float32 for name in writes)

    @nki.jit
    def kernel(distances, positions, frames, pair_hit, status, counters):
        inputs = (distances, positions, frames, pair_hit, status, counters)
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        outputs = [nl.ndarray(output_shapes[index], output_types[index], buffer=nl.shared_hbm)
                   for index in range(len(output_shapes))]
        _stream_ops(slots, ops, inputs, outputs)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, reads, BINDING.writes, group, cx.instructions, cx.peak, kernel,
                        tuple((128, group, *dims[name]) for name in reads),
                        tuple(np.int32 if name in _INT else np.float32 for name in reads), reads, writes)


def build(m, G=1):
    """Measurement wrapper only; copy results out of the producer's context."""
    layout = make_contact_layout(m)
    if layout.ncand > BLOCK:
        return streamed(m, G, probe=True)
    cx = _conv.Context(G)
    shapes = {'contact_' + key: (layout.ncon_max, width) for key, width in _WIDTH.items()}
    shapes.update(cand_dist=(layout.ncand, 1), cand_pos=(layout.ncand, 3), cand_frame=(layout.ncand, 9),
                  pair_hit=(layout.npair, 1), flags=(1, 1), ncon=(1, 1),
                  overflow_count=(1, getattr(m, 'noverflow', max(1, flags.counter_count()))))
    reads = BINDING.reads if layout.ncand else ('flags', 'overflow_count', 'ncon')
    writes = tuple(key for key in BINDING.writes if shapes[key][0])
    for name in dict.fromkeys((*reads, *writes)):
        cx.fields[name] = cx.temp(*shapes[name], nl.int32 if name in _INT else nl.float32)
    emit_compact(cx, layout, make_contact_params(m))
    has_contact = cx.temp(1, 1, nl.int32)
    cx.issue('ge', has_contact, cx.fields['ncon'], 1)
    outputs = (*tuple(cx.fields[name].slot for name in writes), has_contact.slot)
    sizes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def probe(first, second, third, fourth=None, fifth=None, sixth=None):
        inputs = (first, second, third, fourth, fifth, sixth)
        tiles = [nl.ndarray(sizes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(sizes))]
        for index in range(count):
            nisa.dma_copy(dst=tiles[index], src=inputs[index])
        execute_ops(tiles, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(sizes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            result.append(out)
        return tuple(result)

    bound = cx.slot_bytes
    if bound > _conv.CAPACITY:
        raise _conv.CapacityError(f'{bound} bytes/partition exceeds {_conv.CAPACITY}')
    return _conv.Kernel(BINDING.segment, reads, BINDING.writes, G, cx.instructions, bound, probe,
                        sizes[:count], tuple(np.int32 if key in _INT else np.float32 for key in reads),
                        output_names=(*writes, 'has_contact'))
