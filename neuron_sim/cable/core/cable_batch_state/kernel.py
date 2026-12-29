"""Restore a batch of sparse cable grids and advance relaxation on the restored tiles."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.cable.core.cable_remesh import kernel as cable_remesh
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.cable.core.cable_remesh.kernel import _digits, _scratch
from neuron_sim.cable.core.cable_viscoelastic.kernel import _positive, _relax
from neuron_sim.primitives.prim_recip import emit_div_rounded
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('cable_batch_state', ('old_ids', 'old', 'new_ids', 'initial', 'keys', 'materials', 'dt', 'masks'),
                  ('ids', 'restored', 'response', 'fractions'))
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


class Frame(NamedTuple):
    restored: object
    state: object
    tension: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    fractions: np.ndarray


def _execute(slots, ops):
    for kind, dest, left, right in ops:
        if kind == 'copy_point':
            result = _conv._view(slots, dest)
            row = _conv._view(slots, left).broadcast(2, result.shape[2])
            mask = _conv._view(slots, right).view(nl.uint32).broadcast(3, result.shape[3])
            nisa.tensor_copy_predicated(dst=result, src=row, predicate=mask)
        elif kind in ('pair_eq', 'pair_gt', 'pair_min', 'pair_max'):
            result = _conv._view(slots, dest)
            first = _conv._view(slots, left).broadcast(3, result.shape[3])
            second = _conv._view(slots, right).permute((0, 1, 3, 2)).broadcast(2, result.shape[2])
            func = (nl.equal if kind == 'pair_eq' else nl.greater if kind == 'pair_gt' else
                    nl.minimum if kind == 'pair_min' else nl.maximum)
            nisa.tensor_tensor(dst=result, data1=first, data2=second, op=func, engine=nisa.vector_engine)
        else:
            _matvec.execute_ops(slots, ((kind, dest, left, right),), cable_remesh._execute)


def _pair(cx, kind, first, second):
    result = cx.temp(first.shape[0], second.shape[0])
    cx.ops.append(('pair_' + kind, result.ref(), first.ref(), second.ref()))
    cx.instructions['Vector'] += 1
    return result


def _expand(cx, tile, width):
    result = cx.temp(tile.shape[0], width)
    cx.ops.append(('expand', result.ref(), tile.ref(), 3))
    cx.instructions['Vector'] += 1
    return result


def _reduce(cx, matrix, kind='sum_cols'):
    result = cx.temp(matrix.shape[0], 1)
    cx.issue(kind, result, matrix)
    return result


def _match(cx, target, source):
    mask = _pair(cx, 'eq', target.cols(0), source.cols(0))
    for digit in (1, 2):
        cx.issue('mul', mask, mask, _pair(cx, 'eq', target.cols(digit), source.cols(digit)))
    return mask


class _Grid(NamedTuple):
    live: _conv.Tile
    arc: _conv.Tile
    next_node: _conv.Tile
    edge: _conv.Tile
    left: _conv.Tile
    right: _conv.Tile
    width: _conv.Tile


def _grid(cx, ids, values, indices, capacity):
    """Reverse scan per cable; each edge belongs to its smaller storage slot."""
    live = cx.binary('ge', ids.cols(6), 0.)
    arc = cx.select(live, values.cols(0), 0.)
    successor = cx.binary('fill', live, -1.)
    for start in range(0, live.shape[0], capacity):
        for index in reversed(range(start, start + capacity - 1)):
            dest = successor.rows(index, 1)
            cx.issue('copy', dest, successor.rows(index + 1, 1))
            cx.issue('copy_if', dest, indices.rows(index + 1, 1), live.rows(index + 1, 1))
    edge = cx.binary('mul', live, cx.binary('ge', successor, 0.))
    next_node = _pair(cx, 'eq', cx.select(edge, successor, -1.), indices)
    end = _matvec.emit_jv(cx, next_node, arc)
    left = cx.select(ids.cols(3), end, arc)
    right = cx.select(ids.cols(3), arc, end)
    return _Grid(live, arc, next_node, edge, left, right, cx.select(edge, cx.binary('sub', right, left), 1.))


def _motion(cx, old, new, claim, restored, source, target):
    op = cx.binary
    fixed = target.cols(7)
    exact = op('mul', claim, _pair(cx, 'eq', new.arc, old.arc))
    anchored = _matvec.emit_jv(cx, exact, source.cols(7))
    inside = op('mul', claim, _pair(cx, 'gt', new.arc, old.left))
    cx.issue('mul', inside, inside, _matvec.emit_transpose(cx, _pair(cx, 'gt', old.right, new.arc)))
    cx.issue('mul', inside, inside, _matvec.emit_transpose(cx, _expand(cx, old.edge, inside.shape[0])))
    interior = _reduce(cx, inside)
    use = op('mul', op('le', fixed, 0.), interior)
    keep = cx.select(fixed, anchored, op('fill', fixed, 1.))
    cx.issue('mul', exact, exact, _expand(cx, keep, exact.shape[1]))
    for index in range(exact.shape[1]):
        row = cx.fields['old'].rows(index, 1).cols(1, 6)
        cx.ops.append(('copy_point', restored.cols(1, 6).ref(), row.ref(), exact.cols(index).ref()))
        cx.instructions['Vector'] += 1
    start = _matvec.emit_jv(cx, inside, old.left)
    width = cx.select(interior, _matvec.emit_jv(cx, inside, old.width), 1.)
    weight = emit_div_rounded(cx, op('sub', new.arc, start), width, exact=True)
    complement = op('sub', op('fill', weight, 1.), weight)
    for col in range(1, 7):
        with _scratch(cx):
            value = cx.select(old.live, cx.fields['old'].cols(col), 0.)
            end = _matvec.emit_jv(cx, old.next_node, value)
            low = cx.select(source.cols(3), end, value)
            high = cx.select(source.cols(3), value, end)
            interp = op('add', op('mul', complement, _matvec.emit_jv(cx, inside, low)),
                        op('mul', weight, _matvec.emit_jv(cx, inside, high)))
            cx.issue('copy_if', restored.cols(col), interp, use)


def _transfer(cx, old, new, claim, restored, fractions):
    op = cx.binary
    source, initial = cx.fields['old'], cx.fields['initial']
    count = claim.shape[0]
    overlap = op('sub', _pair(cx, 'min', new.right, old.right), _pair(cx, 'max', new.left, old.left))
    valid = op('mul', _expand(cx, new.edge, count), _matvec.emit_transpose(cx, _expand(cx, old.edge, count)))
    hit = op('mul', op('mul', valid, claim), op('greater', overlap, op('fill', overlap, 0.)))
    widths = _matvec.emit_transpose(cx, _expand(cx, old.width, count))
    ratio = emit_div_rounded(cx, cx.select(hit, overlap, 0.), widths, exact=True)
    whole = op('ge', op('sub', overlap, widths), 0.)
    cx.issue('copy', fractions, cx.select(hit, cx.select(whole, op('fill', ratio, 1.), ratio), 0.))
    moved = op('ge', _reduce(cx, hit), 1.)
    same = op('mul', hit, _pair(cx, 'eq', new.left, old.left))
    cx.issue('mul', same, same, _pair(cx, 'eq', new.right, old.right))
    span = _matvec.emit_transpose(cx, _expand(cx, old.arc, count))
    before = _reduce(cx, cx.select(claim, span, float('inf')), 'min_cols')
    after = _reduce(cx, cx.select(claim, op('neg', span), float('inf')), 'min_cols')
    gap = op('add', _positive(cx, op('sub', before, new.left)), _positive(cx, op('add', new.right, after)))
    feed = emit_div_rounded(cx, cx.select(moved, gap, 0.), new.width, exact=True)
    for col in range(7, 15):
        with _scratch(cx):
            value = cx.select(old.edge, source.cols(col), 0.)
            fresh = cx.select(new.edge, initial.cols(col), 0.)
            if col == 14:
                temperature = _matvec.emit_jv(cx, same, value)
                value = op('mul', value, cx.select(old.edge, source.cols(8), 0.))
                fresh = op('mul', fresh, cx.select(new.edge, initial.cols(8), 0.))
            total = op('add', _matvec.emit_jv(cx, fractions, value), op('mul', feed, fresh))
            if col == 14:
                mass = cx.select(new.edge, restored.cols(8), 0.)
                positive = op('greater', mass, op('fill', mass, 0.))
                specific = emit_div_rounded(cx, total, cx.select(positive, mass, 1.), exact=True)
                total = cx.select(positive, cx.select(_reduce(cx, same), temperature, specific), 0.)
            cx.issue('copy_if', restored.cols(col), total, moved)


def _advance(cx, grid, ids, restored, response):
    op = cx.binary
    fields = cx.fields
    binding = _match(cx, ids, op('copy', fields['keys']))
    stiffness, transient, tau, expansion, reference = (
        _matvec.emit_jv(cx, binding, fields['materials'].cols(col)) for col in range(5))
    edge = grid.edge
    tangent = cx.temp(edge.shape[0], 3)
    for axis in range(3):
        position = cx.select(grid.live, restored.cols(1 + axis), 0.)
        delta = op('sub', _matvec.emit_jv(cx, grid.next_node, position), position)
        cx.issue('copy', tangent.cols(axis), cx.select(edge, delta, 0.))
    length, _ = _unit_and_length(cx, tangent)
    delta = op('sub', cx.select(edge, restored.cols(14), 0.), reference)
    factor = op('offset', op('mul', expansion, delta), 1.)
    rest = op('add', op('mul', factor, cx.select(edge, restored.cols(7), 0.)), cx.select(edge, restored.cols(12), 0.))
    cx.fields = dict(stiffness=stiffness, transient_stiffness=transient, relaxation_time=cx.select(edge, tau, 1.),
                     edge_valid=edge, internal_extension=cx.select(edge, restored.cols(13), 0.), dt=fields['dt'])
    tension = _relax(cx, _positive(cx, op('sub', length, rest)))
    cx.issue('copy', response.cols(0), cx.select(edge, cx.fields['internal_extension'], restored.cols(13)))
    cx.fields = fields
    cx.issue('copy', response.cols(1), tension)
    for axis in range(3):
        force = op('mul', tangent.cols(axis), tension)
        load = op('sub', force, _matvec.emit_jtf(cx, grid.next_node, force))
        cx.issue('copy', response.cols(2 + axis), load)
        cx.issue('copy', response.cols(5 + axis), cx.select(ids.cols(7), op('neg', load), 0.))


def emit(cx, capacity):
    fields = cx.fields
    count = fields['old'].shape[0]
    ids = cx.temp(count, 8, nl.int32)
    restored, response, fractions = (cx.temp(count, width) for width in (15, 8, count))
    with _scratch(cx):
        source, target, masks = (cx.binary('copy', fields[name]) for name in ('old_ids', 'new_ids', 'masks'))
        active = masks.cols(0)
        indices = cx.temp(count, 1)
        for index in range(count):
            cx.issue('fill', indices.rows(index, 1), indices.rows(index, 1), float(index))
        old = _grid(cx, source, fields['old'], indices, capacity)
        new = _grid(cx, target, fields['initial'], indices, capacity)
        claim = _match(cx, target, source)
        retain = cx.binary('mul', new.live, cx.binary('mul', active, cx.binary('le', masks.cols(1), 0.)))
        cx.issue('mul', claim, claim, _expand(cx, retain, count))
        cx.issue('mul', claim, claim, _matvec.emit_transpose(cx, _expand(cx, old.live, count)))
        cx.issue('copy', restored, fields['initial'])
        with _scratch(cx):
            _motion(cx, old, new, claim, restored, source, target)
        with _scratch(cx):
            _transfer(cx, old, new, claim, restored, fractions)
        _advance(cx, new, target, restored, response)
        frozen = cx.binary('le', active, 0.)
        cx.issue('copy', ids, cx.select(_expand(cx, active, 8), target, source))
        cx.issue('copy_if', restored, fields['old'], _expand(cx, frozen, 15))
        cx.issue('copy_if', response.cols(0), restored.cols(13), frozen)
        cx.issue('copy_if', response.cols(1, 7), cx.binary('fill', response.cols(1, 7), 0.), _expand(cx, frozen, 7))
    fields.update(ids=ids, restored=restored, response=response, fractions=fractions)


def build(ncable, capacity, nmaterial=None, G=1):
    nmaterial = ncable if nmaterial is None else nmaterial
    if any(type(size) is not int or size < 1 for size in (ncable, capacity, nmaterial)):
        raise ValueError('expected positive static cable, node and material capacities')
    count = ncable * capacity
    specs = ((count, 8), (count, 15)) * 2 + ((nmaterial, 3), (nmaterial, 5), (count, 1), (count, 2))
    cx = _conv.Context(G)
    types = (np.int32, np.float32) * 3 + (np.float32, np.int32)
    for name, shape, dtype in zip(BINDING.reads, specs, types, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if dtype == np.int32 else nl.float32)
    emit(cx, capacity)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    outputs = tuple(cx.fields[key].slot for key in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(specs) + len(outputs)

    @nki.jit
    def kernel(old_ids, old, new_ids, initial, keys, materials, dt, masks):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, arg in enumerate((old_ids, old, new_ids, initial, keys, materials, dt, masks)):
            nisa.dma_copy(dst=slots[index], src=arg)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(specs)], types)


def _pack(state):
    shape = state.arc.shape
    if any(field.dtype != np.float32 for field in (state.arc, *state[5:])):
        raise TypeError('expected float32 cable state')
    ids = np.empty((*shape, 8), np.int32)
    ids[..., :3] = _digits(state.cable_id).transpose(0, 2, 1)[:, :, None]
    ids[..., 3] = state.reverse[..., None]
    ids[..., 4:7] = np.moveaxis(_digits(state.node_id), 1, -1)
    ids[..., 7] = state.fixed
    values = np.zeros((*shape, 15), np.float32)
    values[..., 0] = state.arc
    values[..., 1:4], values[..., 4:7] = state.position, state.velocity
    values[..., :-1, 7:] = np.concatenate([field if field.ndim == 4 else field[..., None] for field in state[7:]],
                                          axis=-1)
    return ids, values


def bind(bindings, previous, initial, dt, *, selected=True, reset=False):
    """Pack raw snapshots and an unordered shared ID table, without resolving any claims."""
    shape = previous.arc.shape
    if shape != initial.arc.shape:
        raise ValueError('expected matching batch layouts')
    count, cables, capacity = shape
    keys = _digits(np.array([list(bindings) or [-1]], np.int64)).transpose(0, 2, 1)
    materials = np.asarray(list(bindings.values()) or [(0, 0, 1, 0, 0)], np.float32)
    step = np.broadcast_to(np.asarray(dt, np.float32), (count,))
    masks = np.stack([np.broadcast_to(mask, (count,)) for mask in (selected, reset)], axis=-1)
    if masks.dtype != bool:
        raise TypeError('expected boolean environment masks')
    return _Data(count, np.float32, *_pack(previous), *_pack(initial), np.broadcast_to(keys, (count, *keys.shape[1:])),
                 np.broadcast_to(materials, (count, *materials.shape)), np.broadcast_to(step[:, None, None], shape),
                 np.broadcast_to(masks[:, None, None, :], (*shape, 2)).astype(np.int32),
                 np.empty((*shape, 8), np.int32),
                 np.empty((*shape, 15), np.float32), np.empty((*shape, 8), np.float32),
                 np.empty((*shape, cables, capacity), np.float32))


def unpack(data, template):
    def identity(digits):
        low, middle, high = np.moveaxis(digits.astype(np.int64), -1, 0)
        return low | (middle << 21) | (high << 42)

    ids, values, response = data.ids, data.restored, data.response
    edge = values[..., :-1, :]
    restored = type(template)(identity(ids[:, :, 0, :3]), ids[:, :, 0, 3].astype(bool), identity(ids[..., 4:7]),
                              values[..., 0], ids[..., 7].astype(bool), values[..., 1:4], values[..., 4:7],
                              edge[..., 7], edge[..., 8], edge[..., 9:12], edge[..., 12], edge[..., 13], edge[..., 14])
    state = restored._replace(internal_extension=response[..., :-1, 0])
    return Frame(restored, state, response[..., :-1, 1], response[..., 2:5], response[..., 5:8], data.fractions)


def run(bindings, previous, initial, dt, *, selected=True, reset=False):
    """Reset bypasses migration; unselected rows retain the previous snapshot and emit no loads."""
    kernel = build(*initial.arc.shape[1:], max(1, len(bindings)))
    data = bind(bindings, previous, initial, dt, selected=selected, reset=reset)
    return unpack(kernel.simulate(data), initial)
