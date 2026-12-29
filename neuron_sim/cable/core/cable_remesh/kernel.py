"""Static-slot, dynamic-arc cable remeshing on resident NKI tiles."""

from contextlib import contextmanager
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class


class Material(NamedTuple):
    reference_length: np.ndarray
    mass: np.ndarray
    momentum: np.ndarray
    plastic_stretch: np.ndarray
    internal_extension: np.ndarray


class CableMesh(NamedTuple):
    arc: np.ndarray
    node_id: np.ndarray
    fixed: np.ndarray
    next_id: np.ndarray
    material: Material


class CableRemesh(NamedTuple):
    mesh: CableMesh
    edges: np.ndarray
    node_valid: np.ndarray
    edge_valid: np.ndarray
    overflow: np.ndarray
    blocked: np.ndarray
    created: np.ndarray
    removed: np.ndarray
    incoming: Material
    outgoing: Material


_STATE = CableMesh._fields
BINDING = Binding('cable_remesh', _STATE + ('length', 'spacing', 'feed', 'selected'),
                  _STATE + CableRemesh._fields[1:])
_Data = make_data_class(BINDING.reads + CableRemesh._fields[1:])
_REAL = {'arc', 'material', 'length', 'spacing', 'feed', 'incoming', 'outgoing'}
_BASE = 1 << 21
_INF = float('inf')


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'expand':
            dst = _conv._view(slots, dest)
            source = _conv._view(slots, left).broadcast(right, dst.shape[right])
            nisa.tensor_copy(dst=dst, src=source, engine=nisa.vector_engine)
        elif kind in ('min', 'max', 'eq'):
            func = nl.minimum if kind == 'min' else (nl.maximum if kind == 'max' else nl.equal)
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=func, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


@contextmanager
def _scratch(cx):
    live = set(range(len(cx.shapes))) - cx.free
    yield
    for slot in set(range(len(cx.shapes))) - live - cx.free:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def emit(cx, capacity):
    """Merge the grid, anchors and tip, then integrate each new interval over old slots."""
    outputs = tuple(cx.temp(*shape) for shape in _outputs(capacity))
    (new, keys, anchors, high, totals, edges, valid, connected, overflow, blocked, created, removed,
     incoming, outgoing) = outputs
    choose = cx.select

    def fill(tile, value):
        cx.issue('fill', tile, tile, value)

    def copy(dst, src):
        cx.issue('copy', dst, src)

    def op(kind, left, right=None):
        if kind in ('sum_cols', 'min_cols'):
            dst = cx.temp(left.shape[0], 1)
            cx.issue(kind, dst, left)
        elif kind in ('min', 'max', 'eq'):
            dst = cx.temp(*left.shape)
            cx.ops.append((kind, dst.ref(), left.ref(), right.ref()))
            cx.instructions['Vector'] += 1
        else:
            dst = cx.binary(kind, left, right)
        return dst

    def expand(tile, rows=1, width=1):
        for axis, size in ((2, rows), (3, width)):
            if size > 1 and tile.shape[axis - 2] == 1:
                shape = list(tile.shape)
                shape[axis - 2] = size
                dst = cx.temp(*shape)
                cx.ops.append(('expand', dst.ref(), tile.ref(), axis))
                cx.instructions['Vector'] += 1
                tile = dst
        return tile

    def column(tile):
        return expand(tile, width=capacity)

    def positive(tile):
        return op('max', tile, op('fill', tile, 0.))

    def commit(dst, candidate, original):
        copy(dst, original)
        cx.issue('copy_if', dst, candidate, expand(accepted, *dst.shape))

    with _scratch(cx):
        arc, ids, fixed, counter, material, tip, step, feed, selected = (
            cx.fields[key] if key in _REAL else op('copy', cx.fields[key]) for key in BINDING.reads)
        old_valid = op('ge', ids.rows(2, 1), 0.)
        old = choose(old_valid, arc, -1.)
        candidates = cx.temp(1, 2 * capacity + 1)
        for index in range(capacity):
            cx.issue('scale', candidates.cols(index), step, float(index))
        grid = candidates.cols(0, capacity)
        cx.issue('copy_if', grid, op('fill', grid, _INF), op('greater', grid, column(tip)))
        copy(candidates.cols(capacity, capacity), choose(fixed, arc, _INF))
        copy(candidates.cols(2 * capacity), tip)
        crossed = op('mul', fixed, op('greater', old, column(tip)))
        cx.issue('mul', blocked, selected, op('ge', op('sum_cols', crossed), 1.))
        target = cx.temp(1, capacity)
        for index in range(capacity):
            with _scratch(cx):
                point = target.cols(index)
                cx.issue('min_cols', point, candidates)
                same = op('eq', candidates, expand(point, width=candidates.shape[1]))
                cx.issue('copy_if', candidates, op('fill', candidates, _INF), same)
        cx.issue('mul', overflow, selected, op('lt', op('min_cols', candidates), _INF))
        accepted = op('mul', selected, op('lt', op('add', blocked, overflow), 1.))
        present = op('lt', target, _INF)
        commit(new, choose(present, target, 0.), arc)
        commit(valid, present, old_valid)
        copy(high, counter)
        copy(keys, ids)
        copy(anchors, fixed)
        fill(created, -1.)
        copy(removed, choose(expand(accepted, 3, capacity), ids, -1.))
        for index in range(capacity):
            with _scratch(cx):
                match = op('eq', old, column(target.cols(index)))
                retained = op('sum_cols', match)
                inherited = op('sum_cols', op('mul_rows', ids, match))
                fresh = op('mul', accepted, op('sub', present.cols(index), retained))
                identity = choose(expand(retained, 3), inherited, choose(expand(fresh, 3), high, -1.))
                cx.issue('copy_if', keys.cols(index), identity, expand(accepted, 3))
                cx.issue('copy_if', created.cols(index), high, expand(fresh, 3))
                cx.issue('copy_if', removed, op('fill', removed, -1.), expand(match, 3))
                cx.issue('copy_if', anchors.cols(index), op('sum_cols', op('mul', match, fixed)), accepted)
                carry = fresh
                for limb in range(3):
                    digit = high.rows(limb, 1)
                    cx.issue('add', digit, digit, carry)
                    if limb < 2:
                        carry = op('ge', digit, float(_BASE))
                        cx.issue('sub', digit, digit, op('scale', carry, float(_BASE)))

        bounds = cx.temp(1, capacity)
        successor = op('fill', tip, -1.)
        end = op('neg', op('min_cols', op('neg', old)))
        last = op('fill', tip, 0.)
        for index in reversed(range(capacity)):
            with _scratch(cx):
                active = valid.cols(index)
                exists = connected.cols(index)
                cx.issue('mul', exists, active, op('ge', successor, 0.))
                slot = op('fill', tip, float(index))
                copy(edges.rows(0, 1).cols(index), choose(exists, slot, -1.))
                copy(edges.rows(1, 1).cols(index), choose(exists, successor, -1.))
                cx.issue('copy_if', successor, slot, active)
                copy(bounds.cols(index), last)
                cx.issue('copy_if', last, old.cols(index), old_valid.cols(index))

        widths = op('sub', bounds, old)
        source = op('mul', old_valid, op('greater', bounds, old))
        inverse = emit_recip(cx, choose(source, widths, 1.), exact=True)
        clean = choose(expand(source, 7), material, 0.)

        def integrate(left, right):
            stop = op('min', bounds, column(right))
            start = op('max', old, column(left))
            overlap = positive(op('sub', stop, start))
            fraction = op('mul', overlap, inverse)
            cx.issue('copy_if', fraction, op('fill', fraction, 1.), op('eq', overlap, widths))
            return op('sum_cols', op('mul_rows', clean, fraction))

        def supply(distance):
            return op('mul_rows', feed, positive(distance))

        copy(incoming, choose(expand(accepted, 7), supply(op('sub', tip, end)), 0.))
        copy(outgoing, choose(expand(accepted, 7), integrate(tip, end), 0.))
        copy(totals, material)
        for index in range(capacity - 1):
            with _scratch(cx):
                left, right = new.cols(index), new.cols(index + 1)
                added = supply(op('sub', right, op('max', left, end)))
                value = op('add', integrate(left, right), added)
                value = choose(expand(connected.cols(index), 7), value, 0.)
                cx.issue('copy_if', totals.cols(index), value, expand(accepted, 7))

    for name, value in zip(BINDING.writes, outputs, strict=True):
        if name in _REAL:
            cx.fields[name] = value
        else:
            cx.fields[name] = cx.temp(*value.shape, nl.int32)
            copy(cx.fields[name], value)
            cx.release(value)


def _outputs(capacity):
    nodes = (1, capacity)
    identities = (3, capacity)
    return (nodes, identities, nodes, (3, 1), (7, capacity), (2, capacity), nodes, nodes, (1, 1), (1, 1),
            identities, identities, (7, 1), (7, 1))


def build(capacity, G=1):
    if type(capacity) is not int or capacity < 1:
        raise ValueError('expected positive slot capacity')
    cx = _conv.Context(G)
    inputs = (*_outputs(capacity)[:5], (1, 1), (1, 1), (7, 1), (1, 1))
    for name, shape in zip(BINDING.reads, inputs, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.float32 if name in _REAL else nl.int32)
    emit(cx, capacity)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    outputs = tuple(cx.fields[key].slot for key in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(arc, node_id, fixed, next_id, material, length, spacing, feed, selected):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        args = (arc, node_id, fixed, next_id, material, length, spacing, feed, selected)
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.float32 if key in _REAL else np.int32 for key in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)


def _digits(values):
    """Encode signed int64 as three 21-bit digits, with a signed high digit."""
    values = np.asarray(values, np.int64)
    return np.stack((values & (_BASE - 1), (values >> 21) & (_BASE - 1), values >> 42), axis=1).astype(np.int32)


def bind(mesh, length, spacing, feed, selected=True):
    """Pack only frame inputs. The last material column pads the node-only slot."""
    count, capacity = mesh.arc.shape
    if mesh.arc.dtype != np.float32:
        raise TypeError('expected float32 arcs')
    if (mesh.node_id.shape != mesh.arc.shape or mesh.fixed.shape != mesh.arc.shape
            or mesh.next_id.shape != (count,) or mesh.fixed.dtype != bool
            or mesh.node_id.dtype.kind != 'i' or mesh.next_id.dtype.kind != 'i'):
        raise ValueError('expected matching identity, counter and fixed arrays')

    def scalar(value):
        return np.broadcast_to(np.asarray(value, np.float32), (count,))[:, None, None]

    def pack(values, shape):
        fields = []
        for index, value in enumerate(values):
            array = np.asarray(value, np.float32)
            if index == 2:
                fields.extend(np.moveaxis(np.broadcast_to(array, (*shape, 3)), -1, 0))
            else:
                fields.append(np.broadcast_to(array, shape))
        return np.stack(fields, axis=1)

    material = np.zeros((count, 7, capacity), np.float32)
    material[:, :, :-1] = pack(mesh.material, (count, capacity - 1))
    outputs = [np.empty((count, *shape), np.float32 if name in _REAL else np.int32)
               for name, shape in zip(BINDING.writes[5:], _outputs(capacity)[5:], strict=True)]
    return _Data(count, np.float32, mesh.arc[:, None], _digits(mesh.node_id), mesh.fixed[:, None].astype(np.int32),
                 _digits(mesh.next_id[:, None]), material, scalar(length), scalar(spacing),
                 pack(feed, (count,))[:, :, None], scalar(selected).astype(np.int32), *outputs)


def unpack(data):
    def identity(values):
        low, middle, high = np.moveaxis(values.astype(np.int64), 1, 0)
        return low | (middle << 21) | (high << 42)

    def material(values):
        return Material(values[:, 0], values[:, 1], np.moveaxis(values[:, 2:5], 1, -1), values[:, 5], values[:, 6])

    if any(digit >= _BASE for digit in data.next_id[:, 2, 0]):
        raise OverflowError('node identity exhausted')
    mesh = CableMesh(data.arc[:, 0], identity(data.node_id), data.fixed[:, 0].astype(bool),
                     identity(data.next_id)[:, 0], material(data.material[:, :, :-1]))
    return CableRemesh(mesh, data.edges[:, :, :-1].transpose(0, 2, 1).astype(np.int32),
                       data.node_valid[:, 0].astype(bool), data.edge_valid[:, 0, :-1].astype(bool),
                       data.overflow[:, 0, 0].astype(bool), data.blocked[:, 0, 0].astype(bool),
                       identity(data.created), identity(data.removed), material(data.incoming[:, :, 0]),
                       material(data.outgoing[:, :, 0]))


def run(mesh, length, spacing, feed, selected=True):
    """Simulate a float32 frame; unselected rows preserve state without events or flux."""
    data = bind(mesh, length, spacing, feed, selected)
    return unpack(build(mesh.arc.shape[1]).simulate(data))
