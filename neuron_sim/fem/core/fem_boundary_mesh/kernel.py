"""Reference-wound tetrahedral boundary and frame geometry on NKI."""

from collections import namedtuple
from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.primitives.vector_math.kernel import _join, _release, emit_cross, emit_dot3
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

FemBoundaryMesh = namedtuple('FemBoundaryMesh', 'faces owner opposite surface_nodes node_to_surface degenerate_tets '
                           'nonmanifold_faces triangles area normal degenerate_faces')
BINDING = Binding('fem_boundary_mesh', ('reference', 'tets', 'current'), FemBoundaryMesh._fields)


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op in ('pair_eq', 'pair_gt'):
            result = _conv._view(slots, dest)
            first = _conv._view(slots, left).broadcast(3, result.shape[3])
            second = _conv._view(slots, right).permute((0, 1, 3, 2)).broadcast(2, result.shape[2])
            nisa.tensor_tensor(dst=result, data1=first, data2=second, op=nl.equal if op == 'pair_eq' else nl.greater,
                               engine=nisa.vector_engine)
        elif op == 'count':
            column = _conv._view(slots, left).permute((0, 1, 3, 2))
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=column, op=nl.add, axis=(3,),
                               engine=nisa.vector_engine)
        else:
            _matvec.execute_ops(slots, ((op, dest, left, right),))


def _pairs(cx, first, second, op='pair_eq'):
    result = cx.temp(first.shape[0], second.shape[0])
    cx.ops.append((op, result.ref(), first.ref(), second.ref()))
    cx.instructions['Vector'] += 1
    return result


def _gather(cx, weights, values):
    columns = [_matvec.emit_jv(cx, weights, values.cols(col)) for col in range(values.shape[1])]
    result = _join(cx, *columns)
    _release(cx, *columns)
    return result


def _points(cx, positions, ids, nodes):
    points = []
    for index in ids:
        weights = _pairs(cx, index, nodes)
        points.append(_gather(cx, weights, positions))
        cx.release(weights)
    return points


def _sorted_tets(cx, tets):
    ids = [tets.cols(col) for col in range(4)]
    for low, high in ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2)):
        first, second = ids[low], ids[high]
        swap = cx.binary('greater', first, second)
        ids[low] = cx.select(swap, second, first)
        ids[high] = cx.select(swap, first, second)
        cx.release(swap)
    return ids


def _candidates(cx, reference, tets, nodes, indices):
    ids = _sorted_tets(cx, tets)
    base, *others = _points(cx, reference, ids, nodes)
    first, second, third = [cx.binary('sub', point, base) for point in others]
    volume = emit_dot3(cx, first, emit_cross(cx, second, third))
    valid = cx.binary('greater', ids[1], ids[0])
    for col in (2, 3):
        cx.issue('mul', valid, valid, cx.binary('greater', ids[col], ids[col - 1]))
    nonzero = cx.binary('greater', cx.binary('abs', volume), cx.binary('fill', volume, 0.))
    cx.issue('mul', valid, valid, nonzero)
    count = tets.shape[0]
    candidates = cx.temp(4 * count, 6)
    for opposite in range(4):
        face = [node for col, node in enumerate(ids) if col != opposite]
        block = candidates.rows(opposite * count, count)
        for col, field in enumerate((*face, ids[opposite], indices.rows(0, count), valid)):
            cx.issue('copy', block.cols(col), field)
    return candidates, cx.binary('le', valid, 0.)


def _order(cx, keys):
    """Return matrices [i,j] for key_i == key_j and key_i > key_j."""
    first = keys.cols(0)
    equal = _pairs(cx, first, first)
    later = _pairs(cx, first, first, 'pair_gt')
    for col in (1, 2):
        field = keys.cols(col)
        greater = _pairs(cx, field, field, 'pair_gt')
        same = _pairs(cx, field, field)
        cx.issue('mul', greater, greater, equal)
        cx.issue('add', later, later, greater)
        cx.issue('mul', equal, equal, same)
        _release(cx, greater, same)
    return equal, later


def _compact(cx, values, keep, later, indices):
    rank = cx.select(keep, _matvec.emit_jv(cx, later, keep), -1.)
    weights = _pairs(cx, indices, rank)
    packed = _gather(cx, weights, values)
    occupied = cx.temp(weights.shape[0], 1)
    cx.issue('sum_cols', occupied, weights)
    cx.release(weights)
    return packed, occupied, rank


def _boundary(cx, candidates, slots):
    equal, later = _order(cx, candidates)
    valid = candidates.cols(5)
    counts = _matvec.emit_jv(cx, equal, valid)
    single = cx.binary('mul', valid, cx.binary('le', counts, 1.))
    earlier = _pairs(cx, slots, slots, 'pair_gt')
    cx.issue('mul', earlier, earlier, equal)
    prior = _matvec.emit_jv(cx, earlier, valid)
    _release(cx, earlier, equal)
    multiple = cx.binary('mul', valid, cx.binary('ge', counts, 3.))
    cx.issue('mul', multiple, multiple, cx.binary('le', prior, 0.))
    unique, live, _ = _compact(cx, candidates.cols(0, 5), single, later, slots)
    bad, reported, _ = _compact(cx, candidates.cols(0, 3), multiple, later, slots)
    cx.release(later)
    return unique, live, bad, reported


def _surface(cx, unique, live, nodes):
    used = cx.temp(nodes.shape[0], 1)
    cx.issue('fill', used, used, 0.)
    for col in range(3):
        hits = _pairs(cx, nodes, unique.cols(col))
        incidence = _matvec.emit_jv(cx, hits, live)
        cx.issue('add', used, used, incidence)
        _release(cx, hits, incidence)
    later = _pairs(cx, nodes, nodes, 'pair_gt')
    packed, occupied, inverse = _compact(cx, nodes, cx.binary('ge', used, 1.), later, nodes)
    cx.release(later)
    return packed, occupied, inverse


def _area_vector(cx, base, middle, end):
    first, second = cx.binary('sub', middle, base), cx.binary('sub', end, base)
    vector = emit_cross(cx, first, second)
    _release(cx, first, second)
    return vector


def _integer(cx, value):
    result = cx.temp(*value.shape, nl.int32)
    cx.issue('copy', result, value)
    return result


def emit(cx, reference, tets, current, indices):
    """Borrow raw tiles and a zero-based row sequence; return the mesh fields and three lengths."""
    borrowed = set(range(len(cx.shapes))) - cx.free
    nodes = indices.rows(0, reference.shape[0])
    slots = indices.rows(0, 4 * tets.shape[0])
    candidates, degenerate = _candidates(cx, reference, cx.binary('copy', tets), nodes, indices)
    unique, live, bad, reported = _boundary(cx, candidates, slots)
    surface, occupied, mapping = _surface(cx, unique, live, nodes)
    lengths = cx.temp(1, 3)
    for col, mask in enumerate((live, occupied, reported)):
        cx.ops.append(('count', lengths.cols(col).ref(), mask.ref(), None))
        cx.instructions['Vector'] += 1
    start, middle, end, opposite = [unique.cols(col) for col in range(4)]
    base, second, third, other = _points(cx, reference, (start, middle, end, opposite), nodes)
    signed = emit_dot3(cx, _area_vector(cx, base, second, third), cx.binary('sub', other, base))
    inward = cx.binary('greater', signed, cx.binary('fill', signed, 0.))
    faces = (cx.select(inward, end, start), middle, cx.select(inward, start, end))
    topology = (_join(cx, *faces), unique.cols(4), opposite, surface, mapping, degenerate, bad)
    points = _points(cx, current, faces, nodes)
    vector = _area_vector(cx, *points)
    squared = emit_dot3(cx, vector, vector)
    collapsed = cx.binary('le', squared, 0.)
    safe = cx.select(collapsed, cx.binary('fill', squared, 1.), squared)
    inverse = emit_rsqrt(cx, safe)
    factor = cx.select(cx.binary('lt', squared, float('inf')), inverse, 1.)
    area = cx.binary('scale', cx.binary('mul', squared, factor), 0.5)
    zero = cx.binary('fill', squared, 0.)
    normal = [cx.select(collapsed, zero, cx.binary('mul', vector.cols(col), inverse)) for col in range(3)]
    outputs = (*(_integer(cx, field) for field in topology), _join(cx, *points), area, _join(cx, *normal),
               _integer(cx, collapsed), _integer(cx, lengths))
    borrowed.update(tile.slot for tile in outputs)
    for slot in set(range(len(cx.shapes))) - cx.free - borrowed:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))
    return outputs


@dataclass(kw_only=True)
class BoundaryKernel(_conv.Kernel):
    reference: np.ndarray
    tets: np.ndarray

    def inputs(self, current):
        if current.ndim != 3 or current.shape[1:] != self.reference.shape:
            raise ValueError('expected current (env, node, 3)')
        if current.dtype != np.float32:
            raise TypeError('expected float32 coordinates')
        if not np.isfinite(current).all():
            raise ValueError('expected finite coordinates')
        width = 128 * self.G
        rest = np.zeros(self.shapes[0], np.float32)
        rest[:, :, :len(self.reference)] = self.reference
        cells = np.zeros(self.shapes[1], np.int32)
        cells[:, :, :len(self.tets)] = self.tets
        frames = current if len(current) else self.reference[None]
        for start in range(0, len(frames), width):
            rows = np.arange(start, start + width)
            rows[rows >= len(frames)] = 0
            yield rest, cells, frames[rows].reshape(self.shapes[2]) if len(self.reference) else rest.copy()

    def unpack(self, outputs, nenv):
        count, used, reported = outputs[0][-1][0, 0, 0]
        faces, owner, opposite, surface, mapping, flags, multiple = (value[0, 0] for value in outputs[0][:7])

        def frames(index, *tail):
            batches = [batch[index].reshape(128 * self.G, len(faces), *tail)[:, :count] for batch in outputs]
            return np.concatenate(batches)[:nenv]

        return FemBoundaryMesh(
            faces[:count].astype(self.tets.dtype), owner[:count, 0].astype(np.int64),
            opposite[:count, 0].astype(self.tets.dtype), surface[:used, 0].astype(self.tets.dtype),
            mapping[:len(self.reference), 0].astype(np.int64), flags[:len(self.tets), 0].astype(bool),
            multiple[:reported].astype(self.tets.dtype), frames(7, 3, 3), frames(8), frames(9, 3),
            frames(10).astype(bool))

    def run(self, current):
        return self.unpack([self.simulate_batch(*args) for args in self.inputs(current)], len(current))


def build(reference, tets, G=1):
    if reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError('expected reference (node, 3)')
    if reference.dtype != np.float32:
        raise TypeError('expected float32 coordinates')
    if not np.isfinite(reference).all():
        raise ValueError('expected finite coordinates')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedron indices (tet, 4)')
    if (tets < 0).any() or (tets >= len(reference)).any():
        raise IndexError('tetrahedron node index out of bounds')
    cx = _conv.Context(G)
    rest = cx.temp(max(1, len(reference)), 3)
    cells = cx.temp(max(1, len(tets)), 4, nl.int32)
    frame = cx.temp(*rest.shape)
    indices = cx.temp(max(rest.shape[0], 4 * cells.shape[0]), 1)
    sequence = np.broadcast_to(np.arange(indices.shape[0], dtype=np.float32)[:, None], cx.shapes[3]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, rest, cells, frame, indices))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 4 + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(reference, tets, current):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=reference)
        nisa.dma_copy(dst=slots[1], src=tets)
        nisa.dma_copy(dst=slots[2], src=current)
        nisa.dma_copy(dst=slots[3], src=_conv.shared_constant(sequence))
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    # The kernel returns the eleven fields and a last tile with the face, surface-node and nonmanifold counts.
    return BoundaryKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                          kernel, shapes[:3], (np.float32, np.int32, np.float32),
                          output_names=(*BINDING.writes, 'lengths'), reference=reference.copy(), tets=tets.copy())


def run(reference, tets, current, *, G=1):
    return build(reference, tets, G).run(current)
