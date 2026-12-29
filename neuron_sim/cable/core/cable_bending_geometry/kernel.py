"""Directed cable geometry with static connectivity and runtime float32 positions."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding, make_data_class


class CableGeometry(NamedTuple):
    edge_length: np.ndarray
    edge_valid: np.ndarray
    tangent: np.ndarray
    angle: np.ndarray
    direction: np.ndarray
    direction_valid: np.ndarray


BINDING = Binding('cable_bending_geometry', ('position',), CableGeometry._fields)
_CableData = make_data_class(BINDING.reads + BINDING.writes)


def _rescale(cx, delta):
    magnitude = cx.binary('abs', delta)
    cx.issue('neg', magnitude, magnitude)
    largest = cx.temp(delta.shape[0], 1)
    cx.issue('min_cols', largest, magnitude)
    cx.release(magnitude)
    scale = cx.binary('fill', largest, 1.)
    undo = cx.binary('fill', largest, 1.)
    for op, limit, exponent in (('ge', -2.**-48, 96), ('lt', -2.**48, -96)):
        mask = cx.binary(op, largest, limit)
        for target, power in ((scale, exponent), (undo, -exponent)):
            factor = cx.binary('fill', largest, 2.**power)
            cx.issue('copy_if', target, factor, mask)
            cx.release(factor)
        cx.release(mask)
    cx.release(largest)
    for col in range(3):
        cx.issue('mul', delta.cols(col), delta.cols(col), scale)
    cx.release(scale)
    return undo


def _normalize(cx, vector, threshold, *, direction_floor=0.):
    squared = emit_dot3(cx, vector, vector)
    invalid = cx.binary('le', squared, threshold ** 2)
    one = cx.binary('fill', squared, 1.)
    valid = cx.binary('sub', one, invalid)
    cx.issue('copy_if', squared, one, invalid)
    cx.release(one)
    cx.release(invalid)
    inverse = emit_rsqrt(cx, squared, exact=True)
    cx.issue('mul', inverse, inverse, valid)
    length = cx.binary('mul', squared, inverse)
    cx.release(squared)
    if direction_floor:
        floor = cx.binary('fill', length, direction_floor)
        small = cx.binary('greater', floor, length)
        cx.release(floor)
        capped = cx.binary('fill', inverse, 1. / direction_floor)
        cx.issue('copy_if', inverse, capped, small)
        cx.release(capped)
        cx.release(small)
    for col in range(3):
        cx.issue('mul', vector.cols(col), vector.cols(col), inverse)
    cx.release(inverse)
    return length, valid


def emit(cx, starts, ends):
    position = cx.fields['position']
    for name, width in (('angle', 1), ('direction', 3), ('direction_valid', 1)):
        tile = cx.temp(position.shape[0], width, nl.int32 if name == 'direction_valid' else nl.float32)
        cx.issue('fill', tile, tile, 0.)
        cx.fields[name] = tile
    if not starts:
        return

    tangent = _conv.gather_static(cx, position, ends)
    origin = _conv.gather_static(cx, position, starts)
    cx.issue('sub', tangent, tangent, origin)
    cx.release(origin)
    undo = _rescale(cx, tangent)
    length, valid = _normalize(cx, tangent, 0.)
    cx.issue('mul', length, length, undo)
    cx.release(undo)
    edge_valid = cx.temp(len(starts), 1, nl.int32)
    cx.issue('copy', edge_valid, valid)
    cx.release(valid)
    cx.fields.update(edge_length=length, edge_valid=edge_valid, tangent=tangent)

    incoming = {node: index for index, node in enumerate(ends)}
    outgoing = {node: index for index, node in enumerate(starts)}
    nodes = [node for node in incoming if node in outgoing]
    if not nodes:
        return
    left = _conv.gather_static(cx, tangent, [incoming[node] for node in nodes])
    right = _conv.gather_static(cx, tangent, [outgoing[node] for node in nodes])
    cosine = emit_dot3(cx, left, right)
    axis = emit_cross(cx, left, right)
    cx.release(left)
    cx.release(right)
    sine, defined = _normalize(cx, axis, 4. * float(np.finfo(np.float32).eps))
    _conv.scatter_static(cx, cx.fields['direction'], nodes, axis)
    _conv.scatter_static(cx, cx.fields['direction_valid'], nodes, defined)
    cx.release(axis)
    cx.release(defined)
    cx.issue('offset', cosine, cosine, 0.)
    angle = emit_atan2(cx, sine, cosine)
    _conv.scatter_static(cx, cx.fields['angle'], nodes, angle)
    for tile in (angle, sine, cosine):
        cx.release(tile)


def build(nnode, edges, G=1):
    """Specialize one Kernel to a node count and an integer (edge, 2) table."""
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    starts, ends = edges.T.tolist()
    for indices in (starts, ends):
        if any(node < 0 or node >= nnode for node in indices):
            raise ValueError('node index out of range')
        if len(set(indices)) != len(indices):
            raise ValueError('a cable node can have at most one incoming and one outgoing edge')
    cx = _conv.Context(G)
    cx.fields['position'] = cx.temp(nnode, 3)
    emit(cx, starts, ends)
    names = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in names)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += 1 + len(outputs)

    @nki.jit
    def kernel(position):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=position)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:1], output_names=names)


def run(position, edges):
    """Simulate physical batches and restore the six logical arrays."""
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    nenv, nnode, _ = position.shape
    kernel = build(nnode, edges)
    edge_shape, node_shape = (nenv, len(edges)), (nenv, nnode)
    data = _CableData(nenv, position.dtype, position, np.empty(edge_shape, np.float32),
                      np.empty(edge_shape, np.bool_), np.empty((*edge_shape, 3), np.float32),
                      np.empty(node_shape, np.float32), np.empty((*node_shape, 3), np.float32),
                      np.empty(node_shape, np.bool_))
    result = kernel.simulate(data) if nnode else data
    return CableGeometry(*(getattr(result, name) for name in BINDING.writes))
