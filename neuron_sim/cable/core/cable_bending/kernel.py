"""Elastic bending on static directed chains, with runtime rest and current poses."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.cable.core.cable_bending_geometry.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class

BEND_DIRECTION_FLOOR = 2. ** -6


class CableBending(NamedTuple):
    energy: np.ndarray
    force_start: np.ndarray
    force_middle: np.ndarray
    force_end: np.ndarray
    node_force: np.ndarray
    hinge_valid: np.ndarray


BINDING = Binding('cable_bending', ('position', 'rest_position', 'stiffness', 'edge_valid', 'hinge_enabled'),
                  CableBending._fields)
_CableData = make_data_class(BINDING.reads + BINDING.writes)


def _edges(cx, position, starts, ends, active):
    """Normalize finite deltas; as in hypot, NaN disables an edge but Inf has positive length."""
    tangent = _conv.gather_static(cx, position, ends)
    origin = _conv.gather_static(cx, position, starts)
    cx.issue('sub', tangent, tangent, origin)
    cx.release(origin)
    absolute = cx.binary('abs', tangent)
    finite = cx.binary('lt', absolute, float('inf'))
    infinite = cx.binary('ge', absolute, float('inf'))
    cx.release(absolute)
    clean = cx.select(finite, tangent, 0.)
    all_finite = cx.temp(len(starts), 1)
    cx.issue('min_cols', all_finite, finite)
    cx.release(finite)
    length, defined = _unit_and_length(cx, clean)
    cx.issue('mul', defined, defined, all_finite)
    cx.release(all_finite)
    cx.issue('fill', tangent, tangent, float('nan'))
    cx.issue('copy_if', clean, tangent, infinite)
    cx.release(tangent)
    count = cx.temp(len(starts), 1)
    cx.issue('sum_cols', count, infinite)
    cx.release(infinite)
    cx.issue('ge', count, count, 1.)
    cx.issue('copy_if', defined, count, count)
    unbounded = cx.binary('fill', count, float('inf'))
    cx.issue('copy_if', length, unbounded, count)
    cx.release(unbounded)
    cx.release(count)
    cx.issue('mul', active, active, defined)
    cx.release(defined)
    return clean, length


def _curvature(cx, tangent, left, right, *, direction_floor=0.):
    """Limit only the direction gain near straight hinges with no preferred plane."""
    before = _conv.gather_static(cx, tangent, left)
    after = _conv.gather_static(cx, tangent, right)
    cx.release(tangent)
    direction = cx.binary('sub', after, before)
    curvature, defined = _normalize(cx, direction, 0., direction_floor=direction_floor)
    cx.release(defined)
    return curvature, direction, before, after


def _endpoint(cx, gradient, tangent, inverse, indices, valid):
    projection = emit_dot3(cx, tangent, gradient)
    factor = _conv.gather_static(cx, inverse, indices)
    force = cx.temp(*tangent.shape)
    cx.issue('fill', force, force, 0.)
    for col in range(3):
        component = tangent.cols(col)
        cx.issue('mul', component, component, projection)
        cx.issue('sub', component, component, gradient.cols(col))
        cx.issue('mul', component, component, factor)
        cx.issue('copy_if', force.cols(col), component, valid)
    for tile in (projection, factor, tangent):
        cx.release(tile)
    return force


def emit(cx, starts, ends):
    fields = cx.fields
    for name in BINDING.writes:
        width = 1 if name in ('energy', 'hinge_valid') else 3
        tile = cx.temp(fields['position'].shape[0], width, nl.int32 if name == 'hinge_valid' else nl.float32)
        cx.issue('fill', tile, tile, 0.)
        fields[name] = tile

    incoming = {node: index for index, node in enumerate(ends)}
    outgoing = {node: index for index, node in enumerate(starts)}
    middle = [node for node in incoming if node in outgoing]
    if not middle:
        return
    left = [incoming[node] for node in middle]
    right = [outgoing[node] for node in middle]
    active = cx.binary('copy', fields['edge_valid'])
    rest, rest_length = _edges(cx, fields['rest_position'], starts, ends, active)
    cx.release(rest_length)
    reference, *unused = _curvature(cx, rest, left, right)
    for tile in unused:
        cx.release(tile)
    tangent, length = _edges(cx, fields['position'], starts, ends, active)
    inverse = emit_recip_or(cx, length, active, 0., exact=True)
    cx.release(length)
    valid = _conv.gather_static(cx, fields['hinge_enabled'], middle)
    for indices in (left, right):
        enabled = _conv.gather_static(cx, active, indices)
        cx.issue('mul', valid, valid, enabled)
        cx.release(enabled)
    cx.release(active)
    _conv.scatter_static(cx, fields['hinge_valid'], middle, valid)

    curvature, gradient, before, after = _curvature(cx, tangent, left, right, direction_floor=BEND_DIRECTION_FLOOR)
    cx.issue('sub', curvature, curvature, reference)
    cx.release(reference)
    change = cx.select(valid, curvature, 0.)
    cx.release(curvature)
    moment = _conv.gather_static(cx, fields['stiffness'], middle)
    cx.issue('mul', moment, moment, change)
    energy = cx.binary('scale', moment, 0.5)
    cx.issue('mul', energy, energy, change)
    _conv.scatter_static(cx, fields['energy'], middle, energy)
    cx.release(energy)
    cx.release(change)
    for col in range(3):
        cx.issue('mul', gradient.cols(col), gradient.cols(col), moment)
    cx.release(moment)
    first = _endpoint(cx, gradient, before, inverse, left, valid)
    last = _endpoint(cx, gradient, after, inverse, right, valid)
    for tile in (gradient, valid, inverse):
        cx.release(tile)
    center = cx.binary('add', first, last)
    cx.issue('neg', center, center)
    for name, force in (('force_start', first), ('force_middle', center), ('force_end', last)):
        _conv.scatter_static(cx, fields[name], middle, force)
    _conv.scatter_static(cx, fields['node_force'], middle, center)
    _conv.scatter_add_static(cx, fields['node_force'], [starts[index] for index in left], first)
    _conv.scatter_add_static(cx, fields['node_force'], [ends[index] for index in right], last)
    for tile in (first, center, last):
        cx.release(tile)


def build(nnode, edges, G=1):
    """Bind only connectivity, node count and physical batch width."""
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    starts, ends = edges.T.tolist()
    for indices in (starts, ends):
        if any(node < 0 or node >= nnode for node in indices):
            raise ValueError('node index out of range')
        if len(set(indices)) != len(indices):
            raise ValueError('a cable node can have at most one incoming and one outgoing edge')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = max(1, len(edges)) if name == 'edge_valid' else nnode
        width = 3 if name in ('position', 'rest_position') else 1
        dtype = nl.int32 if name in ('edge_valid', 'hinge_enabled') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx, starts, ends)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(position, rest_position, stiffness, edge_valid, hinge_enabled):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((position, rest_position, stiffness, edge_valid, hinge_enabled)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(BINDING.reads)], (np.float32,) * 3 + (np.int32,) * 2)


def run(position, edges, rest_position, stiffness, edge_valid=True, hinge_valid=True):
    """Simulate physical batches and restore node-indexed fields."""
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    shape = position.shape[:2]
    kernel = build(shape[1], edges)
    rest = np.broadcast_to(np.asarray(rest_position, np.float32), position.shape)
    stiffness = np.broadcast_to(np.asarray(stiffness, np.float32), shape)
    if any(not 0 <= value < np.inf for value in stiffness.flat):
        raise ValueError('stiffness must be finite and nonnegative')
    edge_valid = np.broadcast_to(edge_valid, (shape[0], len(edges)))
    hinge_valid = np.broadcast_to(hinge_valid, shape)
    if edge_valid.dtype != np.bool_ or hinge_valid.dtype != np.bool_:
        raise ValueError('expected boolean validity masks')
    if not len(edges):
        edge_valid = np.zeros((shape[0], 1), bool)
    data = _CableData(shape[0], position.dtype, position, rest, stiffness, edge_valid, hinge_valid,
                      np.empty(shape, np.float32), *(np.empty_like(position) for _ in range(4)), np.empty(shape, bool))
    result = kernel.simulate(data) if shape[1] else data
    return CableBending(*(getattr(result, name) for name in BINDING.writes))
