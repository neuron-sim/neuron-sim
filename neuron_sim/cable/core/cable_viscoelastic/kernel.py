"""Tension-only cable relaxation with runtime history and static connectivity."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.cable.core.cable_node_force import _runs
from neuron_sim.primitives.prim_recip import emit_div_rounded
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding, make_data_class


class CableViscoelastic(NamedTuple):
    tangent: np.ndarray
    extension: np.ndarray
    internal_extension: np.ndarray
    tension: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray


BINDING = Binding('cable_viscoelastic', ('position', 'rest_length', 'stiffness', 'transient_stiffness',
                                         'relaxation_time', 'internal_extension', 'dt', 'edge_valid', 'fixed'),
                  CableViscoelastic._fields)
_CableData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _positive(cx, value):
    mask = cx.binary('ge', value, 0.)
    result = cx.select(mask, value, 0.)
    cx.release(mask)
    cx.release(value)
    return result


def _relax(cx, extension):
    """Evaluate 1-exp(-r) directly near zero to retain short-step increments."""
    fields = cx.fields
    history = fields['internal_extension']
    ratio = emit_div_rounded(cx, fields['dt'], fields['relaxation_time'], exact=True)
    exponent = cx.binary('neg', ratio)
    decay = emit_exp(cx, exponent)
    cx.release(exponent)
    weight = cx.binary('fill', ratio, 1.)
    cx.issue('sub', weight, weight, decay)
    small = cx.binary('lt', ratio, 0.125)
    arg = cx.select(small, ratio, 0.)
    cx.release(ratio)
    series = cx.binary('scale', arg, 1. / 120.)
    for coeff in (-1. / 24., 1. / 6., -0.5, 1.):
        cx.issue('offset', series, series, coeff)
        cx.issue('mul', series, series, arg)
    cx.issue('copy_if', weight, series, small)
    for tile in (small, arg, series):
        cx.release(tile)
    updated = cx.binary('mul', decay, history)
    cx.issue('mul', weight, weight, extension)
    cx.issue('add', updated, updated, weight)
    cx.release(weight)
    fields['internal_extension'] = cx.select(fields['edge_valid'], updated, history)
    cx.release(updated)
    residual = cx.binary('sub', extension, history)
    cx.issue('mul', residual, residual, decay)
    cx.release(decay)
    cx.issue('mul', residual, residual, fields['transient_stiffness'])
    tension = cx.binary('mul', extension, fields['stiffness'])
    cx.issue('add', tension, tension, residual)
    cx.release(residual)
    return _positive(cx, tension)


def emit(cx, edges, nnode):
    fields = cx.fields
    loads = cx.temp(nnode, 3)
    cx.issue('fill', loads, loads, 0.)
    fields['node_force'] = loads
    if edges:
        start, end = (_conv.gather_static(cx, fields['position'], ids) for ids in zip(*edges, strict=True))
        tangent = cx.temp(len(edges), 3)
        cx.issue('fill', tangent, tangent, 0.)
        cx.issue('sub', end, end, start)
        cx.release(start)
        for axis in range(3):
            cx.issue('copy_if', tangent.cols(axis), end.cols(axis), fields['edge_valid'])
        cx.release(end)
        length, defined = _unit_and_length(cx, tangent)
        cx.release(defined)
        cx.issue('sub', length, length, fields['rest_length'])
        extension = _positive(cx, length)
        tension = _relax(cx, extension)
        fields.update(tangent=tangent, extension=extension, tension=tension)
        force = cx.temp(len(edges), 3)
        for axis in range(3):
            cx.issue('mul', force.cols(axis), tangent.cols(axis), tension)
        for first, count, left, right in _runs(edges):
            ends = ((left, 'add'), (right, 'sub'))
            for node, op in (ends if left >= right else ends[::-1]):
                total = loads.rows(node, count)
                cx.issue(op, total, total, force.rows(first, count))
        cx.release(force)
    opposite = cx.binary('neg', loads)
    reaction = cx.temp(nnode, 3)
    cx.issue('fill', reaction, reaction, 0.)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), opposite.cols(axis), fields['fixed'])
    cx.release(opposite)
    fields['reaction'] = reaction


def build(edges, nnode, G=1):
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    edges = tuple((int(left), int(right)) for left, right in edges)
    if nnode < 0 or any(not 0 <= node < nnode for pair in edges for node in pair):
        raise ValueError('node index out of range')
    cx = _conv.Context(G)
    inputs = BINDING.reads if edges else ('fixed',)
    writes = BINDING.writes if edges else ('node_force', 'reaction')
    types = tuple(np.int32 if name in ('fixed', 'edge_valid') else np.float32 for name in inputs)
    for name, dtype in zip(inputs, types, strict=True):
        rows = nnode if name in ('position', 'fixed') else len(edges)
        cx.fields[name] = cx.temp(rows, 3 if name == 'position' else 1, nl.int32 if dtype == np.int32 else nl.float32)
    emit(cx, edges, nnode)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    def launch(args):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(position, rest_length, stiffness, transient_stiffness, relaxation_time, internal_extension,
               dt, edge_valid, fixed):
        return launch((position, rest_length, stiffness, transient_stiffness, relaxation_time, internal_extension,
                       dt, edge_valid, fixed))

    @nki.jit
    def isolated(fixed):
        return launch((fixed,))

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if edges else isolated, shapes[:len(inputs)], types, inputs, writes)


def _data(position, edges, rest_length, stiffness, transient_stiffness, relaxation_time,
          internal_extension, dt, edge_valid=True, fixed=False):
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    shape = (len(position), len(edges))
    edge_valid = np.broadcast_to(edge_valid, shape)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if edge_valid.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise ValueError('expected boolean masks')

    def field(value, positive=False):
        array = np.broadcast_to(np.asarray(value, np.float32), shape)
        if any(not (0 < item < np.inf if positive else 0 <= item < np.inf) for item in array.flat):
            raise ValueError('invalid cable material, history or step')
        return array

    return _CableData(len(position), position.dtype, position, field(rest_length, True), field(stiffness),
                      field(transient_stiffness), field(relaxation_time, True), field(internal_extension),
                      field(dt), edge_valid, fixed, np.empty((*shape, 3), np.float32), np.empty(shape, np.float32),
                      np.empty(shape, np.float32), np.empty_like(position), np.empty_like(position))


def run(position, edges, rest_length, stiffness, transient_stiffness, relaxation_time,
        internal_extension, dt, edge_valid=True, fixed=False):
    data = _data(position, edges, rest_length, stiffness, transient_stiffness, relaxation_time,
                 internal_extension, dt, edge_valid, fixed)
    kernel = build(edges, position.shape[1])
    result = kernel.simulate(data) if position.size else data
    return CableViscoelastic(*(getattr(result, name) for name in BINDING.writes))
