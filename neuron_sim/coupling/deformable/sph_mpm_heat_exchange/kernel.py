"""Old-frame SPH/MPM exchange on a runtime particle-to-node stencil."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('sph_mpm_heat_exchange',
                  ('particle_temperature', 'grid_temperature', 'particle_capacity', 'grid_capacity',
                   'node_index', 'conductance', 'dt', 'particle_valid', 'grid_valid', 'neighbor_valid'),
                  ('heat_flow', 'heat', 'particle_heat', 'grid_heat', 'particle_temperature',
                   'grid_temperature', 'edge_valid'))
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _issue(cx, kind, dst, src, arg=None):
    cx.ops.append((kind, dst.ref(), src.ref(), arg.ref() if isinstance(arg, _conv.Tile) else arg))
    cx.instructions['Scalar' if kind == 'finite' else 'Vector'] += 1


def _positive(cx, value):
    result = cx.temp(*value.shape)
    _issue(cx, 'finite', result, value)
    positive = cx.temp(*value.shape)
    _issue(cx, 'positive', positive, value)
    cx.issue('mul', result, result, positive)
    cx.release(positive)
    return result


def _endpoint(cx, side):
    temperature = cx.fields[side + '_temperature']
    capacity = cx.fields[side + '_capacity']
    valid = _positive(cx, capacity)
    finite = cx.temp(*temperature.shape)
    _issue(cx, 'finite', finite, temperature)
    cx.issue('mul', valid, valid, finite)
    cx.release(finite)
    cx.issue('mul', valid, valid, cx.fields[side + '_valid'])
    inverse = prim_recip.emit_recip_or(cx, capacity, valid, 0.)
    return valid, inverse


def _commit(cx, side, inverse):
    name = side + '_temperature'
    old = cx.fields[name]
    gain = cx.fields[side + '_heat']
    delta = cx.binary('mul', gain, inverse)
    moving = cx.binary('mask_bits', gain, 0x7fffffff)
    safe = cx.select(moving, old, 0.)
    cx.issue('add', delta, safe, delta)
    cx.fields[name] = cx.select(moving, delta, old)
    cx.release(moving)
    cx.release(safe)
    cx.release(delta)


def emit(cx):
    fields = cx.fields
    index = fields['node_index']
    coeff = fields['conductance']
    flow, heat = fields['heat_flow'], fields['heat']
    particles, inv_particle = _endpoint(cx, 'particle')
    nodes, inv_grid = _endpoint(cx, 'grid')
    enabled = _positive(cx, coeff)
    cx.issue('mul', enabled, enabled, fields['neighbor_valid'])
    _issue(cx, 'broadcast_mul', enabled, particles, enabled)
    active = cx.binary('fill', coeff, 0.)
    grid_rate = cx.binary('fill', coeff, 0.)
    cx.issue('fill', flow, flow, 0.)
    match = cx.temp(*index.shape)
    terms = cx.temp(*index.shape)
    total = cx.temp(1, 1)
    for node in range(nodes.shape[0]):
        _issue(cx, 'match', match, index, node)
        _issue(cx, 'broadcast_mul', match, nodes.rows(node, 1), match)
        cx.issue('mul', match, match, enabled)
        cx.issue('add', active, active, match)
        _issue(cx, 'route', flow, fields['grid_temperature'].rows(node, 1), match)
        cx.issue('fill', terms, terms, 0.)
        cx.issue('copy_if', terms, coeff, match)
        _issue(cx, 'sum_edges', total, terms)
        cx.issue('mul', total, total, inv_grid.rows(node, 1))
        _issue(cx, 'route', grid_rate, total, match)
    cx.issue('copy', fields['edge_valid'], active)
    cx.issue('fill', terms, terms, 0.)
    cx.issue('copy_if', terms, coeff, active)
    particle_rate = cx.temp(*particles.shape)
    cx.issue('sum_cols', particle_rate, terms)
    cx.issue('mul', particle_rate, particle_rate, inv_particle)
    _issue(cx, 'broadcast_add', grid_rate, particle_rate, grid_rate)
    exposure = prim_recip.emit_recip_or(cx, grid_rate, active, 0.)
    _issue(cx, 'limit', exposure, fields['dt'], exposure)
    cx.issue('fill', match, match, 0.)
    _issue(cx, 'route', match, fields['particle_temperature'], active)
    cx.issue('sub', flow, flow, match)
    cx.issue('mul', flow, flow, terms)
    cx.issue('mul', heat, flow, exposure)
    cx.issue('sum_cols', particle_rate, heat)
    nonzero = cx.binary('mask_bits', particle_rate, 0x7fffffff)
    gain = fields['particle_heat']
    cx.issue('fill', gain, gain, 0.)
    cx.issue('copy_if', gain, particle_rate, nonzero)
    cx.release(nonzero)
    for node in range(nodes.shape[0]):
        _issue(cx, 'match', match, index, node)
        cx.issue('mul', terms, heat, match)
        _issue(cx, 'sum_edges', total, terms)
        target = fields['grid_heat'].rows(node, 1)
        cx.issue('fill', target, target, 0.)
        cx.issue('sub', target, target, total)
    _commit(cx, 'particle', inv_particle)
    _commit(cx, 'grid', inv_grid)
    for tile in (particles, nodes, inv_particle, inv_grid, enabled, active, grid_rate, match, terms,
                 total, particle_rate, exposure):
        cx.release(tile)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, target, source, arg = instruction
        dst, src = _conv._view(slots, target), _conv._view(slots, source)
        if kind == 'finite':
            nisa.activation(dst=dst, data=src, op=nl.is_finite)
        elif kind == 'positive' or kind == 'match':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.greater if kind == 'positive' else nl.equal,
                               operand0=0. if kind == 'positive' else arg, engine=nisa.vector_engine)
        elif kind == 'sum_edges':
            nisa.tensor_reduce(dst=dst, data=src, axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        elif kind in ('route', 'broadcast_mul', 'broadcast_add', 'limit'):
            expanded = src.broadcast(3, dst.shape[3])
            if src.shape[2] == 1:
                expanded = expanded.broadcast(2, dst.shape[2])
            other = _conv._view(slots, arg)
            if kind == 'route':
                nisa.tensor_copy_predicated(dst=dst, src=expanded, predicate=other.view(nl.uint32))
            else:
                op = nl.minimum if kind == 'limit' else (nl.add if kind == 'broadcast_add' else nl.multiply)
                nisa.tensor_tensor(dst=dst, data1=other, data2=expanded, op=op, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nparticle, nnode, nneighbor):
    """Specialize positive extents only. Enabled indices must be in range; dt finite and nonnegative."""
    sizes = nparticle, nnode, nneighbor
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive particle, node and slot counts')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nparticle=nparticle, nnode=nnode,
                                                            nneighbor=nneighbor))
    cx = _conv.Context(G)
    particle, grid, edge = (nparticle, 1), (nnode, 1), (nparticle, nneighbor)
    tails = (particle, grid, particle, grid, edge, edge, (1, 1), particle, grid, edge)
    types = tuple(np.int32 if name.endswith(('index', 'valid')) else np.float32 for name in BINDING.reads)
    for name, shape, dtype in zip(BINDING.reads, tails, types, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if dtype == np.int32 else nl.float32)
    for name, shape in zip(BINDING.writes[:4], (edge, edge, particle, grid), strict=True):
        cx.fields[name] = cx.temp(*shape)
    cx.fields['edge_valid'] = cx.temp(*edge, nl.int32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(tails) + len(outputs)

    @nki.jit
    def kernel(particle_temperature, grid_temperature, particle_capacity, grid_capacity, node_index,
               conductance, dt, particle_valid, grid_valid, neighbor_valid):
        sources = (particle_temperature, grid_temperature, particle_capacity, grid_capacity, node_index,
                   conductance, dt, particle_valid, grid_valid, neighbor_valid)
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(sources):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        results = []
        for num in outputs:
            result = nl.ndarray(shapes[num], dtype=dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[num])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(tails)], types)


def sph_mpm_heat_exchange(particle_temperature, grid_temperature, particle_capacity, grid_capacity, node_index,
                          conductance, dt, particle_valid, grid_valid, neighbor_valid):
    """The reference's call on the kernel: the same arguments, broadcast as the reference broadcasts them.

    Returns ``{output: array}`` with the fields of the reference's result (not the kernel's ``edge_valid``), in
    float32 and the reference's shapes.
    """
    particle_temperature = np.asarray(particle_temperature, np.float32)
    grid_temperature = np.asarray(grid_temperature, np.float32)
    node_index = np.asarray(node_index)
    nenv, nparticle = particle_temperature.shape
    nnode, nneighbor = grid_temperature.shape[1], node_index.shape[2]

    def field(value, tail, dtype=np.float32):
        return np.broadcast_to(np.asarray(value, dtype), (nenv, *tail))

    particle, grid, edge = (nparticle,), (nnode,), (nparticle, nneighbor)
    fields = dict(
        particle_temperature=particle_temperature, grid_temperature=grid_temperature,
        particle_capacity=field(particle_capacity, particle), grid_capacity=field(grid_capacity, grid),
        node_index=field(node_index, edge, np.int32), conductance=field(conductance, edge), dt=field(dt, ()),
        particle_valid=field(particle_valid, particle, bool), grid_valid=field(grid_valid, grid, bool),
        neighbor_valid=field(neighbor_valid, edge, bool), heat_flow=np.empty((nenv, *edge), np.float32),
        heat=np.empty((nenv, *edge), np.float32), particle_heat=np.empty((nenv, *particle), np.float32),
        grid_heat=np.empty((nenv, *grid), np.float32), edge_valid=np.empty((nenv, *edge), bool))
    kernel = build(nparticle=nparticle, nnode=nnode, nneighbor=nneighbor)
    result = kernel.simulate(_Data(nenv, np.float32, **fields))
    return {name: getattr(result, name) for name in BINDING.writes[:-1]}
