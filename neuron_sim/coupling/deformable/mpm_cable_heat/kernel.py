"""Single-step, node-owned particle / cable heat exchange on resident NKI tiles."""

from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as mpm_grid_to_particle
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'mpm_cable_heat',
    ('mass', 'specific_heat', 'temperature', 'valid', 'node_index', 'weight', 'neighbor_valid',
     'position', 'cable_capacity', 'cable_temperature', 'coordinate', 'sample_index', 'sample_weight',
     'sample_neighbor_valid', 'length_fraction', 'resistance', 'dt', 'sample_valid'),
    ('sample_position', 'sample_capacity', 'sample_temperature', 'sample_heat', 'grid_capacity',
     'grid_temperature', 'grid_heat_change', 'node_heat', 'particle_temperature', 'cable_temperature'))
HeatData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


@dataclass(frozen=True)
class Model:
    nparticle: int
    nneighbor: int
    grid_shape: tuple
    nnode: int
    edges: tuple
    sample_edge: tuple
    sample_width: int


def prepare(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid, grid_shape,
            position, cable_capacity, cable_temperature, edges, sample_edge, coordinate,
            sample_index, sample_weight, sample_neighbor_valid, length_fraction, resistance, dt,
            sample_valid=True):
    """Pack the reference arrays as a static Model and dynamic HeatData, without computing contact terms."""
    nenv, count = mass.shape
    samples = (nenv, len(sample_edge))
    model = Model(count, weight.shape[2], tuple(map(int, grid_shape)), cable_capacity.shape[1],
                  tuple(map(tuple, edges)), tuple(sample_edge), sample_weight.shape[2])
    grid = (nenv, prod(model.grid_shape))

    def broadcast(value):
        return np.broadcast_to(np.asarray(value, np.float32), samples)

    data = HeatData(nenv, np.float32, mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid,
                    position, cable_capacity, cable_temperature, broadcast(coordinate), sample_index, sample_weight,
                    sample_neighbor_valid, broadcast(length_fraction), broadcast(resistance),
                    np.broadcast_to(np.asarray(dt, np.float32), (nenv,)), np.broadcast_to(sample_valid, samples),
                    np.empty((*samples, 3), np.float32), *(np.empty(samples, np.float32) for _ in range(3)),
                    *(np.empty(grid, np.float32) for _ in range(3)), np.empty_like(cable_capacity),
                    np.empty_like(temperature))
    return model, data


def _release(cx, *tiles):
    for tile in tiles:
        cx.release(tile)


def _positive(cx, value, floor=0.):
    zero = cx.binary('fill', value, floor)
    mask = cx.binary('greater', value, zero)
    cx.release(zero)
    return mask


def _inverse(cx, value):
    mask = _positive(cx, value)
    result = emit_recip_or(cx, value, mask, 0.)
    cx.release(mask)
    return result


def _vector(cx, op, target, source, operand=None):
    cx.ops.append((op, target.ref(), source.ref(), operand))
    cx.instructions['Vector'] += 1


def _expand(cx, column, width):
    expanded = cx.temp(column.shape[0], width)
    _vector(cx, 'expand', expanded, column)
    return expanded


def _gather(cx, table, index):
    values = cx.temp(*index.shape)
    cx.ops.append(('gather', values.ref(), table.ref(), index.ref()))
    cx.instructions['GpSimd'] += cx.G
    return values


def _stencil(cx, active, index, weight, valid, capacity=None):
    enabled = _expand(cx, active, weight.shape[1])
    masked = cx.select(valid, weight, 0.)
    positive = _positive(cx, masked)
    cx.issue('mul', enabled, enabled, positive)
    safe = cx.temp(*index.shape, nl.int32)
    cx.issue('fill', safe, safe, 0)
    cx.issue('copy_if', safe, index, enabled)
    if capacity is not None:
        values = _gather(cx, capacity, safe)
        occupied = _positive(cx, values, NODE_TINY)
        cx.issue('mul', enabled, enabled, occupied)
        cx.release(occupied)
    share = cx.select(enabled, masked, 0.)
    _release(cx, masked, positive, enabled)
    total = cx.temp(share.shape[0], 1)
    cx.issue('sum_cols', total, share)
    inverse = _inverse(cx, total)
    scale = _expand(cx, inverse, share.shape[1])
    cx.issue('mul', share, share, scale)
    _release(cx, total, inverse, scale)
    if capacity is not None:
        cx.issue('mul', values, values, share)
        cx.issue('sum_cols', cx.fields['sample_capacity'], values)
        cx.release(values)
    return safe, share


def _deposit(cx):
    fields = cx.fields
    positive_mass = _positive(cx, fields['mass'])
    live = cx.select(fields['valid'], positive_mass, 0.)
    specific = _positive(cx, fields['specific_heat'])
    cx.issue('mul', live, live, specific)
    _release(cx, positive_mass, specific)
    index, share = _stencil(cx, live, fields['node_index'], fields['weight'], fields['neighbor_valid'])
    amount = cx.binary('mul', fields['mass'], fields['specific_heat'])
    clean = cx.select(live, amount, 0.)
    width = share.shape[1]
    amounts = _expand(cx, clean, width)
    cx.issue('mul', amounts, amounts, share)
    temperatures = _expand(cx, fields['temperature'], width)
    _release(cx, live, amount, clean)
    capacity, baseline = fields['grid_capacity'], fields['grid_temperature']
    for node in range(capacity.shape[0]):
        match = cx.temp(*share.shape)
        _vector(cx, 'match', match, index, node)
        part = cx.binary('mul', match, amounts)
        _vector(cx, 'total', capacity.rows(node, 1), part)
        candidates = cx.select(part, temperatures, float('inf'))
        _vector(cx, 'minimum', baseline.rows(node, 1), candidates)
        _release(cx, match, part, candidates)
    # a node capacity at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal
    # is inf
    occupied = _positive(cx, capacity, NODE_TINY)
    base = cx.select(occupied, baseline, 0.)
    local = _gather(cx, base, index)
    cx.issue('sub', temperatures, temperatures, local)
    excess = cx.select(amounts, temperatures, 0.)
    cx.issue('mul', excess, excess, amounts)
    _release(cx, local, temperatures, amounts)
    _scatter(cx, baseline, index, excess)
    inverse = emit_recip_or(cx, capacity, occupied, 0.)
    cx.issue('mul', baseline, baseline, inverse)
    cx.issue('add', baseline, baseline, base)
    _release(cx, base, occupied, excess)
    return index, share, inverse


def _scatter(cx, grid, index, values):
    match = cx.temp(*values.shape)
    for node in range(grid.shape[0]):
        _vector(cx, 'match', match, index, node)
        cx.issue('mul', match, match, values)
        _vector(cx, 'total', grid.rows(node, 1), match)
    cx.release(match)


def _geometry(cx, endpoints):
    fields = cx.fields
    start, end = endpoints
    coord = fields['coordinate']
    origin = _conv.gather_static(cx, fields['position'], start)
    segment = _conv.gather_static(cx, fields['position'], end)
    cx.issue('sub', segment, segment, origin)
    factor = _expand(cx, coord, 3)
    location = fields['sample_position']
    cx.issue('mul', location, segment, factor)
    cx.issue('add', location, origin, location)
    cx.issue('mul', segment, segment, segment)
    square = cx.temp(*coord.shape)
    cx.issue('sum_cols', square, segment)
    _release(cx, segment, origin, factor)
    positive = _positive(cx, square)
    safe = cx.select(positive, square, 1.)
    length = emit_rsqrt(cx, safe)
    cx.issue('mul', length, length, square)
    cx.issue('mul', length, length, fields['length_fraction'])
    _release(cx, positive, square, safe)
    nonzero = _positive(cx, length)
    active = cx.select(fields['sample_valid'], nonzero, 0.)
    cx.release(nonzero)
    for nodes, op, bound in ((start, 'ge', 1.), (end, 'le', 0.)):
        capacity = _conv.gather_static(cx, fields['cable_capacity'], nodes)
        ok = _positive(cx, capacity)
        exempt = cx.binary(op, coord, bound)
        cx.issue('copy_if', ok, exempt, exempt)
        cx.issue('mul', active, active, ok)
        _release(cx, capacity, ok, exempt)
    return length, active


def _sample(cx, active):
    fields = cx.fields
    index, basis = _stencil(cx, active, fields['sample_index'], fields['sample_weight'],
                            fields['sample_neighbor_valid'], fields['grid_capacity'])
    values = _gather(cx, fields['grid_temperature'], index)
    candidates = cx.select(basis, values, float('inf'))
    minimum = cx.temp(*active.shape)
    cx.issue('min_cols', minimum, candidates)
    supported = _positive(cx, fields['sample_capacity'])
    base = cx.select(supported, minimum, 0.)
    local = _expand(cx, base, basis.shape[1])
    cx.issue('sub', values, values, local)
    cx.issue('mul', values, values, basis)
    temperature = fields['sample_temperature']
    cx.issue('sum_cols', temperature, values)
    cx.issue('add', temperature, temperature, base)
    _release(cx, candidates, minimum, values, local, base)
    return index, basis, supported


def _exchange(cx, endpoints, length, supported):
    fields = cx.fields
    coord, resistance = fields['coordinate'], fields['resistance']
    start, end = endpoints
    first = _conv.gather_static(cx, fields['cable_temperature'], start)
    cable = _conv.gather_static(cx, fields['cable_temperature'], end)
    cx.issue('sub', cable, cable, first)
    cx.issue('mul', cable, cable, coord)
    cx.issue('add', cable, cable, first)
    cx.issue('sub', cable, fields['sample_temperature'], cable)
    finite = cx.binary('lt', resistance, float('inf'))
    inverse = emit_recip_or(cx, resistance, finite, 0.)
    cx.issue('mul_rows', length, length, fields['dt'])
    enabled = _positive(cx, length)
    cx.issue('mul', enabled, enabled, finite)
    cx.issue('mul', enabled, enabled, supported)
    cx.issue('mul', length, length, inverse)
    cx.issue('mul', length, length, cable)
    heat = fields['sample_heat']
    cx.issue('fill', heat, heat, 0.)
    cx.issue('copy_if', heat, length, enabled)
    _release(cx, first, cable, inverse, finite, enabled)
    node_heat = fields['node_heat']
    cx.issue('fill', node_heat, node_heat, 0.)
    part = cx.binary('fill', coord, 1.)
    cx.issue('sub', part, part, coord)
    cx.issue('mul', part, part, heat)
    _conv.scatter_add_static(cx, node_heat, start, part)
    cx.issue('mul', part, coord, heat)
    _conv.scatter_add_static(cx, node_heat, end, part)
    cx.release(part)


def _commit(cx, target, initial, delta):
    changed = cx.binary('mask_bits', delta, 0x7fffffff)
    cx.issue('add', delta, initial, delta)
    if target != initial:
        cx.issue('copy', target, initial)
    cx.issue('copy_if', target, delta, changed)
    _release(cx, changed, delta)


def emit(cx, model, endpoints):
    fields = cx.fields
    particles, share, inverse = _deposit(cx)
    length, active = _geometry(cx, endpoints)
    samples, basis, supported = _sample(cx, active)
    _exchange(cx, endpoints, length, supported)
    _release(cx, length, active, supported)
    loss = _expand(cx, fields['sample_heat'], model.sample_width)
    cx.issue('mul', loss, loss, basis)
    change = fields['grid_heat_change']
    _scatter(cx, change, samples, loss)
    zero = cx.binary('fill', change, 0.)
    cx.issue('sub', change, zero, change)
    _release(cx, samples, basis, loss, zero)
    cx.issue('mul', inverse, inverse, change)
    increments = _gather(cx, inverse, particles)
    cx.issue('mul', increments, increments, share)
    delta = cx.temp(model.nparticle, 1)
    cx.issue('sum_cols', delta, increments)
    _release(cx, particles, share, inverse, increments)
    _commit(cx, fields['particle_temperature'], fields['temperature'], delta)
    rise = _inverse(cx, fields['cable_capacity'])
    cx.issue('mul', rise, rise, fields['node_heat'])
    _commit(cx, fields['cable_temperature'], fields['cable_temperature'], rise)


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, source, operand = instruction
        if op in ('expand', 'match', 'total', 'minimum'):
            target, data = _conv._view(slots, dest), _conv._view(slots, source)
            if op == 'expand':
                nisa.tensor_copy(dst=target, src=data.broadcast(3, target.shape[3]), engine=nisa.vector_engine)
            elif op == 'match':
                nisa.tensor_scalar(dst=target, data=data, op0=nl.equal, operand0=operand, engine=nisa.vector_engine)
            else:
                nisa.tensor_reduce(dst=target, data=data, op=nl.add if op == 'total' else nl.min,
                                   axis=(2, 3), engine=nisa.vector_engine)
        else:
            mpm_grid_to_particle.execute_ops(slots, (instruction,))


def build(m, G=1):
    """Specialize topology only. Live positive-weight slots must address the grid."""
    particle, cable, sample = (m.nparticle, 1), (m.nnode, 1), (len(m.sample_edge), 1)
    stencil, arc = (m.nparticle, m.nneighbor), (sample[0], m.sample_width)
    grid = (max(1, prod(m.grid_shape)), 1)
    if min(*stencil, *arc, m.nnode) <= 0 or len(m.grid_shape) != 3 or min(m.grid_shape) < 0:
        raise ValueError('expected positive point and slot counts and three nonnegative grid dimensions')
    edges, keys = np.asarray(m.edges), np.asarray(m.sample_edge)
    if (edges.ndim != 2 or edges.shape[1] != 2 or keys.ndim != 1 or edges.dtype.kind not in 'iu'
            or keys.dtype.kind not in 'iu' or edges.min() < 0 or edges.max() >= m.nnode
            or keys.min() < 0 or keys.max() >= len(edges)):
        raise ValueError('invalid cable topology')
    endpoints = tuple(tuple(map(int, row)) for row in edges[keys].T)
    tails = (particle, particle, particle, particle, stencil, stencil, stencil, (m.nnode, 3), cable, cable,
             sample, arc, arc, arc, sample, sample, (1, 1), sample)
    outputs = ((sample[0], 3), sample, sample, sample, grid, grid, grid, cable, particle, cable)
    cx = _conv.Context(G)
    for name, tail in zip(BINDING.reads, tails, strict=True):
        integer = name.endswith(('valid', 'index'))
        cx.fields[name] = cx.temp(*tail, nl.int32 if integer else nl.float32)
    for name, tail in zip(BINDING.writes, outputs, strict=True):
        if name not in cx.fields:
            cx.fields[name] = cx.temp(*tail)
    emit(cx, m, endpoints)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    names = tuple(name for name in BINDING.writes if prod(m.grid_shape) or not name.startswith('grid_'))
    results = tuple(cx.fields[name].slot for name in names)
    cx.instructions['DMA'] += len(tails) + len(results)

    @nki.jit
    def kernel(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid,
               position, cable_capacity, cable_temperature, coordinate, sample_index, sample_weight,
               sample_neighbor_valid, length_fraction, resistance, dt, sample_valid):
        sources = (mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid,
                   position, cable_capacity, cable_temperature, coordinate, sample_index, sample_weight,
                   sample_neighbor_valid, length_fraction, resistance, dt, sample_valid)
        slots = [nl.ndarray(shape, types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(sources):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        result = []
        for num in results:
            output = nl.ndarray(shapes[num], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[num])
            result.append(output)
        return tuple(result)

    dtypes = tuple(np.int32 if kind == nl.int32 else np.float32 for kind in types[:len(tails)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(tails)], dtypes, output_names=names)
