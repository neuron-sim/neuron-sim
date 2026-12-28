"""Material-resolved MPM face and contact heat, with resident fixed sweeps."""

from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class


class ContactHeat(NamedTuple):
    grid_capacity: np.ndarray
    grid_heat: np.ndarray
    grid_temperature: np.ndarray
    conduction_heat: np.ndarray
    round_temperature: np.ndarray
    round_pair_heat: np.ndarray
    pair_heat: np.ndarray
    contact_heat: np.ndarray
    grid_heat_new: np.ndarray
    grid_temperature_new: np.ndarray
    particle_temperature: np.ndarray
    history: np.ndarray


BINDING = Binding('mpm_contact_heat_network', (
    'mass', 'specific_heat', 'temperature', 'material', 'valid', 'node_index', 'weight', 'neighbor_valid',
    'resistance', 'dt', 'conductance', 'contact', 'previous', 'reset'), ContactHeat._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_INTEGER = {'material', 'valid', 'node_index', 'neighbor_valid', 'contact', 'reset'}


class Spec(NamedTuple):
    particles: int
    slots: int
    grid_shape: tuple
    materials: int
    rounds: int


def bind(mass, specific_heat, temperature, material, valid, node_index, weight, neighbor_valid,
         grid_shape, resistance, dt, rounds, *, conductance=0, contact=True, history=None, reset=False):
    if any(array.dtype != np.float32 for array in (mass, specific_heat, temperature, weight)):
        raise TypeError('expected float32 particle data')
    if any(array.dtype.kind not in 'iu' for array in (material, node_index)):
        raise TypeError('expected integer indices')
    if any(np.asarray(mask).dtype != np.bool_ for mask in (valid, neighbor_valid, contact, reset)):
        raise TypeError('expected boolean masks')
    envs, particles = mass.shape
    if any(array.shape != mass.shape for array in (specific_heat, temperature, material, valid)):
        raise ValueError('expected matching particle arrays')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not weight.shape == node_index.shape == neighbor_valid.shape):
        raise ValueError('expected matching particle slots')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or min(shape) < 1:
        raise ValueError('expected three positive grid sizes')
    resistance = np.asarray(resistance, np.float32)
    if resistance.ndim < 2 or resistance.shape[-1] != resistance.shape[-2]:
        raise ValueError('expected square resistance matrix')
    count = resistance.shape[-1]
    if not isinstance(rounds, (int, np.integer)) or min(particles, weight.shape[2], count, rounds) < 1:
        raise ValueError('expected positive particle, slot, material and sweep counts')
    spec = Spec(particles, weight.shape[2], tuple(map(int, shape)), count, int(rounds))
    grid = (envs, prod(spec.grid_shape), count)
    pairs = (*grid, count)
    if history is None:
        history = np.zeros(pairs, np.float32)
    if history.shape != pairs or history.dtype != np.float32:
        raise ValueError('expected matching float32 history')
    coefficients = np.broadcast_to(np.asarray(conductance, np.float32), (count, 3))
    dt = np.broadcast_to(np.asarray(dt, np.float32), (envs,))
    if any(not np.isfinite(field).all() or (field < 0).any() for field in (coefficients, dt)):
        raise ValueError('expected finite nonnegative conductance and dt')
    if not (resistance > -float('inf')).all():
        raise ValueError('invalid resistance')
    inputs = (mass, specific_heat, temperature, material, valid, node_index, weight, neighbor_valid,
              np.broadcast_to(resistance, pairs), dt, np.broadcast_to(coefficients.T, (envs, 3, count)),
              np.broadcast_to(contact, pairs), history, np.broadcast_to(reset, (envs,)))
    trace = (envs, spec.rounds, *grid[1:])
    outputs = (grid, grid, grid, grid, trace, (*trace, count), pairs, grid, grid, grid, mass.shape, pairs)
    return spec, _Data(envs, np.float32, *inputs, *(np.empty(size, np.float32) for size in outputs))


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, source, arg = instruction
        if kind not in ('equal', 'finite', 'total', 'expand_mul'):
            _conv.execute_ops(slots, (instruction,))
            continue
        dst, src = _conv._view(slots, dest), _conv._view(slots, source)
        if kind == 'equal':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=arg, engine=nisa.vector_engine)
        elif kind == 'finite':
            nisa.activation(dst=dst, data=src, op=nl.is_finite)
        elif kind == 'total':
            nisa.tensor_reduce(dst=dst, data=src, op=nl.add, axis=(2, 3), engine=nisa.vector_engine)
        else:
            factor = _conv._view(slots, arg)
            if factor.shape[2] != src.shape[2]:
                factor = factor.broadcast(2, src.shape[2])
            if factor.shape[3] != src.shape[3]:
                factor = factor.broadcast(3, src.shape[3])
            nisa.tensor_tensor(dst=dst, data1=src, data2=factor, op=nl.multiply, engine=nisa.vector_engine)


def _op(cx, kind, src, arg=None, dst=None):
    if dst is None:
        dst = cx.temp(*src.shape)
    cx.ops.append((kind, dst.ref(), src.ref(), arg.ref() if isinstance(arg, _conv.Tile) else arg))
    cx.instructions['Scalar' if kind == 'finite' else 'Vector'] += 1
    return dst


def _positive(cx, src, floor=0.):
    zero = cx.binary('fill', src, floor)
    mask = cx.binary('greater', src, zero)
    cx.release(zero)
    return mask


def _scatter(cx, spec):
    fields = cx.fields
    mass, specific = fields['mass'], fields['specific_heat']
    massive, thermal = _positive(cx, mass), _positive(cx, specific)
    cx.issue('mul', massive, massive, thermal)
    supported = cx.select(fields['valid'], massive, 0.)
    cx.release(massive)
    cx.release(thermal)
    weights = cx.select(fields['neighbor_valid'], fields['weight'], 0.)
    mask = _positive(cx, weights)
    _op(cx, 'expand_mul', mask, supported, mask)
    cx.release(supported)
    surviving = cx.select(mask, weights, 0.)
    cx.release(weights)
    total = cx.temp(spec.particles, 1)
    cx.issue('sum_cols', total, surviving)
    positive = _positive(cx, total)
    inverse = prim_recip.emit_recip_or(cx, total, positive, 0.)
    fraction = _op(cx, 'expand_mul', surviving, inverse)
    for tile in (total, surviving, positive, inverse):
        cx.release(tile)
    capacity = cx.binary('mul', mass, specific)
    amounts = _op(cx, 'expand_mul', fraction, capacity)
    cx.release(capacity)
    energy = _op(cx, 'expand_mul', amounts, fields['temperature'])
    phases = [_op(cx, 'equal', fields['material'], phase) for phase in range(spec.materials)]
    matches = []
    for node in range(prod(spec.grid_shape)):
        match = _op(cx, 'equal', fields['node_index'], node)
        cx.issue('mul', match, match, mask)
        matches.append(match)
        for phase, selected in enumerate(phases):
            address = _op(cx, 'expand_mul', match, selected)
            for name, value in (('grid_capacity', amounts), ('grid_heat', energy)):
                local = cx.select(address, value, 0.)
                _op(cx, 'total', local, dst=fields[name].rows(node, 1).cols(phase))
                cx.release(local)
            cx.release(address)
    for tile in (amounts, energy, mask):
        cx.release(tile)
    return fraction, matches, phases


def _faces(cx, spec, occupied):
    fields = cx.fields
    initial, internal = fields['grid_temperature'], fields['conduction_heat']
    cx.issue('fill', internal, internal, 0.)
    nodes = prod(spec.grid_shape)
    for axis, length in enumerate(spec.grid_shape):
        if length == 1:
            continue
        stride = prod(spec.grid_shape[axis + 1:])
        scale = _op(cx, 'expand_mul', fields['conductance'].rows(axis, 1), fields['dt'])
        block = stride * length
        width = block - stride
        for start in range(0, nodes, block):
            left, right = start, start + stride
            gap = cx.binary('sub', initial.rows(right, width), initial.rows(left, width))
            both = cx.binary('mul', occupied.rows(left, width), occupied.rows(right, width))
            cx.issue('mul_rows', gap, gap, scale)
            flow = cx.select(both, gap, 0.)
            for side, op in ((left, 'add'), (right, 'sub')):
                target = internal.rows(side, width)
                cx.issue(op, target, target, flow)
            for tile in (gap, both, flow):
                cx.release(tile)
        cx.release(scale)


def _solve(cx, spec, base, occupied, inverse):
    fields = cx.fields
    nodes, count = base.shape
    pair, net = fields['pair_heat'], fields['contact_heat']
    for tile in (pair, net):
        cx.issue('fill', tile, tile, 0.)
    edges = []
    for first in range(count):
        for second in range(first + 1, count):
            forward, reverse = first * count + second, second * count + first
            resistance = fields['resistance'].cols(forward)
            finite = _op(cx, 'finite', resistance)
            enabled = cx.select(fields['contact'].cols(forward), finite, 0.)
            cx.release(finite)
            for phase in (first, second):
                cx.issue('mul', enabled, enabled, occupied.cols(phase))
            diagonal = cx.binary('add', inverse.cols(first), inverse.cols(second))
            cx.issue('mul_rows', diagonal, diagonal, fields['dt'])
            cx.issue('add', diagonal, diagonal, resistance)
            factor = prim_recip.emit_recip_or(cx, diagonal, enabled, 0.)
            gap = cx.binary('sub', base.cols(second), base.cols(first))
            edges.append((first, second, forward, reverse, enabled, factor, gap))
            cx.release(diagonal)

    for sweep in range(spec.rounds):
        for first, second, forward, reverse, enabled, factor, gap in edges:
            old = pair.cols(forward)
            left, right = net.cols(first), net.cols(second)
            cx.issue('sub', left, left, old)
            cx.issue('add', right, right, old)
            hot = cx.binary('mul', right, inverse.cols(second))
            cold = cx.binary('mul', left, inverse.cols(first))
            cx.issue('add', hot, gap, hot)
            cx.issue('sub', hot, hot, cold)
            cx.issue('mul_rows', hot, hot, fields['dt'])
            cx.issue('mul', hot, hot, factor)
            cx.issue('fill', old, old, 0.)
            cx.issue('copy_if', old, hot, enabled)
            cx.issue('neg', pair.cols(reverse), old)
            cx.issue('add', left, left, old)
            cx.issue('sub', right, right, old)
            cx.release(hot)
            cx.release(cold)
        for phase in range(count):
            cx.issue('sum_cols', net.cols(phase), pair.cols(phase * count, count))
        current = fields['round_temperature'].rows(sweep * nodes, nodes)
        cx.issue('mul', current, net, inverse)
        cx.issue('add', current, base, current)
        cx.issue('copy', fields['round_pair_heat'].rows(sweep * nodes, nodes), pair)
    cx.issue('copy', fields['grid_temperature_new'], current)
    cx.issue('copy', fields['history'], pair)
    keep = _op(cx, 'equal', fields['reset'], 0)
    for _, _, forward, reverse, enabled, factor, gap in edges:
        cx.release(factor)
        cx.release(gap)
        cx.issue('mul_rows', enabled, enabled, keep)
        for column in (forward, reverse):
            cumulative = cx.binary('add', fields['previous'].cols(column), pair.cols(column))
            cx.issue('copy_if', fields['history'].cols(column), cumulative, enabled)
            cx.release(cumulative)
        cx.release(enabled)
    cx.release(keep)


def emit(cx, spec):
    fields = cx.fields
    fraction, matches, phases = _scatter(cx, spec)
    capacity, heat = fields['grid_capacity'], fields['grid_heat']
    # a node capacity at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal
    # is inf
    occupied = _positive(cx, capacity, NODE_TINY)
    inverse = prim_recip.emit_recip_or(cx, capacity, occupied, 0.)
    cx.issue('mul', fields['grid_temperature'], heat, inverse)
    _faces(cx, spec, occupied)
    base = cx.binary('add', heat, fields['conduction_heat'])
    cx.issue('mul', base, base, inverse)
    _solve(cx, spec, base, occupied, inverse)
    cx.release(base)
    cx.release(occupied)
    delta = cx.binary('add', fields['conduction_heat'], fields['contact_heat'])
    cx.issue('add', fields['grid_heat_new'], heat, delta)
    cx.issue('mul', delta, delta, inverse)
    cx.release(inverse)
    returned = cx.binary('fill', fraction, 0.)
    for node, match in enumerate(matches):
        for phase, selected in enumerate(phases):
            address = _op(cx, 'expand_mul', match, selected)
            value = _op(cx, 'expand_mul', fraction, delta.rows(node, 1).cols(phase))
            cx.issue('copy_if', returned, value, address)
            cx.release(value)
            cx.release(address)
        cx.release(match)
    for tile in (*phases, fraction, delta):
        cx.release(tile)
    increment = cx.temp(spec.particles, 1)
    cx.issue('sum_cols', increment, returned)
    updated = cx.binary('add', fields['temperature'], increment)
    cx.issue('copy', fields['particle_temperature'], fields['temperature'])
    changed = cx.binary('mask_bits', increment, 0x7fffffff)
    cx.issue('copy_if', fields['particle_temperature'], updated, changed)
    for tile in (returned, increment, updated, changed):
        cx.release(tile)


def build(m: Spec, G=1) -> _conv.Kernel:
    cx = _conv.Context(G)
    particle, stencil = (m.particles, 1), (m.particles, m.slots)
    nodes, count = prod(m.grid_shape), m.materials
    grid, pair = (nodes, count), (nodes, count * count)
    inputs = (particle,) * 5 + (stencil,) * 3 + (pair, (1, 1), (3, count), pair, pair, (1, 1))
    outputs = (grid,) * 4 + ((m.rounds * nodes, count), (m.rounds * nodes, count * count), pair,
                             grid, grid, grid, particle, pair)
    for name, tail in zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True):
        cx.fields[name] = cx.temp(*tail, nl.int32 if name in _INTEGER else nl.float32)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    start, stop = len(inputs), len(inputs) + len(outputs)
    cx.instructions['DMA'] = stop

    @nki.jit
    def kernel(mass, specific_heat, temperature, material, valid, node_index, weight, neighbor_valid,
               resistance, dt, conductance, contact, previous, reset):
        sources = (mass, specific_heat, temperature, material, valid, node_index, weight, neighbor_valid,
                   resistance, dt, conductance, contact, previous, reset)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(start):
            nisa.dma_copy(dst=slots[index], src=sources[index])
        _execute(slots, ops)
        results = [nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm) for index in range(start, stop)]
        for index in range(stop - start):
            nisa.dma_copy(dst=results[index], src=slots[start + index])
        return tuple(results)

    types = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:start], types)


def run(*args, **kwargs) -> ContactHeat:
    """Simulate valid float32 inputs with in-range active indices and symmetric positive active edges."""
    spec, data = bind(*args, **kwargs)
    result = build(spec).simulate(data)
    return ContactHeat(*(getattr(result, name) for name in BINDING.writes))
