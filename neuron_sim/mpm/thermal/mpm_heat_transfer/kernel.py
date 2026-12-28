"""Fused MPM heat scatter, face exchange and particle commit."""

from collections import namedtuple
from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_grid_to_particle.kernel import execute_ops as execute_gather
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('mpm_heat_transfer',
                  ('mass', 'specific_heat', 'temperature', 'valid', 'node_index', 'weight', 'neighbor_valid',
                   'conductance', 'dt', 'boundary_power', 'fixed', 'fixed_temperature'),
                  ('grid_capacity', 'grid_heat', 'grid_temperature', 'conduction_heat', 'boundary_heat',
                   'grid_heat_new', 'grid_temperature_new', 'particle_temperature'))
HeatData = make_data_class(BINDING.reads + BINDING.writes)
HeatTransfer = namedtuple('HeatTransfer', BINDING.writes)
_LARGE = float(np.finfo(np.float32).max)  # |x| <= _LARGE holds for every finite float32


@dataclass(frozen=True)
class Grid:
    grid_shape: tuple
    nparticle: int
    nneighbor: int


def _positive(cx, tile, floor=0.):
    zero = cx.binary('fill', tile, floor)
    mask = cx.binary('greater', tile, zero)
    cx.release(zero)
    return mask


def _finite(cx, tile):
    """1 where ``tile`` is finite (``|tile| <= _LARGE``); 0 for infinities and NaN (comparisons with NaN are false)."""
    low = cx.binary('ge', tile, -_LARGE)
    high = cx.binary('le', tile, _LARGE)
    cx.issue('mul', low, low, high)
    cx.release(high)
    return low


def _scatter(cx):
    fields = cx.fields
    mass, specific, temperature = (fields[name] for name in BINDING.reads[:3])
    weight = fields['weight']
    count, width = weight.shape
    active = _positive(cx, mass)
    material = _positive(cx, specific)
    cx.issue('mul', active, active, material)
    cx.release(material)
    for field in (mass, specific, temperature):
        finite = _finite(cx, field)
        cx.issue('mul', active, active, finite)
        cx.release(finite)
    valid = cx.select(fields['valid'], active, 0.)
    cx.release(active)
    positive = _positive(cx, weight)
    supported = cx.select(fields['neighbor_valid'], positive, 0.)
    cx.release(positive)
    for slot in range(width):
        cx.issue('mul', supported.cols(slot), supported.cols(slot), valid)
    cx.release(valid)
    fraction = cx.select(supported, weight, 0.)
    nodes = fields['grid_capacity'].shape[0]
    safe = cx.temp(count, width, nl.int32)
    cx.issue('fill', safe, safe, nodes)
    cx.issue('copy_if', safe, fields['node_index'], supported)
    cx.release(supported)
    total = cx.temp(count, 1)
    cx.issue('sum_cols', total, fraction)
    has_weight = _positive(cx, total)
    inverse = emit_recip_or(cx, total, has_weight, 0.)
    cx.release(total)
    capacity = cx.binary('mul', mass, specific)
    amount, energy = cx.temp(count, width), cx.temp(count, width)
    for slot in range(width):
        part = fraction.cols(slot)
        cx.issue('mul', part, part, inverse)
        cx.issue('mul', amount.cols(slot), part, capacity)
        cx.issue('mul', energy.cols(slot), amount.cols(slot), temperature)
    for tile in (inverse, capacity, has_weight):
        cx.release(tile)
    match = cx.temp(count, width)
    for node in range(nodes):
        cx.ops.append(('match', match.ref(), safe.ref(), node))
        cx.instructions['Vector'] += 1
        for table, name in ((amount, 'grid_capacity'), (energy, 'grid_heat')):
            term = cx.select(match, table, 0.)
            target = fields[name].rows(node, 1)
            cx.ops.append(('sum_slots', target.ref(), term.ref(), None))
            cx.instructions['Vector'] += 1
            cx.release(term)
    for tile in (match, amount, energy):
        cx.release(tile)
    return fraction, safe


def _conduct(cx, shape, source, occupied):
    internal = cx.fields['conduction_heat']
    cx.issue('fill', internal, internal, 0.)
    for axis, size in enumerate(shape):
        if size == 1:
            continue
        stride = prod(shape[axis + 1:])
        length = (size - 1) * stride
        factor = cx.binary('mul', cx.fields['dt'], cx.fields['conductance'].cols(axis))
        for start in range(0, prod(shape), size * stride):
            end = start + stride
            connected = cx.binary('mul', occupied.rows(start, length), occupied.rows(end, length))
            flow = cx.binary('sub', source.rows(end, length), source.rows(start, length))
            cx.issue('mul_rows', flow, flow, factor)
            exchange = cx.select(connected, flow, 0.)
            left, right = internal.rows(start, length), internal.rows(end, length)
            cx.issue('add', left, left, exchange)
            cx.issue('sub', right, right, exchange)
            for tile in (connected, flow, exchange):
                cx.release(tile)
        cx.release(factor)


def emit(cx, model):
    fields = cx.fields
    capacity, heat, initial, internal, external, heat_new, final, updated = (fields[name] for name in BINDING.writes)
    fraction, safe = _scatter(cx)
    # a node capacity at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal
    # is inf
    occupied = _positive(cx, capacity, NODE_TINY)
    inverse = emit_recip_or(cx, capacity, occupied, 0.)
    cx.issue('mul', initial, heat, inverse)
    fixed = cx.select(fields['fixed'], occupied, 0.)
    source = cx.select(fixed, fields['fixed_temperature'], initial)
    _conduct(cx, model.grid_shape, source, occupied)
    power = cx.select(occupied, fields['boundary_power'], 0.)
    cx.issue('mul_rows', external, power, fields['dt'])
    cx.release(power)
    target = cx.binary('mul', capacity, source)
    change = cx.binary('sub', target, heat)
    cx.issue('sub', change, change, internal)
    cx.issue('copy_if', external, change, fixed)
    cx.issue('add', change, internal, external)
    cx.issue('add', heat_new, heat, change)
    cx.issue('copy_if', heat_new, target, fixed)
    cx.release(target)
    nodes = capacity.shape[0]
    table = cx.temp(nodes + 1, 1)
    delta = table.rows(0, nodes)
    cx.issue('fill', table.rows(nodes, 1), table.rows(nodes, 1), 0.)
    cx.issue('mul', delta, change, inverse)
    cx.issue('sub', change, source, initial)
    cx.issue('copy_if', delta, change, fixed)
    cx.issue('add', final, initial, delta)
    cx.issue('copy_if', final, source, fixed)
    for tile in (occupied, inverse, fixed, source, change):
        cx.release(tile)
    values = cx.temp(*fraction.shape)
    cx.ops.append(('gather', values.ref(), table.ref(), safe.ref()))
    cx.instructions['GpSimd'] += cx.G
    cx.issue('mul', values, values, fraction)
    increment = cx.temp(*updated.shape)
    cx.issue('sum_cols', increment, values)
    changed = cx.binary('mask_bits', increment, 0x7fffffff)
    result = cx.binary('add', fields['temperature'], increment)
    cx.issue('copy', updated, fields['temperature'])
    cx.issue('copy_if', updated, result, changed)
    for tile in (table, safe, fraction, values, increment, changed, result):
        cx.release(tile)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, source, node = instruction
        if kind == 'match':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, source), op0=nl.equal,
                               operand0=node, engine=nisa.vector_engine)
        elif kind == 'sum_slots':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, source), axis=(2, 3),
                               op=nl.add, engine=nisa.vector_engine)
        elif kind == 'gather':
            execute_gather(slots, (instruction,))
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m, G=1):
    cx = _conv.Context(G)
    particle = (m.nparticle, 1)
    slot = (m.nparticle, m.nneighbor)
    grid = (prod(m.grid_shape), 1)
    tails = (particle,) * 4 + (slot,) * 3 + ((1, 3), (1, 1)) + (grid,) * 3
    integers = ('valid', 'node_index', 'neighbor_valid', 'fixed')
    for name, tail in zip(BINDING.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*tail, dtype=nl.int32 if name in integers else nl.float32)
    for name in BINDING.writes:
        cx.fields[name] = cx.temp(*(particle if name == 'particle_temperature' else grid))
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(tails) + len(outputs)

    @nki.jit
    def kernel(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid, conductance, dt,
               boundary_power, fixed, fixed_temperature):
        inputs = (mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid, conductance, dt,
                  boundary_power, fixed, fixed_temperature)
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[num], src=field)
        execute_ops(slots, ops)
        results = [nl.ndarray(shapes[num], nl.float32, buffer=nl.shared_hbm) for num in outputs]
        for pos, num in enumerate(outputs):
            nisa.dma_copy(dst=results[pos], src=slots[num])
        return tuple(results)

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(tails)], types)


def prepare(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid, grid_shape, conductance, dt,
            *, boundary_power=0, fixed=None, fixed_temperature=None):
    """Validate the heat transfer array interface and expand scalar ports for DMA.

    As the reference, a particle with a non-finite temperature, mass or specific heat takes no part and keeps its
    own temperature.
    """
    if any(field.dtype != np.float32 for field in (mass, specific_heat, temperature, weight)):
        raise TypeError('expected float32 particle fields and weights')
    if mass.ndim != 2 or any(field.shape != mass.shape for field in (specific_heat, temperature, valid)):
        raise ValueError('expected particle fields on (env, particle)')
    if (weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not (weight.shape == node_index.shape == neighbor_valid.shape)):
        raise ValueError('expected matching neighbor slots')
    if node_index.dtype.kind not in 'iu' or valid.dtype != np.bool_ or neighbor_valid.dtype != np.bool_:
        raise TypeError('expected integer indices and boolean masks')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or (shape < 0).any():
        raise ValueError('expected three nonnegative node counts')
    shape = tuple(map(int, shape))
    nenv, count = mass.shape
    nodes = prod(shape)
    grid = (nenv, nodes)
    outside = (node_index < 0) | (node_index >= nodes)
    if outside.any():
        active = (valid & (mass > 0) & (specific_heat > 0) & np.isfinite(temperature) & np.isfinite(mass)
                  & np.isfinite(specific_heat))
        if (outside & neighbor_valid & (weight > 0) & active[..., None]).any():
            raise IndexError('active slot outside grid')
    dt = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    conductance = np.broadcast_to(np.asarray(conductance, np.float32), (3,))
    if any(not np.isfinite(field).all() or (field < 0).any() for field in (dt, conductance)):
        raise ValueError('expected finite nonnegative dt and conductance')
    if (fixed is None) != (fixed_temperature is None):
        raise ValueError('supply fixed mask and temperature together')
    if fixed is None:
        fixed, fixed_temperature = np.zeros(grid, bool), 0
    if fixed.shape != grid or fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask on (env, node)')
    power, target = (np.broadcast_to(np.asarray(field, np.float32), grid)
                     for field in (boundary_power, fixed_temperature))
    if not nodes:
        shape = (1, 1, 1)
        grid = (nenv, 1)
        power = target = np.zeros(grid, np.float32)
        fixed = np.zeros(grid, bool)
    if not count:
        mass = specific_heat = temperature = np.zeros((nenv, 1), np.float32)
        valid = np.zeros(mass.shape, bool)
    if not count or not weight.shape[2]:
        weight = np.zeros((*mass.shape, 1), np.float32)
        node_index = np.zeros(weight.shape, np.int32)
        neighbor_valid = np.zeros(weight.shape, bool)
    model = Grid(shape, mass.shape[1], weight.shape[2])
    outputs = [np.empty(grid, np.float32) for _ in range(7)]
    data = HeatData(nenv, np.float32, mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid,
                    np.broadcast_to(conductance, (nenv, 3)), dt, power, fixed, target, *outputs, np.empty_like(mass))
    return model, data


def run(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid, grid_shape, conductance, dt,
        *, boundary_power=0, fixed=None, fixed_temperature=None):
    model, data = prepare(mass, specific_heat, temperature, valid, node_index, weight, neighbor_valid,
                          grid_shape, conductance, dt, boundary_power=boundary_power, fixed=fixed,
                          fixed_temperature=fixed_temperature)
    result = build(model).simulate(data)
    return HeatTransfer(*(getattr(result, name)[:, :prod(grid_shape)] for name in BINDING.writes[:-1]),
                        result.particle_temperature[:, :mass.shape[1]])
