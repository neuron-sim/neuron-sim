"""Runtime six-face thermal exchange on a static Cartesian grid."""

from collections import namedtuple
from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('mpm_thermal_boundary', (
    'mass', 'specific_heat', 'energy', 'valid', 'node_index', 'weight', 'neighbor_valid', 'conductance', 'dt',
    'enabled', 'area', 'flux', 'convection', 'ambient', 'fixed', 'fixed_temperature'), (
    'grid_capacity', 'grid_heat', 'grid_temperature', 'conduction_heat', 'flux_heat', 'convection_heat',
    'fixed_heat', 'boundary_heat', 'external_heat', 'grid_heat_new', 'grid_temperature_new', 'slot_heat',
    'particle_heat', 'particle_energy'))
ThermalBoundary = namedtuple('ThermalBoundary', BINDING.writes)
ThermalData = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class Grid:
    nparticle: int
    nneighbor: int
    grid_shape: tuple


def _vector(cx, op, dst, src, arg=None):
    cx.ops.append((op, dst.ref(), src.ref(), arg))
    cx.instructions['Vector'] += 1
    return dst


def _expand(cx, src, width):
    return _vector(cx, 'expand', cx.temp(src.shape[0], width), src, width)


def _sum(cx, src):
    total = cx.temp(src.shape[0], 1)
    cx.issue('sum_cols', total, src)
    return total


def _positive(cx, value, floor=0.):
    zero = cx.binary('fill', value, floor)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def _deposit(cx, nodes):
    fields = cx.fields
    mass, heat, energy, valid, index, weight, neighbor = (fields[name] for name in BINDING.reads[:7])
    count, width = weight.shape
    active = cx.binary('copy', valid)
    for data in (mass, heat):
        positive = _positive(cx, data)
        cx.issue('mul', active, active, positive)
        cx.release(positive)
    mask = _expand(cx, active, width)
    cx.release(active)
    cx.issue('mul', mask, mask, neighbor)
    positive = _positive(cx, weight)
    cx.issue('mul', mask, mask, positive)
    cx.release(positive)
    fraction = cx.select(mask, weight, 0.)
    safe = cx.temp(count, width, nl.int32)
    cx.issue('fill', safe, safe, nodes)
    cx.issue('copy_if', safe, index, mask)
    cx.release(mask)
    total = _sum(cx, fraction)
    supported = _positive(cx, total)
    inverse = emit_recip_or(cx, total, supported, 0., seed=_vector_recip, steps=0)
    cx.release(total)
    capacity = cx.select(supported, mass, 0.)
    specific = cx.select(supported, heat, 0.)
    cx.issue('mul', capacity, capacity, specific)
    cx.release(specific)
    carried = cx.select(supported, energy, 0.)
    cx.release(supported)
    amount, deposited = cx.temp(count, width), cx.temp(count, width)
    for slot in range(width):
        part = fraction.cols(slot)
        cx.issue('mul', part, part, inverse)
        cx.issue('mul', amount.cols(slot), part, capacity)
        cx.issue('mul', deposited.cols(slot), part, carried)
    for tile in (fraction, inverse, capacity, carried):
        cx.release(tile)
    for node in range(nodes):
        match = _vector(cx, 'equal', cx.temp(count, width), safe, node)
        for data, name in ((amount, 'grid_capacity'), (deposited, 'grid_heat')):
            contribution = cx.binary('mul', match, data)
            _vector(cx, 'sum_all', fields[name].rows(node, 1), contribution)
            cx.release(contribution)
        cx.release(match)
    cx.release(deposited)
    return safe, amount


def _faces(cx, shape, occupied):
    fields = cx.fields
    nodes = prod(shape)
    active = _expand(cx, occupied, 6)
    cx.issue('mul', active, active, fields['enabled'])
    for axis, size in enumerate(shape):
        stride = prod(shape[axis + 1:])
        if size > 1:
            for start in range(0, nodes, stride * size):
                for side in range(2):
                    interior = active.rows(start + (1 - side) * stride, stride * (size - 1)).cols(2 * axis + side)
                    cx.issue('fill', interior, interior, 0.)
    prescribed = cx.binary('mul', active, fields['fixed'])
    source = cx.binary('copy', fields['grid_temperature'])
    for face in range(6):
        cx.issue('copy_if', source, fields['fixed_temperature'].cols(face), prescribed.cols(face))
    pinned = _sum(cx, prescribed)
    cx.release(prescribed)
    area = cx.select(active, fields['area'], 0.)
    cx.release(active)
    exposed = _positive(cx, area)
    power = cx.select(exposed, fields['flux'], 0.)
    coefficient = cx.select(exposed, fields['convection'], 0.)
    cx.release(exposed)
    exchanging = _positive(cx, coefficient)
    cooling = cx.select(exchanging, fields['ambient'], 0.)
    cx.release(exchanging)
    temperature = _expand(cx, source, 6)
    cx.issue('sub', cooling, cooling, temperature)
    cx.release(temperature)
    cx.issue('mul', coefficient, coefficient, area)
    cx.issue('mul', cooling, coefficient, cooling)
    cx.issue('mul', power, area, power)
    for tile in (area, coefficient):
        cx.release(tile)
    for data, name in ((power, 'flux_heat'), (cooling, 'convection_heat')):
        total = _sum(cx, data)
        cx.issue('mul_rows', fields[name], total, fields['dt'])
        cx.release(total)
        cx.release(data)
    return pinned, source


def _conduct(cx, shape, source, occupied):
    internal = cx.fields['conduction_heat']
    cx.issue('fill', internal, internal, 0.)
    for axis, size in enumerate(shape):
        if size < 2:
            continue
        stride = prod(shape[axis + 1:])
        length = stride * (size - 1)
        scale = cx.binary('mul', cx.fields['dt'], cx.fields['conductance'].cols(axis))
        for start in range(0, prod(shape), stride * size):
            end = start + stride
            connected = cx.binary('mul', occupied.rows(start, length), occupied.rows(end, length))
            flow = cx.binary('sub', source.rows(end, length), source.rows(start, length))
            cx.issue('mul_rows', flow, flow, scale)
            cx.issue('mul', flow, flow, connected)
            left, right = internal.rows(start, length), internal.rows(end, length)
            cx.issue('add', left, left, flow)
            cx.issue('sub', right, right, flow)
            cx.release(flow)
            cx.release(connected)
        cx.release(scale)


def _settle(cx, pinned, source, inverse):
    fields = cx.fields
    internal, flux, convection, reaction, external, total, updated, final = (
        fields[name] for name in BINDING.writes[3:11])
    target = cx.binary('mul', fields['grid_capacity'], source)
    required = cx.binary('sub', target, fields['grid_heat'])
    thermostat = cx.binary('sub', required, internal)
    cx.issue('add', external, flux, convection)
    cx.issue('copy_if', external, thermostat, pinned)
    _vector(cx, 'sum_all', total, external)
    cx.issue('sub', thermostat, thermostat, flux)
    cx.issue('sub', thermostat, thermostat, convection)
    cx.issue('fill', reaction, reaction, 0.)
    cx.issue('copy_if', reaction, thermostat, pinned)
    change = cx.binary('add', internal, external)
    cx.issue('copy_if', change, required, pinned)
    cx.issue('add', updated, fields['grid_heat'], change)
    cx.issue('copy_if', updated, target, pinned)
    cx.issue('mul', final, updated, inverse)
    cx.issue('copy_if', final, source, pinned)
    for tile in (target, required, thermostat, source, pinned):
        cx.release(tile)
    return change


def emit(cx, shape):
    fields = cx.fields
    nodes = prod(shape)
    safe, amount = _deposit(cx, nodes)
    capacity = fields['grid_capacity']
    # a node capacity at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal
    # is inf
    occupied = _positive(cx, capacity, NODE_TINY)
    inverse = emit_recip_or(cx, capacity, occupied, 0., seed=_vector_recip, steps=0)
    cx.issue('mul', fields['grid_temperature'], fields['grid_heat'], inverse)
    pinned, source = _faces(cx, shape, occupied)
    _conduct(cx, shape, source, occupied)
    cx.release(occupied)
    change = _settle(cx, pinned, source, inverse)
    table = cx.temp(nodes + 1, 1)
    padding = table.rows(nodes, 1)
    cx.issue('fill', padding, padding, 0.)
    slots = fields['slot_heat']
    for data in (inverse, change):
        cx.issue('copy', table.rows(0, nodes), data)
        cx.ops.append(('gather', slots.ref(), table.ref(), safe.ref()))
        cx.instructions['GpSimd'] += cx.G
        cx.issue('mul', amount, amount, slots)
    cx.issue('copy', slots, amount)
    received, energy = fields['particle_heat'], fields['energy']
    cx.issue('sum_cols', received, slots)
    result = fields['particle_energy']
    cx.issue('copy', result, energy)
    magnitude = cx.binary('mask_bits', received, 0x7fffffff)
    updated = cx.binary('add', energy, received)
    cx.issue('copy_if', result, updated, magnitude)
    for tile in (inverse, change, safe, amount, table, magnitude, updated):
        cx.release(tile)


def execute_ops(tiles, ops):
    for instruction in ops:
        op, dest, source, arg = instruction
        dst, src = _conv._view(tiles, dest), _conv._view(tiles, source)
        if op == 'expand':
            nisa.tensor_copy(dst=dst, src=src.broadcast(3, arg), engine=nisa.vector_engine)
        elif op == 'equal':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=arg, engine=nisa.vector_engine)
        elif op == 'sum_all':
            nisa.tensor_reduce(dst=dst, data=src, axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        elif op == 'gather':
            index = _conv._view(tiles, arg)
            for group in range(dst.shape[1]):
                nisa.nc_n_gather(dst=dst[:, group, :, :], data=src[:, group, :, 0],
                                 indices=index[:, group, :, :].view(nl.uint32))
        else:
            _conv.execute_ops(tiles, (instruction,))


def build(m, G=1):
    count, width, nodes = m.nparticle, m.nneighbor, prod(m.grid_shape)
    if min(count, width, *m.grid_shape) < 1 or len(m.grid_shape) != 3:
        raise ValueError('expected positive physical dimensions')
    cx = _conv.Context(G)
    sizes = ([(count, 1)] * 4 + [(count, width)] * 3 + [(1, 3), (1, 1)] + [(nodes, 6)] * 7
             + [(nodes, 1)] * 8 + [(1, 1)] + [(nodes, 1)] * 2 + [(count, width)] + [(count, 1)] * 2)
    for name, size in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name == 'node_index' else nl.float32)
    emit(cx, m.grid_shape)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(sizes)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition')

    @nki.jit
    def kernel(mass, specific_heat, energy, valid, node_index, weight, neighbor_valid, conductance, dt,
               enabled, area, flux, convection, ambient, fixed, fixed_temperature):
        inputs = (mass, specific_heat, energy, valid, node_index, weight, neighbor_valid, conductance, dt,
                  enabled, area, flux, convection, ambient, fixed, fixed_temperature)
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, data in enumerate(inputs):
            nisa.dma_copy(dst=tiles[index], src=data)
        execute_ops(tiles, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name == 'node_index' else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], types)


def frame(mass, specific_heat, energy, valid, node_index, weight, neighbor_valid, grid_shape, conductance, dt,
          *, enabled=True, area=1, flux=0, convection=0, ambient=0, fixed=False, fixed_temperature=None):
    """Validate and pack raw fields. Empty physical axes use one disabled lane."""
    if any(data.dtype != np.float32 for data in (mass, specific_heat, energy, weight)):
        raise TypeError('expected float32 particles and weights')
    if mass.ndim != 2 or not (mass.shape == specific_heat.shape == energy.shape == valid.shape):
        raise ValueError('expected matching particle arrays')
    if weight.ndim != 3 or weight.shape[:2] != mass.shape or not (
            node_index.shape == weight.shape == neighbor_valid.shape):
        raise ValueError('expected matching slot arrays')
    if node_index.dtype.kind not in 'iu' or any(np.asarray(value).dtype != np.bool_
                                               for value in (valid, neighbor_valid, enabled, fixed)):
        raise TypeError('expected integer indices and boolean masks')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or min(shape) < 0:
        raise ValueError('expected three nonnegative grid dimensions')
    shape = tuple(map(int, shape))
    nodes = prod(shape)
    nenv, count, width = weight.shape
    participating = (valid & (mass > 0) & (specific_heat > 0))[..., None] & neighbor_valid & (weight > 0)
    keys = node_index[participating]
    if (keys < 0).any() or (keys >= nodes).any():
        raise IndexError('active slot outside grid')
    supported = participating.any(axis=2)
    if not np.isfinite(weight[participating]).all() or any(
            not np.isfinite(data[supported]).all() for data in (mass, specific_heat, energy)):
        raise ValueError('nonfinite participating particle data')
    dt = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    conductance = np.broadcast_to(np.asarray(conductance, np.float32), (3,))
    for data in (dt, conductance):
        if not np.isfinite(data).all() or (data < 0).any():
            raise ValueError('expected finite nonnegative dt and conductance')
    model = Grid(max(count, 1), max(width, 1), shape if nodes else (1, 1, 1))
    particles = (mass, specific_heat, energy, valid)
    neighbors = (node_index, weight, neighbor_valid)
    if not count:
        particles = tuple(np.zeros((nenv, 1), data.dtype) for data in particles)
    if not count or not width:
        neighbors = tuple(np.zeros((nenv, model.nparticle, model.nneighbor), data.dtype) for data in neighbors)
    faces = []
    for value in (enabled, area, flux, convection, ambient, fixed, fixed_temperature):
        data = np.broadcast_to(np.asarray(np.nan if value is None else value, np.float32), (nenv, nodes, 6))
        faces.append(data if nodes else np.zeros((nenv, 1, 6), np.float32))
    grid = (nenv, max(nodes, 1))
    sizes = [grid] * 8 + [(nenv,)] + [grid] * 2 + [neighbors[0].shape] + [particles[0].shape] * 2
    outputs = [np.empty(size, np.float32) for size in sizes]
    return model, ThermalData(nenv, np.float32, *particles, *neighbors, np.broadcast_to(conductance, (nenv, 3)),
                              dt, *faces, *outputs)


def _validate_faces(data, shape):
    exterior = np.zeros((*shape, 6), bool)
    for axis in range(3):
        faces = np.moveaxis(exterior, axis, 0)
        faces[0, ..., 2 * axis] = True
        faces[-1, ..., 2 * axis + 1] = True
    exterior = exterior.reshape(-1, 6)
    active = (data.grid_capacity > 0)[..., None] & exterior & data.enabled.astype(bool)
    prescribed = active & data.fixed.astype(bool)
    exposed = active & (data.area > 0)
    for value, mask in ((data.area, active), (data.flux, exposed), (data.convection, exposed),
                        (data.ambient, exposed & (data.convection > 0)), (data.fixed_temperature, prescribed)):
        if not np.isfinite(value[mask]).all():
            raise ValueError('missing or nonfinite active face data')
    if (data.area[active] < 0).any() or (data.convection[exposed] < 0).any():
        raise ValueError('expected nonnegative area and convection coefficient')
    if (prescribed & (data.fixed_temperature != data.grid_temperature_new[..., None])).any():
        raise ValueError('conflicting fixed temperatures at one node')


def run(mass, specific_heat, energy, valid, node_index, weight, neighbor_valid, grid_shape, conductance, dt,
        *, enabled=True, area=1, flux=0, convection=0, ambient=0, fixed=False, fixed_temperature=None):
    model, data = frame(mass, specific_heat, energy, valid, node_index, weight, neighbor_valid, grid_shape,
                        conductance, dt, enabled=enabled, area=area, flux=flux, convection=convection,
                        ambient=ambient, fixed=fixed, fixed_temperature=fixed_temperature)
    result = build(model).simulate(data)
    _validate_faces(result, model.grid_shape)
    nodes = prod(map(int, grid_shape))
    count, width = weight.shape[1:]
    outputs = []
    for name in BINDING.writes:
        value = getattr(result, name)
        if name == 'slot_heat':
            value = value[:, :count, :width]
        elif name.startswith('particle_'):
            value = value[:, :count]
        elif name != 'external_heat':
            value = value[:, :nodes]
        outputs.append(value)
    return ThermalBoundary(*outputs)
