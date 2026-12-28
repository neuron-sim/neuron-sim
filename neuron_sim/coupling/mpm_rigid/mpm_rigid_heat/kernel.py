"""Dense, node-owned quadratic heat transfer for the standalone MPM arrays."""

from dataclasses import dataclass
from dataclasses import field as dataclass_field
from itertools import product
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'mpm_rigid_heat',
    ('position', 'mass', 'material_id', 'specific_heat', 'temperature', 'valid', 'dt', 'xpos', 'xquat',
     'body_capacity', 'body_temperature', 'body_id', 'local_point', 'conductance', 'enabled', 'fixed', 'grid_valid'),
    ('grid_capacity', 'grid_heat', 'grid_temperature', 'boundary_heat', 'grid_heat_new', 'grid_temperature_new',
     'particle_heat', 'particle_temperature', 'body_heat', 'body_temperature', 'bad'),
)
HeatData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


@dataclass(frozen=True)
class Grid:
    """Static extents; grid_valid clips support before occupied-node boundary filtering."""

    nparticle: int
    nmaterial: int
    nbody: int
    nsample: int
    grid_shape: tuple
    origin: tuple = (0., 0., 0.)
    spacing: float | tuple = 1.
    _cache: dict = dataclass_field(default_factory=dict, init=False, repr=False, compare=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]

    def axes(self):
        shape = np.asarray(self.grid_shape)
        origin = np.asarray(self.origin, np.float32)
        spacing = np.asarray(self.spacing, np.float32)
        if (shape.shape != (3,) or shape.dtype.kind not in 'iu' or min(shape) < 1
                or origin.shape != (3,) or not np.isfinite(origin).all() or spacing.shape not in ((), (3,))
                or not np.isfinite(spacing).all() or (spacing <= 0).any()):
            raise ValueError('expected a nonempty Cartesian grid with finite origin and positive spacing')
        return tuple(zip(map(int, shape), map(float, origin), map(float, np.broadcast_to(spacing, 3)), strict=True))


def _extra(cx, op, source, shape, value=None):
    result = cx.temp(*shape)
    cx.ops.append((op, result.ref(), source.ref(), value))
    cx.instructions['Scalar' if op == 'finite' else 'Vector'] += 1
    return result


def _expand(cx, source, shape):
    return _extra(cx, 'expand', source, shape)


def _sum_rows(cx, source):
    result = cx.binary('fill', source.rows(0, 1), 0.)
    for index in range(source.shape[0]):
        cx.issue('add', result, result, source.rows(index, 1))
    return result


def _sum_cols(cx, source):
    result = cx.temp(source.shape[0], 1)
    cx.issue('sum_cols', result, source)
    return result


def _positive(cx, value, floor=0.):
    return cx.binary('greater', value, cx.binary('fill', value, floor))


def _matches(cx, ids, count):
    return [_extra(cx, 'match', ids, ids.shape, index) for index in range(count)]


def _lookup(cx, masks, table):
    shape = masks[0].shape[0], table.shape[1]
    result = cx.temp(*shape)
    cx.issue('fill', result, result, 0.)
    for index, mask in enumerate(masks):
        source = _expand(cx, table.rows(index, 1), shape)
        predicate = _expand(cx, mask, shape)
        cx.issue('copy_if', result, source, predicate)
        cx.release(source)
        cx.release(predicate)
    return result


def _validate(cx, ok, mask, *fields):
    for field in fields:
        finite = _extra(cx, 'finite', field, field.shape)
        predicate = _expand(cx, mask, field.shape)
        checked = cx.select(predicate, finite, 1.)
        passed = _extra(cx, 'all', checked, (1, 1))
        cx.issue('mul', ok, ok, passed)
        for tile in (finite, checked, passed, predicate):
            cx.release(tile)


def _require(cx, ok, mask, condition):
    passed = _extra(cx, 'all', cx.select(mask, condition, 1.), (1, 1))
    cx.issue('mul', ok, ok, passed)


def _basis(cx, coord, node):
    distance = cx.binary('offset', coord, -float(node))
    radius = cx.binary('abs', distance)
    inner = cx.binary('mul', distance)
    cx.issue('scale', inner, inner, -1.)
    cx.issue('offset', inner, inner, .75)
    outer = cx.binary('offset', radius, -1.5)
    cx.issue('mul', outer, outer)
    cx.issue('scale', outer, outer, .5)
    center = cx.binary('lt', radius, .5)
    cx.issue('copy_if', outer, inner, center)
    inside = cx.binary('lt', radius, 1.5)
    result = cx.select(inside, outer, 0.)
    for tile in (distance, radius, inner, outer, center, inside):
        cx.release(tile)
    return result


def _weights(cx, axes, position, active, nodes):
    basis = []
    for axis, (count, origin, spacing) in enumerate(axes):
        coord = cx.select(active, position.cols(axis), origin)
        cx.issue('offset', coord, coord, -origin)
        cx.issue('scale', coord, coord, 1. / spacing)
        basis.append([_basis(cx, coord, node) for node in range(count)])
        cx.release(coord)
    weights = cx.temp(position.shape[0], prod(map(len, basis)))
    for node, (first, second, third) in enumerate(product(*basis)):
        column = weights.cols(node)
        cx.issue('mul', column, first, second)
        cx.issue('mul', column, column, third)
        cx.issue('mul', column, column, active)
    for axis in basis:
        for tile in axis:
            cx.release(tile)
    cx.issue('mul_rows', weights, weights, nodes)
    total = _sum_cols(cx, weights)
    inverse = emit_recip_or(cx, total, _positive(cx, total), 0.)
    scale = _expand(cx, inverse, weights.shape)
    cx.issue('mul', weights, weights, scale)
    cx.release(scale)
    return weights


def _scatter(cx, axes, fields, ok):
    material = fields['material_id']
    table = fields['specific_heat']
    valid = cx.binary('copy', fields['valid'])
    _require(cx, ok, valid, cx.binary('ge', material, 0))
    _require(cx, ok, valid, cx.binary('lt', material, table.shape[0]))
    specific = _lookup(cx, _matches(cx, material, table.shape[0]), table)
    mass = fields['mass']
    _validate(cx, ok, valid, mass, specific)
    active = cx.binary('mul', valid, _positive(cx, mass))
    cx.issue('mul', active, active, _positive(cx, specific))
    _validate(cx, ok, active, fields['position'], fields['temperature'])
    capacity = cx.binary('mul', cx.select(active, mass, 0.), cx.select(active, specific, 0.))
    temperature = cx.select(active, fields['temperature'], 0.)
    weights = _weights(cx, axes, fields['position'], active, cx.binary('copy', fields['grid_valid']))
    amount = _expand(cx, capacity, weights.shape)
    cx.issue('mul', amount, amount, weights)
    grid_capacity = _sum_rows(cx, amount)
    temperatures = _expand(cx, temperature, weights.shape)
    cx.issue('mul', amount, amount, temperatures)
    heat = _sum_rows(cx, amount)
    cx.release(amount)
    cx.release(temperatures)
    return weights, capacity, grid_capacity, heat


def _exchange(cx, axes, fields, ok, occupied, initial):
    ids = fields['body_id']
    count = fields['body_temperature'].shape[0]
    masks = _matches(cx, ids, count)
    enabled = cx.binary('copy', fields['enabled'])
    conductance = fields['conductance']
    _validate(cx, ok, enabled, conductance)
    for test in (cx.binary('ge', ids, 0), cx.binary('lt', ids, count), cx.binary('ge', conductance, 0.)):
        _require(cx, ok, enabled, test)
    live = cx.binary('mul', enabled, _positive(cx, conductance))
    position, quat, temperature, capacity, fixed = (
        _lookup(cx, masks, fields[name]) for name in ('xpos', 'xquat', 'body_temperature', 'body_capacity', 'fixed'))
    free = cx.binary('mul', live, cx.binary('lt', fixed, .5))
    _validate(cx, ok, free, capacity)
    _require(cx, ok, free, _positive(cx, capacity))
    _require(cx, ok, live, _positive(cx, _sum_cols(cx, cx.binary('mul', quat))))
    matrix = _math.emit_quat_to_mat(cx, quat)
    rotated = _math.emit_mat_vec(cx, matrix, fields['local_point'])
    point = cx.binary('add', position, rotated)
    _validate(cx, ok, live, point, temperature)
    weights = _weights(cx, axes, point, live, occupied)
    rate = cx.binary('mul_rows', cx.select(live, conductance, 0.), fields['dt'])
    flow = _expand(cx, cx.select(live, temperature, 0.), weights.shape)
    grid = _expand(cx, initial, weights.shape)
    cx.issue('sub', flow, flow, grid)
    cx.release(grid)
    rates = _expand(cx, rate, weights.shape)
    cx.issue('mul', weights, weights, rates)
    cx.issue('mul', flow, flow, weights)
    cx.release(rates)
    cx.release(weights)
    change = _sum_rows(cx, flow)
    outflow = _sum_cols(cx, flow)
    cx.release(flow)
    reaction = cx.temp(count, 1)
    for index, mask in enumerate(masks):
        total = _sum_rows(cx, cx.select(mask, outflow, 0.))
        target = reaction.rows(index, 1)
        cx.issue('fill', target, target, 0.)
        cx.issue('sub', target, target, total)
    return change, reaction


def _gather(cx, weights, delta):
    weighted = cx.binary('mul_rows', weights, delta)
    increment = _sum_cols(cx, weighted)
    cx.release(weighted)
    return increment


def emit(cx, model, axes):
    fields = cx.fields
    step = fields['dt']
    ok = cx.binary('ge', step, 0.)
    always = cx.binary('fill', step, 1.)
    _validate(cx, ok, always, step)
    weights, capacity, grid_capacity, heat = _scatter(cx, axes, fields, ok)
    # a node capacity at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal
    # is inf
    occupied = _positive(cx, grid_capacity, NODE_TINY)
    inverse = emit_recip_or(cx, grid_capacity, occupied, 0.)
    initial = cx.binary('mul', heat, inverse)
    change, reaction = _exchange(cx, axes, fields, ok, occupied, initial)
    delta = cx.binary('mul', change, inverse)
    increment = _gather(cx, weights, delta)
    moving = _positive(cx, cx.binary('abs', increment))
    received = cx.select(moving, cx.binary('mul', capacity, increment), 0.)
    updated = cx.binary('add', fields['temperature'], increment)
    dynamic = cx.binary('mul', cx.binary('lt', fields['fixed'], 1), _positive(cx, cx.binary('abs', reaction)))
    cx.issue('mul_rows', dynamic, dynamic, ok)
    body_delta = cx.binary('mul', reaction, emit_recip_or(cx, fields['body_capacity'], dynamic, 0.))
    old_body = fields['body_temperature']
    updated_body = cx.binary('add', old_body, body_delta)
    grid = grid_capacity, heat, initial, change, cx.binary('add', heat, change), cx.binary('add', initial, delta)
    _validate(cx, ok, always, *grid, received, reaction)
    _validate(cx, ok, moving, updated)
    _validate(cx, ok, dynamic, updated_body)
    outputs = []
    for field in (*grid, received, updated, reaction, updated_body):
        mask = _expand(cx, ok, field.shape)
        if field is updated or field is updated_body:
            cx.issue('mul', mask, mask, moving if field is updated else dynamic)
            outputs.append(cx.select(mask, field, fields['temperature'] if field is updated else old_body))
        else:
            outputs.append(cx.select(mask, field, 0.))
        cx.release(mask)
    bad = cx.temp(1, 1, nl.int32)
    cx.issue('lt', bad, ok, .5)
    fields.update(zip(BINDING.writes, (*outputs, bad), strict=True))


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, left, value = instruction
        dst = _conv._view(slots, dest)
        source = _conv._view(slots, left)
        if op == 'expand':
            if source.shape[2] != dst.shape[2]:
                source = source.broadcast(2, dst.shape[2])
            if source.shape[3] != dst.shape[3]:
                source = source.broadcast(3, dst.shape[3])
            nisa.tensor_copy(dst=dst, src=source, engine=nisa.vector_engine)
        elif op == 'match':
            nisa.tensor_scalar(dst=dst, data=source, op0=nl.equal, operand0=value, engine=nisa.vector_engine)
        elif op == 'finite':
            nisa.activation(dst=dst, data=source, op=nl.is_finite)
        elif op == 'all':
            nisa.tensor_reduce(dst=dst, data=source, axis=(2, 3), op=nl.minimum, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m, G=1):
    axes = m.axes()
    particles, materials, bodies, samples = m.nparticle, m.nmaterial, m.nbody, m.nsample
    if min(particles, materials, bodies, samples) < 1:
        raise ValueError('use masked slots for empty populations')
    rows = (particles, particles, particles, materials, particles, particles, 1, bodies, bodies, bodies, bodies,
            samples, samples, samples, samples, bodies, 1)
    widths = (3, 1, 1, 1, 1, 1, 1, 3, 4, 1, 1, 1, 3, 1, 1, 1, prod(axis[0] for axis in axes))
    cx = _conv.Context(G)
    for name, count, width in zip(BINDING.reads, rows, widths, strict=True):
        integer = name in ('material_id', 'valid', 'body_id', 'enabled', 'fixed', 'grid_valid')
        cx.fields[name] = cx.temp(count, width, nl.int32 if integer else nl.float32)
    inputs = tuple(cx.shapes)
    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in cx.dtypes)
    emit(cx, m, axes)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(position, mass, material_id, specific_heat, temperature, valid, dt, xpos, xquat, body_capacity,
               body_temperature, body_id, local_point, conductance, enabled, fixed, grid_valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        args = (position, mass, material_id, specific_heat, temperature, valid, dt, xpos, xquat, body_capacity,
                body_temperature, body_id, local_point, conductance, enabled, fixed, grid_valid)
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, inputs, types)
