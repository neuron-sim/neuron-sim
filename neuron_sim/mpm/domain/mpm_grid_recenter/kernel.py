"""Moving quadratic APIC window, with particle rows and node columns."""

from collections import namedtuple
from dataclasses import dataclass
from itertools import product
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('mpm_grid_recenter', ('position', 'mass', 'velocity', 'affine', 'valid', 'previous'), (
    'occupied', 'node_min', 'node_max', 'origin_min', 'origin_max', 'origin_cell', 'shift', 'origin',
    'node_index', 'neighbor_valid', 'weight', 'grid_mass', 'grid_momentum', 'grid_velocity',
    'particle_velocity_new', 'affine_new', 'failure'))
GridData = make_data_class(BINDING.reads + BINDING.writes)
RecenteredGrid = namedtuple('RecenteredGrid', BINDING.writes[:14] + ('particle_position', 'history', 'affine')
                           + BINDING.writes[14:16])


@dataclass(frozen=True)
class Grid:
    nparticle: int
    origin: tuple
    spacing: tuple
    grid_shape: tuple

    @property
    def nodes(self):
        return max(1, prod(self.grid_shape))


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op in ('rows_sub', 'cols_mul', 'cols_add', 'cols_sub'):
            source = _conv._view(slots, left)
            axis = 2 if op == 'rows_sub' else 3
            other = _conv._view(slots, right).broadcast(axis, source.shape[axis])
            func = nl.multiply if op == 'cols_mul' else (nl.add if op == 'cols_add' else nl.subtract)
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=source, data2=other, op=func,
                               engine=nisa.vector_engine)
        elif op in ('minimum', 'maximum'):
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, left), axis=(2, 3),
                               op=nl.min if op == 'minimum' else nl.max, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _vector(cx, op, source, other=None):
    result = cx.temp(*(source.shape if other is not None else (1, 1)))
    cx.ops.append((op, result.ref(), source.ref(), None if other is None else other.ref()))
    cx.instructions['Vector'] += 1
    return result


def _window(cx, model, active):
    fields = cx.fields
    occupied = _vector(cx, 'maximum', active)
    bounds = [cx.temp(1, 3) for _ in range(7)]
    failure = cx.temp(1, 6)
    local, delta = [], []
    for axis, (start, step, size) in enumerate(zip(model.origin, model.spacing, model.grid_shape, strict=True)):
        previous = fields['previous'].cols(axis)
        coord = cx.select(active, fields['position'].cols(axis), start)
        cx.issue('offset', coord, coord, -start)
        cx.issue('scale', coord, coord, 1. / step)
        magnitude = cx.binary('abs', coord)
        in_range = cx.binary('le', magnitude, 2.**22)
        safe = _vector(cx, 'minimum', in_range)
        cx.issue('lt', failure.cols(3 + axis), safe, 1.)
        _release(cx, magnitude, in_range, safe)
        rounded = cx.temp(*coord.shape, nl.int32)
        cx.issue('copy', rounded, coord)
        center = cx.binary('copy', rounded)
        residual = cx.binary('sub', coord, center)
        tie = cx.binary('ge', residual, .5)
        cx.issue('add', center, center, tie)
        delta.append(cx.binary('sub', coord, center))
        _release(cx, rounded, coord, residual, tie)
        extrema = []
        for op, sign in (('minimum', -1.), ('maximum', 1.)):
            masked = cx.select(active, center, -sign * 2.**30)
            edge = _vector(cx, op, masked)
            cx.issue('offset', edge, edge, sign)
            extrema.append(cx.select(occupied, edge, 0. if sign < 0 else -1.))
            _release(cx, masked, edge)
        low, high = extrema
        left = cx.binary('offset', high, float(1 - size))
        lower = cx.select(occupied, left, previous)
        upper = cx.select(occupied, low, previous)
        cx.issue('greater', failure.cols(axis), lower, upper)
        below = cx.binary('greater', lower, previous)
        above = cx.binary('greater', previous, upper)
        clipped = cx.select(below, lower, previous)
        current = cx.select(above, upper, clipped)
        shift = cx.binary('sub', current, previous)
        physical = cx.binary('scale', current, step)
        cx.issue('offset', physical, physical, start)
        local.append(_vector(cx, 'rows_sub', center, current))
        for dst, value in zip(bounds, (low, high, lower, upper, current, shift, physical), strict=True):
            cx.issue('copy', dst.cols(axis), value)
            cx.release(value)
        _release(cx, left, below, above, clipped, center)
    return (occupied, *bounds), failure, local, delta


def _basis(cx, offset, delta):
    result = cx.binary('fill', offset, 0.)
    for side in (-1, 0, 1):
        difference = cx.binary('offset', offset, -float(side))
        magnitude = cx.binary('abs', difference)
        match = cx.binary('le', magnitude, 0.)
        if side:
            value = cx.binary('offset', delta, .5 * side)
            cx.issue('mul', value, value, value)
            cx.issue('scale', value, value, .5)
        else:
            value = cx.binary('mul', delta, delta)
            cx.issue('scale', value, value, -1.)
            cx.issue('offset', value, value, .75)
        term = _vector(cx, 'cols_mul', match, value)
        cx.issue('add', result, result, term)
        _release(cx, difference, magnitude, match, value, term)
    return result


def _stencil(cx, model, constants, active, local, delta):
    nodes = model.nodes
    coords, flat = constants[:3], constants[3]
    center = cx.binary('copy', local[0])
    for axis in (1, 2):
        cx.issue('scale', center, center, float(model.grid_shape[axis]))
        cx.issue('add', center, center, local[axis])
    index = _vector(cx, 'cols_add', flat, center)
    ones = cx.binary('fill', flat, 1.)
    valid = _vector(cx, 'cols_mul', ones, active)
    indices = cx.select(valid, index, -1.)
    _release(cx, center, index, ones)
    weights = cx.binary('fill', coords[0], 1.)
    relative = []
    for axis in range(3):
        offsets = cx.binary('copy', coords[axis])
        grid = _vector(cx, 'cols_sub', coords[axis].cols(0, nodes), local[axis])
        cx.issue('copy', offsets.cols(0, nodes), grid)
        relative.append(_vector(cx, 'cols_sub', grid, delta[axis]))
        basis = _basis(cx, offsets, delta[axis])
        cx.issue('mul', weights, weights, basis)
        _release(cx, grid, offsets, basis, local[axis], delta[axis])
    masked = _vector(cx, 'cols_mul', weights, active)
    cx.release(weights)
    slots = cx.binary('copy', masked.cols(nodes, 27))
    return (indices, valid, slots), masked, relative


def _sum_rows(cx, matrix):
    total = cx.binary('copy', matrix.rows(0, 1))
    for row in range(1, matrix.shape[0]):
        cx.issue('add', total, total, matrix.rows(row, 1))
    return total


def _transfer(cx, model, active, weight, relative):
    fields = cx.fields
    mass = cx.select(active, fields['mass'], 0.)
    weighted = _vector(cx, 'cols_mul', weight, mass)
    zero = cx.binary('fill', weight, 0.)
    support = cx.binary('greater', weight, zero)
    amount = cx.select(support, weighted, 0.)
    _release(cx, weighted, zero)
    grid_mass = _sum_rows(cx, amount)
    # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    tiny = cx.binary('fill', grid_mass, NODE_TINY)
    nonempty = cx.binary('greater', grid_mass, tiny)
    cx.release(tiny)
    inverse = emit_recip_or(cx, grid_mass, nonempty, 0.)
    momentum, velocity = (cx.temp(3, model.nodes) for _ in range(2))
    recovered, fitted = cx.temp(model.nparticle, 3), cx.temp(model.nparticle, 9)
    distance = [cx.binary('scale', rel, step) for rel, step in zip(relative, model.spacing, strict=True)]
    slope = [cx.binary('scale', rel, 4. / step) for rel, step in zip(relative, model.spacing, strict=True)]
    for component in range(3):
        old = fields['velocity'].cols(component)
        speed = cx.binary('fill', amount, 0.)
        for axis in range(3):
            coefficient = fields['affine'].cols(3 * component + axis)
            term = _vector(cx, 'cols_mul', distance[axis], coefficient)
            cx.issue('add', speed, speed, term)
            cx.release(term)
        full = _vector(cx, 'cols_add', speed, old)
        safe = cx.select(support, full, 0.)
        cx.issue('mul', safe, safe, amount)
        total = _sum_rows(cx, safe)
        cx.issue('copy', momentum.rows(component, 1), total)
        node_speed = velocity.rows(component, 1)
        cx.issue('mul', node_speed, total, inverse)
        raw_sample = cx.binary('mul_rows', weight, node_speed)
        sampled = cx.select(support, raw_sample, 0.)
        cx.release(raw_sample)
        cx.issue('copy', recovered.cols(component), old)
        average = cx.temp(model.nparticle, 1)
        cx.issue('sum_cols', average, sampled)
        cx.issue('copy_if', recovered.cols(component), average, active)
        for axis in range(3):
            column = 3 * component + axis
            product = cx.binary('mul', sampled, slope[axis])
            cx.issue('sum_cols', average, product)
            cx.issue('copy', fitted.cols(column), fields['affine'].cols(column))
            cx.issue('copy_if', fitted.cols(column), average, active)
            cx.release(product)
        _release(cx, speed, full, safe, total, sampled, average)
    _release(cx, amount, mass, inverse, nonempty, support, *distance, *slope)
    return grid_mass, momentum, velocity, recovered, fitted


def emit(cx, model, constants):
    mass = cx.fields['mass']
    zero = cx.binary('fill', mass, 0.)
    active = cx.binary('greater', mass, zero)
    cx.issue('mul', active, active, cx.fields['valid'])
    window, failure, local, delta = _window(cx, model, active)
    stencil, weights, relative = _stencil(cx, model, constants, active, local, delta)
    transfer = _transfer(cx, model, active, weights.cols(0, model.nodes), relative)
    _release(cx, zero, active, weights, *relative)
    return (*window, *stencil, *transfer, failure)


def build(m, G=1):
    cx = _conv.Context(G)
    for name, width in zip(BINDING.reads, (3, 1, 3, 9, 1, 3), strict=True):
        cx.fields[name] = cx.temp(1 if name == 'previous' else m.nparticle, width)
    if 4 * G * m.nparticle * (m.nodes + 27) > _conv.CAPACITY:
        raise _conv.CapacityError('particle/node tile exceeds partition capacity')
    coords = list(product(*(range(size) for size in m.grid_shape))) if prod(m.grid_shape) else [(0, 0, 0)]
    offsets = list(product((-1, 0, 1), repeat=3))
    flat = [(dx * m.grid_shape[1] + dy) * m.grid_shape[2] + dz for dx, dy, dz in offsets]
    constants, loads = [], []
    for values in (*zip(*(coords + offsets), strict=True), flat):
        tile = cx.temp(m.nparticle, len(values))
        constants.append(tile)
        loads.append((tile.slot, np.broadcast_to(np.asarray(values, np.float32), cx.shapes[tile.slot]).copy()))
    results = tuple(tile.slot for tile in emit(cx, m, constants))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(loads) + len(results)

    @nki.jit
    def kernel(position, mass, velocity, affine, valid, previous):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((position, mass, velocity, affine, valid, previous)):
            nisa.dma_copy(dst=slots[index], src=source)
        for index, values in loads:
            nisa.dma_copy(dst=slots[index], src=_conv.shared_constant(values))
        _execute(slots, ops)
        outputs = []
        for index in results:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:inputs])


def prepare(position, mass, velocity, affine, valid, origin, spacing, grid_shape, history, origin_cell=None):
    if any(field.dtype != np.float32 for field in (position, mass, velocity, affine)):
        raise TypeError('expected float32 particle fields')
    if mass.ndim != 2 or valid.shape != mass.shape or valid.dtype != np.bool_:
        raise ValueError('expected mass and boolean valid on (env, particle)')
    if position.shape != (*mass.shape, 3) or velocity.shape != position.shape or affine.shape != (*position.shape, 3):
        raise ValueError('inconsistent particle vector or matrix shape')
    if any(field.shape[:2] != mass.shape for field in history.values()):
        raise ValueError('history must start with (env, particle)')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or (shape < 0).any():
        raise ValueError('expected three nonnegative node counts')
    shape = tuple(map(int, shape))
    if max(*shape, prod(shape)) > np.iinfo(np.int32).max:
        raise ValueError('grid exceeds int32 indexing')
    anchor = np.asarray(origin, np.float32)
    step = np.asarray(spacing, np.float32)
    if anchor.shape != (3,) or not np.isfinite(anchor).all():
        raise ValueError('expected finite xyz origin')
    if step.shape not in ((), (3,)) or not np.isfinite(step).all() or (step <= 0).any():
        raise ValueError('expected positive finite scalar or xyz spacing')
    nenv, particles = mass.shape
    previous = np.zeros((nenv, 3), np.int64) if origin_cell is None else np.asarray(origin_cell)
    if previous.shape != (nenv, 3) or previous.dtype.kind not in 'iu' or previous.dtype == np.uint64:
        raise ValueError('expected integer origin_cell on (env, 3)')
    if (previous < -2**22).any() or (previous > 2**22).any():
        raise ValueError('origin_cell outside supported lattice range')
    if not particles:
        mass = np.zeros((nenv, 1), np.float32)
        position = velocity = np.zeros((nenv, 1, 3), np.float32)
        affine = np.zeros((nenv, 1, 3, 3), np.float32)
        valid = np.zeros((nenv, 1), bool)
    model = Grid(mass.shape[1], tuple(map(float, anchor)), tuple(map(float, np.broadcast_to(step, (3,)))), shape)
    nodes = model.nodes
    outputs = [(nenv,), *((nenv, 3),) * 7, *((*mass.shape, 27),) * 3, (nenv, nodes),
               (nenv, 3, nodes), (nenv, 3, nodes), position.shape, affine.shape, (nenv, 6)]
    buffers = [np.empty(size, np.float32) for size in outputs]
    return model, GridData(nenv, np.float32, position, mass, velocity, affine, valid, previous, *buffers)


def finish(model, data, history, particles):
    """Commit only a successful batch; convert physical fields to the reference layout."""
    if data.failure[:, 3:].any():
        raise ValueError('active positions outside supported lattice range')
    if data.failure[:, :3].any():
        env, axis = next((env, axis) for env, flags in enumerate(data.failure) for axis in range(3) if flags[axis])
        need = int(data.node_max[env, axis]) - int(data.node_min[env, axis]) + 1
        raise ValueError(f'insufficient grid capacity: environment {env}, axis {axis} needs {need} nodes')
    cells = [getattr(data, name).astype(np.int64) for name in BINDING.writes[1:7]]
    count = prod(model.grid_shape)
    return RecenteredGrid(data.occupied.astype(bool), *cells, data.origin,
                          data.node_index[:, :particles].astype(np.int32),
                          data.neighbor_valid[:, :particles].astype(bool), data.weight[:, :particles],
                          data.grid_mass[:, :count], data.grid_momentum[:, :, :count].swapaxes(1, 2),
                          data.grid_velocity[:, :, :count].swapaxes(1, 2),
                          data.position[:, :particles].copy(), {key: value.copy() for key, value in history.items()},
                          data.affine[:, :particles].copy(), data.particle_velocity_new[:, :particles],
                          data.affine_new[:, :particles])


def run(position, mass, velocity, affine, valid, origin, spacing, grid_shape, history, origin_cell=None):
    """Simulate one float32 frame; lattice coordinates and prior cells must fit ±2**22."""
    model, state = prepare(position, mass, velocity, affine, valid, origin, spacing, grid_shape, history, origin_cell)
    return finish(model, build(model).simulate(state), history, mass.shape[1])
