"""Environment-local quadratic PIC with runtime addressing and node-owned scatter."""

from contextlib import contextmanager
from dataclasses import dataclass
from itertools import product
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.mpm.core.mpm_particle_advection import kernel as mpm_particle_advection
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('mpm_quadratic_transfer', ('position', 'mass', 'velocity', 'valid', 'dt'),
                  ('node_index', 'neighbor_valid', 'weight', 'weight_gradient', 'grid_mass', 'grid_momentum',
                   'grid_velocity', 'particle_velocity_new', 'particle_position'))


@dataclass(frozen=True)
class Grid:
    nparticle: int
    origin: tuple
    spacing: float | tuple
    grid_shape: tuple

    def axes(self):
        shape = np.asarray(self.grid_shape)
        origin = np.asarray(self.origin, dtype=np.float32)
        spacing = np.asarray(self.spacing, dtype=np.float32)
        if type(self.nparticle) is not int or self.nparticle < 0:
            raise ValueError('expected a nonnegative particle capacity')
        if shape.shape != (3,) or shape.dtype.kind not in 'iu' or min(shape) < 0:
            raise ValueError('expected three nonnegative node counts')
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError('expected finite xyz origin')
        if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or (spacing <= 0).any():
            raise ValueError('expected positive finite scalar or xyz spacing')
        return tuple((int(size), float(start), float(step)) for size, start, step in
                     zip(shape, origin, np.broadcast_to(spacing, (3,)), strict=True))


@contextmanager
def _scratch(cx):
    resident = set(range(len(cx.shapes))) - cx.free
    yield
    for slot in set(range(len(cx.shapes))) - cx.free - resident:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _special(cx, kind, dst, src, other=None):
    cx.ops.append((kind, dst.ref(), src.ref(), other.ref() if other else None))
    cx.instructions['Vector'] += 1
    return dst


def _expand(cx, value):
    return _special(cx, 'expand', cx.temp(value.shape[0], 27), value)


def _axis(cx, coord, offsets, step):
    op = cx.binary
    shifted = op('offset', coord, -.5)
    rounded = cx.temp(*coord.shape, dtype=nl.int32)
    cx.issue('copy', rounded, shifted)
    base = op('copy', rounded)
    cx.issue('sub', base, base, op('greater', base, shifted))
    nodes = op('add', _expand(cx, base), offsets)
    delta = op('sub', coord, op('offset', base, 1.))
    left = op('offset', op('neg', delta), .5)
    right = op('offset', delta, .5)
    middle = op('offset', op('neg', op('mul', delta, delta)), .75)
    basis = _expand(cx, middle)
    slope = _expand(cx, op('scale', delta, -2.))
    for mask, side, sign in ((op('lt', offsets, 1.), left, -1.), (op('ge', offsets, 2.), right, 1.)):
        cx.issue('copy_if', basis, _expand(cx, op('scale', op('mul', side, side), .5)), mask)
        cx.issue('copy_if', slope, _expand(cx, op('scale', side, sign)), mask)
    cx.issue('scale', slope, slope, 1. / step)
    return nodes, basis, slope


def _stencil(cx, axes, offsets, active):
    fields, op = cx.fields, cx.binary
    overlap = op('copy', active)
    coords = []
    for axis, (size, start, step) in enumerate(axes):
        position = cx.select(active, fields['position'].cols(axis), start)
        coord = op('scale', op('offset', position, -start), 1. / step)
        coords.append(coord)
        for comparison, limit in (('ge', -1.5), ('lt', size + .5)):
            cx.issue('mul', overlap, overlap, op(comparison, coord, limit))
    inside = _expand(cx, overlap)
    index = op('fill', inside, 0.)
    factors, slopes = [], []
    for coord, offset, (size, _, step) in zip(coords, offsets, axes, strict=True):
        nodes, basis, slope = _axis(cx, cx.select(overlap, coord, 0.), offset, step)
        for comparison, limit in (('ge', 0.), ('lt', float(size))):
            cx.issue('mul', inside, inside, op(comparison, nodes, limit))
        cx.issue('scale', index, index, float(size))
        cx.issue('add', index, index, nodes)
        factors.append(basis)
        slopes.append(slope)
    cx.issue('copy', fields['node_index'], cx.select(inside, index, -1.))
    cx.issue('copy', fields['neighbor_valid'], inside)
    cx.issue('mul', fields['weight'], op('mul', op('mul', factors[0], factors[1]), factors[2]), inside)
    for axis, slope in enumerate(slopes):
        grad = op('mul', op('mul', slope, factors[(axis + 1) % 3]), factors[(axis + 2) % 3])
        _special(cx, 'gradient', fields['weight_gradient'].cols(axis), op('mul', grad, inside))


def _scatter(cx, node_ids, active):
    fields = cx.fields
    mass, momentum = fields['grid_mass'], fields['grid_momentum']
    for tile in (mass, momentum):
        cx.issue('fill', tile, tile, 0.)
    with _scratch(cx):
        particle_mass = cx.select(active, fields['mass'], 1.)
        velocity = [cx.select(active, fields['velocity'].cols(axis), 0.) for axis in range(3)]
        for particle in range(particle_mass.shape[0]):
            for first in range(0, node_ids.shape[0], 128):
                length = min(128, node_ids.shape[0] - first)
                with _scratch(cx):
                    _deposit(cx, particle, particle_mass, velocity, node_ids.rows(first, length))


def _deposit(cx, particle, particle_mass, velocity, node_ids):
    fields, op = cx.fields, cx.binary
    length = node_ids.shape[0]
    mass = fields['grid_mass'].rows(node_ids.first, length)
    momentum = fields['grid_momentum'].rows(node_ids.first, length)
    index = fields['node_index'].rows(particle, 1)
    weight = fields['weight'].rows(particle, 1)
    match = _special(cx, 'match', cx.temp(length, 27), node_ids, index)
    cx.issue('mul_rows', match, match, weight)
    dense = cx.temp(length, 1)
    cx.issue('sum_cols', dense, match)
    positive = op('greater', dense, op('fill', dense, 0.))
    safe = cx.select(positive, dense, 1.)
    amount = op('mul_rows', safe, particle_mass.rows(particle, 1))
    cx.issue('add', mass, mass, cx.select(positive, amount, 0.))
    for axis, speed in enumerate(velocity):
        contribution = cx.select(positive, op('mul_rows', amount, speed.rows(particle, 1)), 0.)
        cx.issue('add', momentum.cols(axis), momentum.cols(axis), contribution)


def _grid_velocity(cx):
    mass = cx.fields['grid_mass']
    # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    loaded = cx.binary('greater', mass, cx.binary('fill', mass, NODE_TINY))
    inverse = emit_recip(cx, cx.select(loaded, mass, 1.), seed=lambda ctx, value: ctx.binary('recip_exact', value),
                         steps=0)
    for axis in range(3):
        speed = cx.binary('mul', cx.fields['grid_momentum'].cols(axis), inverse)
        cx.issue('copy', cx.fields['grid_velocity'].cols(axis), cx.select(loaded, speed, 0.))


def emit(cx, axes, constants):
    fields = cx.fields
    if not constants:
        for name in ('node_index', 'neighbor_valid', 'weight', 'weight_gradient', 'particle_velocity_new'):
            cx.issue('fill', fields[name], fields[name], -1 if name == 'node_index' else 0)
        cx.issue('copy', fields['particle_position'], fields['position'])
        return
    with _scratch(cx):
        mass = fields['mass']
        active = cx.binary('greater', mass, cx.binary('fill', mass, 0.))
        cx.issue('mul', active, active, cx.binary('copy', fields['valid']))
        with _scratch(cx):
            _stencil(cx, axes, constants[:3], active)
        _scatter(cx, constants[3], active)
        with _scratch(cx):
            _grid_velocity(cx)
        cx.fields = dict(fields, particle_valid=active, particle_velocity=fields['particle_velocity_new'],
                         velocity_new=fields['particle_velocity_new'], position_next=fields['particle_position'])
        try:
            mpm_grid_to_particle.emit(cx)
            mpm_particle_advection.emit(cx)
        finally:
            cx.fields = fields


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, source, other = instruction
        if kind == 'expand':
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=_conv._view(slots, source).broadcast(3, 27),
                             engine=nisa.vector_engine)
        elif kind == 'gradient':
            slot, _, _, axis, _ = dest
            nisa.tensor_copy(dst=slots[slot][:, :, :, axis::3], src=_conv._view(slots, source),
                             engine=nisa.vector_engine)
        elif kind == 'match':
            nodes = _conv._view(slots, source)
            indices = _conv._view(slots, other).broadcast(2, nodes.shape[2])
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=nodes.broadcast(3, 27), data2=indices,
                               op=nl.equal, engine=nisa.vector_engine)
        else:
            mpm_grid_to_particle.execute_ops(slots, (instruction,))


def _empty_particles(cx, nodes):
    if not nodes:
        raise ValueError('at least one particle or node is required for a physical output')
    step = cx.temp(1, 1)
    mass = cx.temp(nodes, 1)
    vector = cx.temp(nodes, 3)
    shapes = tuple(cx.shapes)
    cx.instructions.update(Vector=2, DMA=3)

    @nki.jit
    def empty(dt):
        results = []
        for slot in (mass.slot, vector.slot):
            zeros = nl.ndarray(shapes[slot], nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=zeros, value=0., engine=nisa.vector_engine)
            result = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=zeros)
            results.append(result)
        speed = nl.ndarray(shapes[vector.slot], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=speed, src=zeros)
        return results[0], results[1], speed

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, cx.G, cx.instructions, cx.slot_bytes,
                        empty, (shapes[step.slot],), input_names=('dt',), output_names=BINDING.writes[4:7])


def build(m, G=1):
    axes = m.axes()
    particles, nodes = m.nparticle, prod(axis[0] for axis in axes)
    cx = _conv.Context(G)
    if not particles:
        return _empty_particles(cx, nodes)
    tails = ((particles, 3), (particles, 1), (particles, 3), (particles, 1), (1, 1),
             (particles, 27), (particles, 27), (particles, 27), (particles, 81),
             (nodes, 1), (nodes, 3), (nodes, 3), (particles, 3), (particles, 3))
    for name, tail in zip(BINDING.reads + BINDING.writes, tails, strict=True):
        if not tail[0]:
            continue
        dtype = nl.int32 if name in ('valid', 'node_index', 'neighbor_valid') else nl.float32
        cx.fields[name] = cx.temp(*tail, dtype=dtype)
    offsets = np.array(list(product(range(3), repeat=3)), dtype=np.float32).T
    constants = [cx.temp(particles, 27) for _ in range(3)] + [cx.temp(nodes, 1, nl.int32)] if nodes else []
    values = (*offsets, np.arange(nodes, dtype=np.int32)[:, None]) if nodes else ()
    tables = tuple((tile.slot, np.broadcast_to(value, cx.shapes[tile.slot]).copy())
                   for tile, value in zip(constants, values, strict=True))
    emit(cx, axes, constants)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    names = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in names)
    cx.instructions['DMA'] += len(cx.fields) + len(tables)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(position, mass, velocity, valid, dt):
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate((position, mass, velocity, valid, dt)):
            nisa.dma_copy(dst=slots[num], src=source)
        for slot, value in tables:
            nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(value))
        execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:5], (np.float32, np.float32, np.float32, np.int32, np.float32),
                        output_names=names)
