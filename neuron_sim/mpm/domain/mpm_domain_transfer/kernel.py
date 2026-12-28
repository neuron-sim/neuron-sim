"""Finite-grid quadratic PIC, following the reference's standalone array interface."""

from collections import namedtuple
from dataclasses import dataclass
from itertools import product
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.mpm.core import mpm_particle_to_grid
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('mpm_domain_transfer', ('position', 'mass', 'velocity', 'valid', 'dt'),
                  ('node_index', 'neighbor_valid', 'weight_sum', 'weight', 'status', 'updated',
                   'grid_mass', 'grid_momentum', 'grid_velocity', 'particle_velocity_new', 'particle_position'))
Transfer = namedtuple('Transfer', BINDING.writes)
ParticleData = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class Grid:
    nparticle: int
    origin: tuple
    spacing: float | tuple
    grid_shape: tuple


def _axis(cx, coord, count, stride):
    shifted = cx.binary('offset', coord, -.5)
    integer = cx.temp(*coord.shape, nl.int32)
    cx.issue('copy', integer, shifted)
    base = cx.binary('copy', integer)
    correction = cx.binary('greater', base, shifted)
    cx.issue('sub', base, base, correction)
    cx.release(integer)
    cx.release(correction)
    cx.release(shifted)
    center = cx.binary('offset', base, 1.)
    delta = cx.binary('sub', coord, center)
    cx.release(center)
    terms = []
    for offset in range(3):
        node = cx.binary('offset', base, float(offset))
        inside = cx.binary('ge', node, 0.)
        upper = cx.binary('lt', node, float(count))
        cx.issue('mul', inside, inside, upper)
        cx.release(upper)
        cx.issue('scale', node, node, float(stride))
        if offset == 1:
            basis = cx.binary('mul', delta)
            cx.issue('scale', basis, basis, -1.)
            cx.issue('offset', basis, basis, .75)
        else:
            basis = cx.binary('offset', delta, -.5 if offset == 0 else .5)
            cx.issue('mul', basis, basis)
            cx.issue('scale', basis, basis, .5)
        terms.append((node, inside, basis))
    cx.release(delta)
    cx.release(base)
    return terms


def _stencil(cx, model, active):
    fields = cx.fields
    shape = model.grid_shape
    overlap = cx.binary('copy', active)
    coords = []
    for axis, step in enumerate(np.broadcast_to(np.float32(model.spacing), (3,))):
        start = float(np.float32(model.origin[axis]))
        coord = cx.select(active, fields['position'].cols(axis), start)
        cx.issue('offset', coord, coord, -start)
        cx.issue('scale', coord, coord, float(1. / float(step)))
        for op, limit in [('ge', -1.5), ('lt', float(shape[axis]) + .5)]:
            mask = cx.binary(op, coord, limit)
            cx.issue('mul', overlap, overlap, mask)
            cx.release(mask)
        coords.append(coord)

    weight = fields['weight']
    flat, inside = (cx.temp(*weight.shape) for _ in range(2))
    for axis, coord in enumerate(coords):
        safe = cx.select(overlap, coord, 0.)
        terms = _axis(cx, safe, shape[axis], prod(shape[axis + 1:]))
        cx.release(safe)
        cx.release(coord)
        if axis == 0:
            for _, mask, _ in terms:
                cx.issue('mul', mask, mask, overlap)
        for slot, offsets in enumerate(product(range(3), repeat=3)):
            for dst, src, op in zip((flat, inside, weight), terms[offsets[axis]], ('add', 'mul', 'mul'), strict=True):
                column = dst.cols(slot)
                if axis:
                    cx.issue(op, column, column, src)
                else:
                    cx.issue('copy', column, src)
        for term in terms:
            for tile in term:
                cx.release(tile)
    cx.release(overlap)
    index = cx.select(inside, flat, -1.)
    cx.release(flat)
    cx.issue('copy', fields['node_index'], index)
    cx.issue('copy', fields['neighbor_valid'], inside)
    cx.issue('mul', weight, weight, inside)
    total = fields['weight_sum']
    cx.issue('sum_cols', total, weight)
    zero = cx.binary('fill', total, 0.)
    updated = cx.binary('greater', total, zero)
    cx.issue('copy', fields['updated'], updated)
    count = cx.temp(*total.shape)
    cx.issue('sum_cols', count, inside)
    cx.release(inside)
    any_slot = cx.binary('greater', count, zero)
    all_slots = cx.binary('ge', count, 27.)
    status = cx.binary('add', active, any_slot)
    cx.issue('add', status, status, updated)
    cx.issue('mul', all_slots, all_slots, updated)
    cx.issue('add', status, status, all_slots)
    cx.issue('copy', fields['status'], status)
    for tile in (count, zero, any_slot, all_slots, status):
        cx.release(tile)
    inverse = emit_recip_or(cx, total, updated, 0.)
    cx.ops.append(('normalize', weight.ref(), weight.ref(), inverse.ref()))
    cx.instructions['Vector'] += 1
    cx.release(inverse)
    return index, updated


def _scatter(cx, index, updated):
    fields = cx.fields
    mass = cx.select(updated, fields['mass'], 0.)
    speeds = [cx.select(updated, fields['velocity'].cols(axis), 0.) for axis in range(3)]
    grid = fields['grid_mass']
    momentum = fields['grid_momentum']
    matches = cx.temp(*index.shape)
    amount = cx.temp(*mass.shape)
    for node in range(grid.shape[0]):
        cx.ops.append(('match', matches.ref(), index.ref(), float(node)))
        cx.instructions['Vector'] += 1
        cx.issue('mul', matches, matches, fields['weight'])
        cx.issue('sum_cols', amount, matches)
        cx.issue('mul', amount, amount, mass)
        mpm_particle_to_grid._sum_particles(cx, grid.rows(node, 1), amount)
        for axis, speed in enumerate(speeds):
            contribution = cx.binary('mul', amount, speed)
            mpm_particle_to_grid._sum_particles(cx, momentum.rows(node, 1).cols(axis), contribution)
            cx.release(contribution)
    for tile in (matches, amount, mass, *speeds):
        cx.release(tile)
    # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    zero = cx.binary('fill', grid, NODE_TINY)
    occupied = cx.binary('greater', grid, zero)
    inverse = emit_recip_or(cx, grid, occupied, 0.)
    for axis in range(3):
        cx.issue('mul', fields['grid_velocity'].cols(axis), momentum.cols(axis), inverse)
    for tile in (inverse, occupied, zero):
        cx.release(tile)


def emit(cx, model):
    fields = cx.fields
    zero = cx.binary('fill', fields['mass'], 0.)
    positive = cx.binary('greater', fields['mass'], zero)
    active = cx.select(fields['valid'], positive, 0.)
    cx.release(zero)
    cx.release(positive)
    index, updated = _stencil(cx, model, active)
    cx.release(active)
    if prod(model.grid_shape):
        _scatter(cx, index, updated)
        fields['particle_valid'] = fields['updated']
        fields['particle_velocity'] = cx.temp(model.nparticle, 3)
        mpm_grid_to_particle.emit(cx)
    cx.release(index)
    for axis in range(3):
        velocity = fields['particle_velocity_new'].cols(axis)
        position = fields['particle_position'].cols(axis)
        cx.issue('copy', velocity, fields['velocity'].cols(axis))
        cx.issue('copy', position, fields['position'].cols(axis))
        if prod(model.grid_shape):
            sampled = fields['particle_velocity'].cols(axis)
            cx.issue('copy_if', velocity, sampled, updated)
            step = cx.binary('mul_rows', sampled, fields['dt'])
            cx.issue('add', step, step, position)
            cx.issue('copy_if', position, step, updated)
            cx.release(step)
    if prod(model.grid_shape):
        cx.release(fields.pop('particle_velocity'))
        del fields['particle_valid']
    cx.release(updated)


def execute_ops(slots, ops):
    for instruction in ops:
        op, dst, src, arg = instruction
        if op == 'normalize':
            nisa.tensor_tensor(dst=_conv._view(slots, dst), data1=_conv._view(slots, src),
                               data2=_conv._view(slots, arg).broadcast(3, 27), op=nl.multiply,
                               engine=nisa.vector_engine)
        elif op == 'match':
            nisa.tensor_scalar(dst=_conv._view(slots, dst), data=_conv._view(slots, src), op0=nl.equal,
                               operand0=arg, engine=nisa.vector_engine)
        elif op == 'sum_particles':
            mpm_particle_to_grid.execute_ops(slots, (instruction,))
        else:
            mpm_grid_to_particle.execute_ops(slots, (instruction,))


def build(m, G=1):
    particles = m.nparticle
    shape = np.asarray(m.grid_shape)
    spacing = np.asarray(m.spacing, np.float32)
    origin = np.asarray(m.origin, np.float32)
    if particles < 1 or shape.shape != (3,) or shape.dtype.kind not in 'iu' or (shape < 0).any():
        raise ValueError('expected positive particle count and three nonnegative grid dimensions')
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('expected finite xyz origin')
    if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError('expected positive finite scalar or xyz spacing')
    nodes = prod(map(int, shape))
    cx = _conv.Context(G)
    vector, scalar, stencil = (particles, 3), (particles, 1), (particles, 27)
    tails = (vector, scalar, vector, scalar, (1, 1), stencil, stencil, scalar, stencil, scalar, scalar,
             (nodes, 1), (nodes, 3), (nodes, 3), vector, vector)
    integers = ('valid', 'node_index', 'neighbor_valid', 'status', 'updated')
    for name, tail in zip(BINDING.reads + BINDING.writes, tails, strict=True):
        if tail[0]:
            cx.fields[name] = cx.temp(*tail, nl.int32 if name in integers else nl.float32)
    outputs = tuple(name for name in BINDING.writes if name in cx.fields)
    results = tuple(cx.fields[name].slot for name in outputs)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(BINDING.reads) + len(results)

    @nki.jit
    def kernel(position, mass, velocity, valid, dt):
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate((position, mass, velocity, valid, dt)):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        out = []
        for num in results:
            target = nl.ndarray(shapes[num], dtype=dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[num])
            out.append(target)
        return tuple(out)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:5], (np.float32, np.float32, np.float32, np.int32, np.float32),
                        output_names=outputs)


def run(position, mass, velocity, valid, origin, spacing, grid_shape, dt):
    """Simulate from raw particle fields with scalar or per-environment dt."""
    if any(field.dtype != np.float32 for field in (position, mass, velocity)) or valid.dtype != np.bool_:
        raise TypeError('expected float32 particles and boolean valid')
    if (mass.ndim != 2 or valid.shape != mass.shape or position.shape != (*mass.shape, 3)
            or velocity.shape != position.shape):
        raise ValueError('inconsistent particle shapes')
    nenv, particles = mass.shape
    if not particles:
        mass = np.zeros((nenv, 1), np.float32)
        position = velocity = np.zeros((nenv, 1, 3), np.float32)
        valid = np.zeros((nenv, 1), bool)
    kernel = build(Grid(mass.shape[1], origin, spacing, grid_shape))
    stencil = (*mass.shape, 27)
    grid = (nenv, prod(map(int, grid_shape)))
    data = ParticleData(nenv, np.float32, position, mass, velocity, valid,
                        np.broadcast_to(np.asarray(dt, np.float32), (nenv,)),
                        np.empty(stencil, np.int32), np.empty(stencil, bool), np.empty_like(mass),
                        np.empty(stencil, np.float32), np.empty(mass.shape, np.uint8), np.empty_like(valid),
                        np.empty(grid, np.float32), np.empty((*grid, 3), np.float32), np.empty((*grid, 3), np.float32),
                        np.empty_like(velocity), np.empty_like(position))
    output = kernel.simulate(data)
    return Transfer(*(getattr(output, name) if name.startswith('grid_') else getattr(output, name)[:, :particles]
                      for name in BINDING.writes))
