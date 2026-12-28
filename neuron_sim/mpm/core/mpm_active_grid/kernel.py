"""Stable, frame-local MPM compaction and PIC transfer on resident tiles."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding


class ActiveGrid(NamedTuple):
    node_key: np.ndarray
    node_index: np.ndarray
    count: np.ndarray
    revoked: np.ndarray
    grid_mass: np.ndarray
    grid_momentum: np.ndarray
    grid_velocity: np.ndarray
    particle_velocity_new: np.ndarray


BINDING = Binding('mpm_active_grid',
                  ('mass', 'velocity', 'material', 'node_coord', 'weight', 'particle_valid',
                   'neighbor_valid', 'previous_key', 'previous_count'), ActiveGrid._fields)


def _vector(cx, op, dst, source, other=None):
    cx.ops.append((op, dst.ref(), source.ref(), None if other is None else other.ref()))
    cx.instructions['Vector'] += 1


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind in ('xor_key', 'row_equal'):
            src = _conv._view(slots, left)
            row = _conv._view(slots, right).broadcast(2, src.shape[2])
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=src, data2=row,
                               op=nl.bitwise_xor if kind == 'xor_key' else nl.equal, engine=nisa.vector_engine)
        elif kind in ('zero_word', 'positive', 'held'):
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.equal if kind == 'zero_word' else nl.greater,
                               operand0=NODE_TINY if kind == 'held' else 0, engine=nisa.vector_engine)
        elif kind == 'put_row':
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, left).broadcast(2, dst.shape[2])
            mask = _conv._view(slots, right).view(nl.uint32).broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=mask)
        else:
            mpm_grid_to_particle.execute_ops(slots, (instruction,))


def _ordinals(cx, size):
    result = cx.temp(size, 1)
    for index in range(size):
        row = result.rows(index, 1)
        cx.issue('fill', row, row, float(index))
    return result


def _compact(cx, keys, active):
    """A first occurrence claims all equal records, including matching old rows."""
    fields = cx.fields
    particles, width = active.shape
    records = particles * width
    total = keys.shape[0]
    address = cx.temp(total, 1)
    cx.issue('fill', address, address, -1.)
    count = cx.temp(1, 1)
    cx.issue('fill', count, count, 0.)
    bits = cx.temp(total, 8, nl.int32)
    equal = cx.temp(total, 8)
    match = cx.temp(total, 1)
    for record in range(records):
        particle, slot = divmod(record, width)
        first = cx.binary('lt', address.rows(record, 1), 0.)
        cx.issue('mul', first, first, active.rows(particle, 1).cols(slot))
        _vector(cx, 'xor_key', bits, keys, keys.rows(record, 1))
        _vector(cx, 'zero_word', equal, bits)
        cx.issue('min_cols', match, equal)
        cx.issue('mul_rows', match, match, first)
        _vector(cx, 'put_row', address, count, match)
        cx.issue('add', count, count, first)
        cx.release(first)
    cx.issue('copy', fields['count'], count)
    for tile in (bits, equal, match, count):
        cx.release(tile)
    old = total - records
    missing = cx.binary('lt', address.rows(records, old), 0.)
    ordinal = _ordinals(cx, old)
    for row in range(old):
        live = cx.binary('greater', fields['previous_count'], ordinal.rows(row, 1))
        cx.issue('mul', fields['revoked'].rows(row, 1), live, missing.rows(row, 1))
        cx.release(live)
    cx.release(ordinal)
    cx.release(missing)
    return address


def _deposit(cx, keys, address, active, capacity):
    fields = cx.fields
    particles, width = active.shape
    mass, momentum = fields['grid_mass'], fields['grid_momentum']
    for tile in (mass, momentum, fields['node_key']):
        cx.issue('fill', tile, tile, 0)
    ordinal = _ordinals(cx, mass.shape[0])
    target = cx.temp(*ordinal.shape)
    for record in range(particles * width):
        particle, slot = divmod(record, width)
        row = address.rows(record, 1)
        valid = active.rows(particle, 1).cols(slot)
        fits = cx.binary('lt', row, float(capacity))
        cx.issue('mul', valid, valid, fits)
        cx.release(fits)
        index = cx.select(valid, row, -1.)
        cx.issue('copy', fields['node_index'].rows(particle, 1).cols(slot), index)
        _vector(cx, 'row_equal', target, ordinal, index)
        cx.release(index)
        _vector(cx, 'put_row', fields['node_key'], keys.rows(record, 1), target)
        amount = cx.binary('mul', fields['mass'].rows(particle, 1), fields['weight'].rows(particle, 1).cols(slot))
        impulse = cx.temp(1, 3)
        for axis in range(3):
            cx.issue('mul', impulse.cols(axis), fields['velocity'].rows(particle, 1).cols(axis), amount)
        for accumulator, value in ((mass, amount), (momentum, impulse)):
            contribution = cx.binary('fill', accumulator, 0.)
            _vector(cx, 'put_row', contribution, value, target)
            cx.issue('add', accumulator, accumulator, contribution)
            cx.release(contribution)
            cx.release(value)
    cx.release(ordinal)
    cx.release(target)


def emit(cx, capacity):
    fields = cx.fields
    particles, width = fields['weight'].shape
    records = particles * width
    old = fields['previous_key'].shape[0]
    keys = cx.temp(records + old, 8, nl.int32)
    cx.issue('copy', keys.rows(records, old), fields['previous_key'])
    cx.issue('copy', keys.rows(0, records).cols(2, 6), fields['node_coord'])
    for record in range(records):
        cx.issue('copy', keys.rows(record, 1).cols(0, 2), fields['material'].rows(record // width, 1))
    enabled = cx.temp(particles, 1)
    active = cx.temp(particles, width)
    _vector(cx, 'positive', enabled, fields['mass'])
    _vector(cx, 'positive', active, fields['weight'])
    cx.issue('mul', enabled, enabled, fields['particle_valid'])
    cx.issue('mul', active, active, fields['neighbor_valid'])
    for slot in range(width):
        cx.issue('mul', active.cols(slot), active.cols(slot), enabled)
    cx.release(enabled)
    address = _compact(cx, keys, active)
    _deposit(cx, keys, address, active, capacity)
    cx.release(address)
    cx.release(keys)
    mass = fields['grid_mass']
    # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    positive = cx.temp(*mass.shape)
    _vector(cx, 'held', positive, mass)
    inverse = emit_recip_or(cx, mass, positive, 0., seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    cx.release(positive)
    for axis in range(3):
        cx.issue('mul', fields['grid_velocity'].cols(axis), fields['grid_momentum'].cols(axis), inverse)
    cx.release(inverse)
    cx.fields = dict(fields, particle_velocity=fields['particle_velocity_new'], neighbor_valid=active)
    mpm_grid_to_particle.emit(cx)
    cx.fields = fields
    cx.release(active)


def build(m=None, G=1, *, nparticle, nneighbor, capacity, previous_capacity=0):
    """Only dimensions are static. Each signed int64 key component occupies two int32 words."""
    sizes = (nparticle, nneighbor, capacity, previous_capacity)
    if any(type(size) is not int or size < 0 for size in sizes):
        raise ValueError('expected nonnegative integer dimensions')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nparticle=nparticle, nneighbor=nneighbor,
                                                          capacity=capacity, previous_capacity=previous_capacity))
    particles, width, nodes, old = (max(1, size) for size in sizes)
    cx = _conv.Context(G)
    stencil = (particles, width)
    inputs = ((particles, 1), (particles, 3), (particles, 2), (particles * width, 6), stencil,
              (particles, 1), stencil, (old, 8), (1, 1))
    outputs = ((nodes, 8), stencil, (1, 1), (old, 1), (nodes, 1), (nodes, 3), (nodes, 3), (particles, 3))
    integer = ('material', 'node_coord', 'particle_valid', 'neighbor_valid', 'previous_key', 'previous_count',
               'node_key', 'node_index', 'count', 'revoked')
    for name, tail in zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True):
        cx.fields[name] = cx.temp(*tail, dtype=nl.int32 if name in integer else nl.float32)
    emit(cx, capacity)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(mass, velocity, material, node_coord, weight, particle_valid, neighbor_valid,
               previous_key, previous_count):
        args = (mass, velocity, material, node_coord, weight, particle_valid, neighbor_valid,
                previous_key, previous_count)
        slots = [nl.ndarray(shape, types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(args):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        results = []
        for slot in destinations:
            result = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    dtypes = tuple(np.int32 if name in integer else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], dtypes)


def _words(values):
    return np.ascontiguousarray(values, dtype=np.int64).view(np.int32)


def run(mass, velocity, material, node_coord, weight, particle_valid, neighbor_valid, capacity, previous=None,
        *, G=1, launch=None):
    """Run physical batches, rejecting overflow before publishing any frame."""
    if any(values.dtype != np.float32 for values in (mass, velocity, weight)):
        raise TypeError('expected float32 mass, velocity and weight')
    if particle_valid.dtype != np.bool_ or neighbor_valid.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    if any(values.dtype.kind not in 'iu' or values.dtype.type == np.uint64 for values in (material, node_coord)):
        raise TypeError('expected integer keys representable as int64')
    if not isinstance(capacity, (int, np.integer)) or isinstance(capacity, bool) or capacity < 0:
        raise ValueError('expected nonnegative integer capacity')
    capacity = int(capacity)
    nenv, particles = mass.shape
    if (velocity.shape != (*mass.shape, 3) or material.shape != mass.shape or particle_valid.shape != mass.shape
            or weight.ndim != 3 or weight.shape[:2] != mass.shape or node_coord.shape != (*weight.shape, 3)
            or neighbor_valid.shape != weight.shape):
        raise ValueError('inconsistent particle or neighborhood shapes')
    width = weight.shape[2]
    if previous is not None and len(previous.count) != nenv:
        raise ValueError('previous frame has different environment count')
    old = 0 if previous is None else previous.node_key.shape[1]
    kernel = build(G=G, nparticle=particles, nneighbor=width, capacity=capacity, previous_capacity=old)
    data = SimpleNamespace(nenv=nenv, mass=mass, velocity=velocity, material=_words(material),
                           node_coord=_words(node_coord), weight=weight, particle_valid=particle_valid,
                           neighbor_valid=neighbor_valid, previous_key=_words(previous.node_key) if old else
                           np.zeros((nenv, 1, 8), np.int32), previous_count=previous.count if old else
                           np.zeros(nenv, np.int32))
    for name, shape, dtype in zip(kernel.reads, kernel.shapes, kernel.dtypes, strict=True):
        if not getattr(data, name).size:
            setattr(data, name, np.zeros((nenv, *shape[2:]), dtype))
    batches = [kernel.simulate_batch(*args) if launch is None else launch(kernel, args)
               for args in kernel.batches(data)]
    if not batches:
        return ActiveGrid(np.empty((0, capacity, 4), np.int64), np.empty(weight.shape, np.int64),
                          np.empty(0, np.int64), np.empty((0, old), bool), np.empty((0, capacity), np.float32),
                          np.empty((0, capacity, 3), np.float32), np.empty((0, capacity, 3), np.float32),
                          np.empty_like(velocity))
    keys, index, count, revoked, deposited, momentum, speed, recovered = (
        np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:nenv] for parts in zip(*batches, strict=True))
    count = count.reshape(nenv).astype(np.int64)
    if count.max() > capacity:
        raise ValueError(f'capacity {capacity} too small; need {count.max()} nodes per environment')
    return ActiveGrid(keys[:, :capacity].view(np.int64), index[:, :particles, :width].astype(np.int64), count,
                      revoked[:, :old, 0].astype(bool), deposited[:, :capacity, 0], momentum[:, :capacity],
                      speed[:, :capacity], recovered[:, :particles])
