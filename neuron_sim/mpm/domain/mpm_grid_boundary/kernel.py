"""Sequential moving-plane contact and per-plane impulse on resident MPM grid tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('mpm_grid_boundary',
                  ('position', 'mass', 'momentum', 'point', 'normal', 'wall_velocity',
                   'distance', 'friction', 'enabled'),
                  ('momentum', 'velocity', 'impulse', 'reaction'))


def _dot(cx, left, right):
    product = cx.binary('mul', left, right)
    total = cx.binary('add', product.cols(0), product.cols(1))
    cx.issue('add', total, total, product.cols(2))
    cx.release(product)
    return total


def _inverse_length(cx, square, mask):
    safe = cx.select(mask, square, 1.)
    inverse = emit_rsqrt(cx, safe, seed=lambda ctx, value: ctx.binary('rsqrt_exact', value), steps=0)
    cx.release(safe)
    return inverse


def _plane(cx, plane, occupied, ones):
    fields = cx.fields
    position, mass, momentum = (fields[name] for name in BINDING.reads[:3])
    point, normal, wall, distance, friction, enabled = (fields[name].rows(plane, 1) for name in BINDING.reads[3:])
    velocity = fields['velocity']
    square = _dot(cx, normal, normal)
    inverse = _inverse_length(cx, square, enabled)
    cx.release(square)
    unit = cx.temp(1, 3)
    for axis in range(3):
        cx.issue('mul', unit.cols(axis), normal.cols(axis), inverse)
    cx.release(inverse)
    direction = cx.binary('mul_rows', ones, unit)
    cx.release(unit)
    offset = cx.binary('mul_rows', ones, point)
    cx.issue('sub', offset, position, offset)
    gap = _dot(cx, offset, direction)
    cx.release(offset)
    limit = cx.binary('mul_rows', ones.cols(0), distance)
    cx.issue('sub', gap, gap, limit)
    cx.release(limit)
    hit = cx.binary('le', gap, 0.)
    cx.release(gap)
    allowed = cx.select(enabled, ones.rows(0, 1).cols(0), 0.)
    cx.issue('mul_rows', hit, hit, allowed)
    cx.release(allowed)
    cx.issue('mul', hit, hit, occupied)
    frame = cx.binary('mul_rows', ones, wall)
    tangent = cx.binary('sub', velocity, frame)
    inward = _dot(cx, tangent, direction)
    incoming = cx.binary('lt', inward, 0.)
    cx.issue('mul', hit, hit, incoming)
    cx.release(incoming)
    cx.issue('neg', inward, inward)
    for axis in range(3):
        component = direction.cols(axis)
        cx.issue('mul', component, component, inward)
    cx.issue('add', tangent, tangent, direction)
    cx.release(direction)
    square = _dot(cx, tangent, tangent)
    zero = cx.binary('fill', square, 0.)
    moving = cx.binary('greater', square, zero)
    inverse = _inverse_length(cx, square, moving)
    remaining = cx.binary('mul', square, inverse)
    cx.release(square)
    cx.issue('mul_rows', inward, inward, friction)
    cx.issue('sub', remaining, remaining, inward)
    cx.release(inward)
    stuck = cx.binary('le', remaining, 0.)
    cx.issue('copy_if', remaining, zero, stuck)
    cx.release(stuck)
    cx.release(zero)
    cx.issue('mul', remaining, remaining, inverse)
    cx.release(inverse)
    scale = cx.select(moving, remaining, 0.)
    cx.release(moving)
    cx.release(remaining)
    change = cx.temp(*momentum.shape)
    cx.issue('fill', change, change, 0.)
    for axis in range(3):
        candidate = tangent.cols(axis)
        cx.issue('mul', candidate, candidate, scale)
        cx.issue('add', candidate, candidate, frame.cols(axis))
        cx.issue('copy_if', velocity.cols(axis), candidate, hit)
        cx.issue('mul', candidate, candidate, mass)
        old = momentum.cols(axis)
        delta = cx.binary('sub', old, candidate)
        cx.issue('copy_if', change.cols(axis), delta, hit)
        cx.release(delta)
        cx.issue('copy_if', old, candidate, hit)
    for tile in (frame, tangent, scale, hit):
        cx.release(tile)
    reaction = fields['reaction'].rows(plane, 1)
    cx.issue('copy', reaction, change.rows(0, 1))
    for node in range(1, mass.shape[0]):
        cx.issue('add', reaction, reaction, change.rows(node, 1))
    cx.release(change)


def emit(cx):
    mass, momentum, velocity, impulse = (cx.fields[name] for name in ('mass', 'momentum', 'velocity', 'impulse'))
    cx.issue('copy', impulse, momentum)
    # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    tiny = cx.binary('fill', mass, NODE_TINY)
    occupied = cx.binary('greater', mass, tiny)
    cx.release(tiny)
    inverse = emit_recip_or(cx, mass, occupied, 0., seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        value = cx.select(occupied, momentum.cols(axis), 0.)
        cx.issue('mul', velocity.cols(axis), value, inverse)
        cx.release(value)
    cx.release(inverse)
    ones = cx.binary('fill', velocity, 1.)
    for plane in range(cx.fields['normal'].shape[0]):
        _plane(cx, plane, occupied, ones)
    cx.release(ones)
    cx.release(occupied)
    cx.issue('sub', impulse, momentum, impulse)


def build(m=None, G=1, *, nnode, nplane):
    """Use C-order grid rows and runtime plane slots replicated over environments."""
    if any(type(size) is not int or size < 1 for size in (nnode, nplane)):
        raise ValueError('nnode and nplane must be positive integers')
    if m is not None:
        return m.cache((__name__, G, nnode, nplane), lambda: build(G=G, nnode=nnode, nplane=nplane))
    cx = Context(G)
    tails = ((nnode, 3), (nnode, 1), (nnode, 3)) + ((nplane, 3),) * 3 + ((nplane, 1),) * 3
    for name, tail in zip(BINDING.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*tail, nl.int32 if name == 'enabled' else nl.float32)
    for name in BINDING.writes[1:]:
        cx.fields[name] = cx.temp(nplane if name == 'reaction' else nnode, 3)
    emit(cx)
    bound = cx.slot_bytes
    if bound > CAPACITY:
        raise CapacityError(f'{bound} bytes/partition exceeds {CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(tails) + len(outputs)

    @nki.jit
    def kernel(position, mass, momentum, point, normal, wall_velocity, distance, friction, enabled):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (position, mass, momentum, point, normal, wall_velocity, distance, friction, enabled)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = [nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for number, index in enumerate(outputs):
            nisa.dma_copy(dst=results[number], src=slots[index])
        return results[0], results[1], results[2], results[3]

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, bound,
                  kernel, shapes[:len(tails)], (np.float32,) * 8 + (np.int32,))
