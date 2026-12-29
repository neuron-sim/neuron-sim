"""Breakable cloth stitches with static connectivity and per-environment history."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _scale, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class ClothSeamDamage(NamedTuple):
    trial_force: np.ndarray
    damage: np.ndarray
    failed: np.ndarray
    point_force: np.ndarray
    node_force: np.ndarray


BINDING = Binding('cloth_seam_damage', ('position', 'velocity', 'coordinate', 'stiffness', 'damping', 'strength',
                                       'rate', 'dt', 'damage', 'rest_gap', 'active', 'reset'), ClothSeamDamage._fields)


def _difference(cx, field, edges, weights):
    points = []
    for side in range(2):
        terms = []
        for end in range(2):
            values = gather_static(cx, field, edges[:, side, end])
            terms.append(_scale(cx, weights[side][end], values))
            cx.release(values)
        points.append(cx.binary('add', *terms))
        for term in terms:
            cx.release(term)
    delta = cx.binary('sub', points[1], points[0])
    for point in points:
        cx.release(point)
    return delta


def _update(cx, force, strength, rate, dt, damage, reset):
    square = emit_dot3(cx, force, force)
    zero = cx.binary('le', square, 0.)
    one = cx.binary('fill', square, 1.)
    safe = cx.select(zero, one, square)
    cx.release(zero)
    inverse = emit_rsqrt(cx, safe, seed=lambda ctx, tile: ctx.binary('rsqrt_exact', tile), steps=0)
    cx.release(safe)
    length = cx.binary('mul', square, inverse)
    cx.release(square)
    cx.release(inverse)
    reciprocal = emit_recip(cx, strength, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    excess = cx.binary('mul', length, reciprocal)
    cx.release(reciprocal)
    cx.release(length)
    cx.issue('sub', excess, excess, one)
    positive = cx.binary('ge', excess, 0.)
    overload = cx.select(positive, excess, 0.)
    cx.release(positive)
    cx.release(excess)
    increment = cx.binary('mul', dt, rate)
    cx.issue('mul', increment, increment, overload)
    cx.release(overload)
    clear = cx.binary('fill', damage, 0.)
    updated = cx.select(reset, clear, damage)
    cx.release(clear)
    cx.issue('add', updated, updated, increment)
    cx.release(increment)
    failed = cx.temp(*damage.shape, nl.int32)
    cx.issue('ge', failed, updated, 1.)
    cx.issue('copy_if', updated, one, failed)
    integrity = cx.binary('sub', one, updated)
    cx.release(one)
    return updated, failed, integrity


def emit(cx, edges):
    """Borrow cx.fields; return five resident outputs in binding order."""
    fields = cx.fields
    rows = len(edges)
    fraction = fields['coordinate']
    complement = cx.binary('fill', fraction, 1.)
    cx.issue('sub', complement, complement, fraction)
    weights = [(complement.cols(side), fraction.cols(side)) for side in range(2)]
    gap = _difference(cx, fields['position'], edges, weights)
    cx.issue('sub', gap, gap, fields['rest_gap'])
    speed = _difference(cx, fields['velocity'], edges, weights)
    elastic = _scale(cx, fields['stiffness'], gap)
    viscous = _scale(cx, fields['damping'], speed)
    cx.release(gap)
    cx.release(speed)
    cx.issue('add', elastic, elastic, viscous)
    cx.release(viscous)
    trial = cx.temp(rows, 6)
    force = trial.cols(0, 3)
    cx.issue('fill', force, force, 0.)
    for axis in range(3):
        cx.issue('copy_if', force.cols(axis), elastic.cols(axis), fields['active'])
    cx.release(elastic)
    cx.issue('neg', trial.cols(3, 3), force)
    updated, failed, integrity = _update(cx, force, fields['strength'], fields['rate'], fields['dt'],
                                         fields['damage'], fields['reset'])
    pair = _scale(cx, integrity, trial)
    cx.release(integrity)
    nodes = cx.temp(*fields['position'].shape)
    cx.issue('fill', nodes, nodes, 0.)
    loads = [_scale(cx, weight, pair.cols(3 * side, 3)) for side in range(2) for weight in weights[side]]
    cx.release(complement)
    ends = np.asarray(edges).reshape(rows, 4)
    if len(np.unique(ends)) == ends.size:
        # each node is the end of one seam: its one load is added whatever the order, a run of rows at a time
        for column, load in enumerate(loads):
            scatter_add_static(cx, nodes, ends[:, column], load)
    else:
        for seam, indices in enumerate(ends):
            for index, load in zip(indices, loads, strict=True):
                target = nodes.rows(int(index), 1)
                cx.issue('add', target, target, load.rows(seam, 1))
    for load in loads:
        cx.release(load)
    return trial, updated, failed, pair, nodes


def build(m=None, G=1, *, edges, nnode):
    edges = np.asarray(edges)
    if edges.ndim != 3 or edges.shape[1:] != (2, 2) or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edge pairs (seam, 2, 2)')
    if edges.size and (edges.min() < 0 or edges.max() >= nnode):
        raise IndexError('cloth node index out of bounds')
    if m is not None:
        key = (__name__, G, nnode, tuple(map(int, edges.flat)))
        return m.cache(key, lambda: build(G=G, edges=edges, nnode=nnode))
    cx = Context(G)
    widths = (3, 3, 2, 1, 1, 1, 1, 1, 1, 3, 1, 1)
    for index, (name, width) in enumerate(zip(BINDING.reads, widths, strict=True)):
        cx.fields[name] = cx.temp(nnode if index < 2 else len(edges), width,
                                  nl.int32 if name in ('active', 'reset') else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, edges))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(widths) + len(outputs)

    @nki.jit
    def kernel(position, velocity, coordinate, stiffness, damping, strength, rate, dt, damage, rest_gap, active, reset):
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (position, velocity, coordinate, stiffness, damping, strength, rate, dt, damage,
                  rest_gap, active, reset)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:len(widths)], (np.float32,) * 10 + (np.int32,) * 2)


def advance(position, velocity, edges, coordinate, stiffness, damping, strength, rate, dt, damage=0.0,
            rest_gap=0.0, active=True, reset=False, *, G=1):
    """Simulate one float32 step. Pass returned damage back for the next step."""
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching node vectors (env, node, 3)')
    if position.dtype != np.float32 or velocity.dtype != np.float32:
        raise TypeError('expected float32 node states')
    nenv, nnode, _ = position.shape
    rows = len(edges)
    shape = (nenv, rows)
    active, reset = np.broadcast_to(active, shape), np.broadcast_to(reset, shape)
    if active.dtype != np.bool_ or reset.dtype != np.bool_:
        raise TypeError('expected boolean active and reset masks')
    coordinate = np.broadcast_to(np.asarray(coordinate, np.float32), (rows, 2))
    if not ((coordinate >= 0) & (coordinate <= 1)).all():
        raise ValueError('material coordinates must lie in [0, 1]')
    data = SimpleNamespace(nenv=nenv, position=position, velocity=velocity, active=active, reset=reset,
                           coordinate=np.broadcast_to(coordinate, shape + (2,)),
                           rest_gap=np.broadcast_to(np.asarray(rest_gap, np.float32), shape + (3,)))
    for name, value in zip(BINDING.reads[3:9], (stiffness, damping, strength, rate, dt, damage), strict=True):
        field = np.broadcast_to(np.asarray(value, np.float32), shape)
        checked = field[active] if name in ('stiffness', 'damping') else field
        if not (np.isfinite(checked) & (checked >= 0)).all():
            raise ValueError(f'expected finite nonnegative {name}')
        setattr(data, name, field)
    if (data.strength == 0).any() or (data.damage > 1).any():
        raise ValueError('expected positive strength and damage in [0, 1]')
    pair = np.empty(shape + (2, 3), np.float32)
    result = ClothSeamDamage(pair, np.empty(shape, np.float32), np.empty(shape, bool), np.empty_like(pair),
                             np.zeros_like(position))
    if rows and nenv:
        program = build(G=G, edges=edges, nnode=nnode)
        for batch, args in enumerate(program.batches(data)):
            start = batch * 128 * G
            for target, output in zip(result, program.simulate_batch(*args), strict=True):
                chunk = target[start:start + 128 * G]
                chunk[:] = output.reshape(128 * G, *target.shape[1:])[:len(chunk)]
    return result
