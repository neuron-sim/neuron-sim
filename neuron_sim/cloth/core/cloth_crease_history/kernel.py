"""Directed plastic cloth hinges on resident float32 tiles."""

from math import pi, tau
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding, make_data_class


class ClothCreaseHistory(NamedTuple):
    angle: np.ndarray
    angular_velocity: np.ndarray
    rest_angle: np.ndarray
    plastic_increment: np.ndarray
    elastic_angle: np.ndarray
    energy: np.ndarray
    dissipation: np.ndarray
    force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


BINDING = Binding('cloth_crease_history', ('position', 'velocity', 'rest_angle', 'yield_min', 'yield_max',
                                         'stiffness', 'damping', 'fixed', 'active'), ClothCreaseHistory._fields)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _release(cx, *tiles):
    for tile in tiles:
        cx.release(tile)


def _scale(cx, vector, factor):
    for column in range(3):
        part = vector.cols(column)
        cx.issue('mul', part, part, factor)


def _masked(cx, vector, mask):
    result = cx.binary('fill', vector, 0.)
    for column in range(vector.shape[1]):
        cx.issue('copy_if', result.cols(column), vector.cols(column), mask)
    return result


def _principal(cx, value):
    """Wrap a sum or difference of two principal angles in place."""
    lower = cx.binary('le', value, -pi)
    bound = cx.binary('fill', value, pi)
    upper = cx.binary('greater', value, bound)
    cx.issue('offset', bound, value, tau)
    cx.issue('copy_if', value, bound, lower)
    cx.issue('offset', bound, value, -tau)
    cx.issue('copy_if', value, bound, upper)
    _release(cx, lower, upper, bound)
    return value


def _normalize(cx, vector):
    square = emit_dot3(cx, vector, vector)
    zero = cx.binary('le', square, 0.)
    one = cx.binary('fill', square, 1.)
    safe = cx.select(zero, one, square)
    inverse = emit_rsqrt(cx, safe)
    cx.issue('mul', square, square, inverse)
    _scale(cx, vector, inverse)
    _release(cx, zero, one, safe)
    return square, inverse


def _geometry(cx, indices):
    fields = cx.fields
    points = []
    for nodes in indices:
        raw = _conv.gather_static(cx, fields['position'], nodes)
        points.append(_masked(cx, raw, fields['active']))
        cx.release(raw)
    start, end, left, right = points
    cx.issue('sub', left, left, start)
    cx.issue('sub', right, right, end)
    edge = cx.binary('sub', end, start)
    _release(cx, start, end)
    normals = [emit_cross(cx, edge, left), emit_cross(cx, right, edge)]
    length, inverse = _normalize(cx, edge)
    zero = cx.binary('fill', length, 0.)
    valid = cx.binary('greater', length, zero)
    cx.release(zero)
    cutoff = cx.binary('scale', length, float(np.finfo(np.float32).eps) ** 2)
    cx.issue('mul', cutoff, cutoff, length)
    factors, fractions = [], []
    for side, normal in zip((left, right), normals, strict=True):
        limit = emit_dot3(cx, side, side)
        cx.issue('mul', limit, limit, cutoff)
        area2 = emit_dot3(cx, normal, normal)
        good = cx.binary('greater', area2, limit)
        cx.issue('mul', valid, valid, good)
        safe = cx.select(good, area2, 1.)
        factor = emit_rsqrt(cx, safe)
        _scale(cx, normal, factor)
        cx.issue('mul', factor, factor, length)
        factors.append(factor)
        fraction = emit_dot3(cx, side, edge)
        cx.issue('mul', fraction, fraction, inverse)
        fractions.append(fraction)
        _release(cx, side, limit, area2, good, safe)
    _release(cx, length, inverse, cutoff)
    cx.issue('offset', fractions[1], fractions[1], 1.)
    cross = emit_cross(cx, *normals)
    sine = emit_dot3(cx, edge, cross)
    cosine = emit_dot3(cx, *normals)
    _release(cx, edge, cross)
    raw = emit_atan2(cx, sine, cosine)
    angle = _principal(cx, cx.select(valid, raw, 0.))
    _release(cx, raw, sine, cosine)

    tips = []
    for normal, factor in zip(normals, factors, strict=True):
        cx.issue('neg', factor, factor)
        _scale(cx, normal, factor)
        tips.append(_masked(cx, normal, valid))
        _release(cx, normal, factor)
    grad_end = cx.binary('fill', tips[0], 0.)
    for tip, fraction in zip(tips, fractions, strict=True):
        weighted = cx.binary('copy', tip)
        _scale(cx, weighted, fraction)
        cx.issue('sub', grad_end, grad_end, weighted)
        _release(cx, weighted, fraction)
    grad_start = cx.binary('add', *tips)
    cx.issue('neg', grad_start, grad_start)
    cx.issue('sub', grad_start, grad_start, grad_end)
    return angle, valid, (grad_start, grad_end, *tips)


def _return_map(cx, angle, valid):
    fields = cx.fields
    history = fields['rest_angle']
    rest = cx.select(valid, history, 0.)
    trial = _principal(cx, cx.binary('sub', angle, rest))
    elastic = cx.binary('copy', trial)
    for name, lower in (('yield_min', True), ('yield_max', False)):
        bound = cx.select(valid, fields[name], 0.)
        mask = cx.binary('greater', bound, elastic) if lower else cx.binary('greater', elastic, bound)
        cx.issue('copy_if', elastic, bound, mask)
        _release(cx, bound, mask)
    increment = cx.binary('sub', trial, elastic)
    cx.release(trial)
    cx.issue('add', rest, rest, increment)
    _principal(cx, rest)
    unchanged = cx.binary('abs', increment)
    cx.issue('le', unchanged, unchanged, 0.)
    cx.issue('copy_if', rest, history, unchanged)
    cx.release(unchanged)
    return rest, increment, elastic


def emit(cx, hinges):
    """Borrow resident inputs; replace rest_angle and publish the other outputs."""
    fields = cx.fields
    indices = hinges.T.tolist()
    angle, valid, gradients = _geometry(cx, indices)
    rest, increment, elastic = _return_map(cx, angle, valid)
    rate = cx.binary('fill', angle, 0.)
    for nodes, gradient in zip(indices, gradients, strict=True):
        speed = _conv.gather_static(cx, fields['velocity'], nodes)
        masked = _masked(cx, speed, valid)
        term = emit_dot3(cx, gradient, masked)
        cx.issue('add', rate, rate, term)
        _release(cx, speed, masked, term)
    moment = cx.select(valid, fields['stiffness'], 0.)
    drag = cx.select(valid, fields['damping'], 0.)
    cx.issue('mul', moment, moment, elastic)
    cx.issue('mul', drag, drag, rate)
    energy = cx.binary('mul', moment, elastic)
    cx.issue('scale', energy, energy, 0.5)
    dissipation = cx.binary('mul', drag, rate)
    cx.issue('add', moment, moment, drag)
    cx.issue('neg', moment, moment)
    cx.release(drag)
    force = cx.temp(len(hinges), 12)
    node_force = cx.binary('fill', fields['position'], 0.)
    for index, gradient in enumerate(gradients):
        _scale(cx, gradient, moment)
        cx.issue('copy', force.cols(3 * index, 3), gradient)
        cx.release(gradient)
    cx.release(moment)
    rows = np.asarray(hinges).tolist()
    nodes = [node for row in rows for node in row]
    if len(set(nodes)) == len(nodes):
        # each node is the end of one hinge: its one force is added whatever the order, a run of rows at a time
        for index, column in enumerate(indices):
            _conv.scatter_add_static(cx, node_force, column, force.cols(3 * index, 3))
    else:
        for row, ends in enumerate(rows):
            for index, node in enumerate(ends):
                target = node_force.rows(node, 1)
                cx.issue('add', target, target, force.rows(row, 1).cols(3 * index, 3))
    opposite = cx.binary('neg', node_force)
    reaction = _masked(cx, opposite, fields['fixed'])
    cx.release(opposite)
    fields.update(angle=angle, angular_velocity=rate, rest_angle=rest, plastic_increment=increment,
                  elastic_angle=elastic, energy=energy, dissipation=dissipation, force=force,
                  node_force=node_force, reaction=reaction, valid=valid)


def build(nnode, hinges, G=1):
    """Specialize to static (A,B,C,D) connectivity, never to a frame."""
    hinges = np.asarray(hinges)
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu':
        raise ValueError('expected integer hinges (hinge, 4)')
    if any(not 0 <= node < nnode for row in hinges.tolist() for node in row):
        raise IndexError('hinge vertex out of bounds')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        if name in ('position', 'velocity'):
            cx.fields[name] = cx.temp(nnode, 3)
        else:
            cx.fields[name] = cx.temp(nnode if name == 'fixed' else len(hinges), 1)
    emit(cx, hinges)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(position, velocity, rest_angle, yield_min, yield_max, stiffness, damping, fixed, active):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((position, velocity, rest_angle, yield_min, yield_max,
                                        stiffness, damping, fixed, active)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(BINDING.reads)])


def prepare(position, velocity, hinges, rest_angle, yield_min, yield_max,
            stiffness=1., damping=0., fixed=False, active=True):
    """Broadcast runtime inputs and describe the logical output shapes."""
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching node vectors (env, node, 3)')
    if position.dtype != np.float32 or velocity.dtype != np.float32:
        raise TypeError('expected float32 states')
    shape = (len(position), len(hinges))
    fixed, active = np.broadcast_to(fixed, position.shape[:2]), np.broadcast_to(active, shape)
    if fixed.dtype != np.bool_ or active.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    fields = {name: np.broadcast_to(np.asarray(value, np.float32), shape) for name, value in zip(
        BINDING.reads[2:7], (rest_angle, yield_min, yield_max, stiffness, damping), strict=True)}
    for name in BINDING.writes[:7]:
        if name != 'rest_angle':
            fields[name] = np.empty(shape, np.float32)
    return _Data(len(position), position.dtype, position=position, velocity=velocity, fixed=fixed, active=active,
                 force=np.empty((*shape, 4, 3), np.float32), node_force=np.zeros_like(position),
                 reaction=np.zeros_like(position), valid=np.empty(shape, bool), **fields)


def cloth_crease_history(position, velocity, hinges, rest_angle, yield_min, yield_max,
                         stiffness=1., damping=0., fixed=False, active=True, *, G=1):
    """Simulate one frame with principal rest angles and admissible material parameters."""
    data = prepare(position, velocity, hinges, rest_angle, yield_min, yield_max, stiffness, damping, fixed, active)
    if len(hinges) and data.nenv:
        data = build(position.shape[1], hinges, G).simulate(data)
    return ClothCreaseHistory(*(getattr(data, name) for name in BINDING.writes))
