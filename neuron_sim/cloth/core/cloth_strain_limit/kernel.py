"""Resident Jacobi stretch projection for a static triangle mesh."""

from math import hypot
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('cloth_strain_limit', ('predicted_position', 'predicted_velocity', 'inv_mass', 'lower', 'upper'),
                  ('position', 'velocity', 'node_force', 'reaction', 'hit'))


class ClothStrainLimit(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray


def _weights(reference):
    values = np.zeros((max(1, len(reference)), 6), np.float32)
    for index, (origin, first, second) in enumerate(reference):
        du, dv = first - origin
        su, sv = second - origin
        det = du * sv - dv * su
        scale = np.float32(hypot(du, dv)) * np.float32(hypot(su, sv))
        if abs(det) > np.finfo(np.float32).eps * scale:
            row = values[index]
            row[2:] = sv / det, -su / det, -dv / det, du / det
            row[:2] = -(row[2:4] + row[4:])
    return values


def _product(cx, vector, scalar):
    result = cx.temp(*vector.shape)
    for col in range(vector.shape[1]):
        cx.issue('mul', result.cols(col), vector.cols(col), scalar)
    return result


def _mobility(cx, faces, mass, weights):
    result = cx.temp(len(faces), 2)
    for corner in range(3):
        local = gather_static(cx, mass, faces[:, corner])
        square = cx.binary('mul', weights[corner], weights[corner])
        term = _product(cx, square, local)
        _release(cx, local, square)
        if corner:
            cx.issue('add', result, result, term)
        else:
            cx.issue('copy', result, term)
        cx.release(term)
    return result


def _directions(cx, faces, position, weights):
    origin = gather_static(cx, position, faces[:, 0])
    tangents = []
    for corner in (1, 2):
        edge = gather_static(cx, position, faces[:, corner])
        cx.issue('sub', edge, edge, origin)
        for axis in range(3):
            term = _product(cx, weights[corner], edge.cols(axis))
            if corner == 1:
                tangents.append(term)
            else:
                cx.issue('add', tangents[axis], tangents[axis], term)
                cx.release(term)
        cx.release(edge)
    cx.release(origin)
    return tangents


def _project(cx, tangents, mobility, lower, upper, hit):
    square = cx.binary('mul', tangents[0], tangents[0])
    for component in tangents[1:]:
        term = cx.binary('mul', component, component)
        cx.issue('add', square, square, term)
        cx.release(term)
    zero = cx.binary('fill', square, 0.)
    active = cx.binary('greater', square, zero)
    safe = cx.select(active, square, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    length = cx.binary('mul', square, inverse)
    _release(cx, inverse, square)
    mobile = cx.binary('greater', mobility, zero)
    cx.release(zero)
    cx.issue('mul', active, active, mobile)
    cx.release(mobile)
    below = cx.binary('greater', lower, length)
    above = cx.binary('greater', length, upper)
    target = cx.select(below, lower, length)
    cx.issue('copy_if', target, upper, above)
    cx.issue('add', below, below, above)
    cx.issue('mul', active, active, below)
    cx.issue('copy_if', hit, active, active)
    _release(cx, below, above)
    cx.issue('sub', target, target, length)
    cx.issue('mul', length, mobility, length)
    factor = emit_recip_or(cx, length, active, 0.)
    _release(cx, active, length)
    cx.issue('mul', factor, factor, target)
    cx.release(target)
    for component in tangents:
        cx.issue('mul', component, component, factor)
    cx.release(factor)


def _assemble(cx, faces, weights, tangents, total):
    local = []
    for weight in weights:
        vectors = cx.temp(len(faces), 3)
        for axis, component in enumerate(tangents):
            pair = cx.binary('mul', weight, component)
            cx.issue('add', vectors.cols(axis), pair.cols(0), pair.cols(1))
            cx.release(pair)
        local.append(vectors)
    cx.issue('fill', total, total, 0.)
    for face, indices in enumerate(faces.tolist()):
        for node, vectors in zip(indices, local, strict=True):
            dest = total.rows(node, 1)
            cx.issue('add', dest, dest, vectors.rows(face, 1))
    _release(cx, *local)


def _update(cx, start, delta):
    changed = cx.binary('abs', delta)
    zero = cx.binary('fill', delta, 0.)
    cx.issue('greater', changed, changed, zero)
    cx.release(zero)
    result = cx.binary('add', start, delta)
    cx.issue('copy_if', start, result, changed)
    _release(cx, changed, result)


def emit(cx, predicted, speed, mass, lower, upper, geometry, faces, dt, iterations):
    """Borrow inputs, return four node tiles and the union of active face/axis bits."""
    position = cx.binary('copy', predicted)
    force = cx.binary('fill', predicted, 0.)
    hit = cx.binary('fill', lower, 0.)
    weights = [geometry.cols(2 * corner, 2) for corner in range(3)]
    mobility = _mobility(cx, faces, mass, weights)
    for _ in range(iterations):
        tangents = _directions(cx, faces, position, weights)
        _project(cx, tangents, mobility, lower, upper, hit)
        total = cx.temp(*predicted.shape)
        _assemble(cx, faces, weights, tangents, total)
        _release(cx, *tangents)
        cx.issue('add', force, force, total)
        delta = _product(cx, total, mass)
        cx.release(total)
        _update(cx, position, delta)
        cx.release(delta)
    cx.release(mobility)
    velocity = cx.binary('copy', speed)
    displacement = cx.binary('sub', position, predicted)
    cx.issue('scale', displacement, displacement, float(1 / dt))
    _update(cx, velocity, displacement)
    cx.release(displacement)
    cx.issue('scale', force, force, float(1 / (dt * dt)))
    fixed = cx.binary('le', mass, 0.)
    reaction = cx.binary('fill', force, 0.)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), force.cols(axis), fixed)
    cx.release(fixed)
    zero = cx.binary('fill', force, 0.)
    cx.issue('sub', reaction, zero, reaction)
    cx.release(zero)
    return position, velocity, force, reaction, hit


def build(reference, faces, nodes, timestep, iterations, G=1):
    """Specialize only the UV mesh, node count, step and Jacobi depth."""
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer triangles (face, 3)')
    if (faces < 0).any() or (faces >= nodes).any():
        raise IndexError('face vertex out of bounds')
    if reference.shape != (len(faces), 3, 2) or reference.dtype != np.float32:
        raise ValueError('expected float32 material coordinates (face, 3, 2)')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    dt = np.asarray(timestep, dtype=np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    cx = Context(G)
    rows = max(1, len(faces))
    inputs = [cx.temp(nodes, 3), cx.temp(nodes, 3), cx.temp(nodes, 1), cx.temp(rows, 2), cx.temp(rows, 2)]
    geometry = cx.temp(rows, 6)
    values = _weights(reference)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    topology = faces if len(faces) else np.zeros((1, 3), np.int32)
    outputs = emit(cx, *inputs, geometry, topology, dt[()], iterations)
    indices = tuple(tile.slot for tile in outputs)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = 11

    @nki.jit
    def kernel(predicted_position, predicted_velocity, inv_mass, lower, upper):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((predicted_position, predicted_velocity, inv_mass, lower, upper)):
            nisa.dma_copy(dst=slots[index], src=field)
        nisa.dma_copy(dst=slots[5], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in indices:
            output = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return results[0], results[1], results[2], results[3], results[4]

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel, shapes[:5])


def cloth_strain_limit(reference, predicted_position, predicted_velocity, faces, inv_mass,
                       lower, upper, timestep, iterations, *, G=1, return_hit=False):
    """Simulate the stretch projection; optionally return (state, ever_active) with bits [env, face, 2]."""
    shape = predicted_position.shape
    if len(shape) != 3 or shape[-1] != 3 or predicted_velocity.shape != shape:
        raise ValueError('expected matching predicted states (env, node, 3)')
    if predicted_position.dtype != np.float32 or predicted_velocity.dtype != np.float32:
        raise TypeError('expected float32 states')
    program = build(reference, faces, shape[1], timestep, iterations, G)
    mass = np.broadcast_to(np.asarray(inv_mass, np.float32), shape[:2])
    if not (np.isfinite(mass) & (mass >= 0)).all():
        raise ValueError('expected finite nonnegative inverse masses')
    limits = (shape[0], len(faces), 2)
    lower = np.broadcast_to(np.asarray(lower, np.float32), limits)
    upper = np.broadcast_to(np.asarray(upper, np.float32), limits)
    if not (np.isfinite(upper) & (lower >= 0) & (lower <= upper)).all():
        raise ValueError('expected finite ordered nonnegative stretch limits')
    if not len(faces):
        lower = upper = np.zeros((shape[0], 1, 2), np.float32)
    data = SimpleNamespace(nenv=shape[0], predicted_position=predicted_position, predicted_velocity=predicted_velocity,
                           inv_mass=mass, lower=lower, upper=upper)
    state = ClothStrainLimit(*(np.empty_like(predicted_position) for _ in range(4)))
    hit = np.empty(limits, bool)
    width = 128 * G
    for batch, args in enumerate(program.batches(data)):
        rows = slice(batch * width, (batch + 1) * width)
        count = len(hit[rows])
        *fields, mask = program.simulate_batch(*args)
        for dst, src in zip(state, fields, strict=True):
            dst[rows] = src.reshape(width, *shape[1:])[:count]
        hit[rows] = mask.reshape(width, -1, 2)[:count, :len(faces)]
    return (state, hit) if return_hit else state
