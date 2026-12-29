"""Static rest-frame fibers, batched Jacobi projection on resident tiles, each row scaled by its nodes' row count."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('pbd_tet_fiber_strain',
                  ('position', 'velocity', 'acceleration', 'inv_mass', 'compression', 'extension', 'compliance',
                   'valid', 'constraint_valid'),
                  ('predicted_position', 'position', 'velocity', 'stretch', 'gradient', 'multiplier', 'active'))


def _scale3(cx, dst, vector, factor):
    for axis in range(3):
        cx.issue('mul', dst.cols(axis), vector.cols(axis), factor)


def _normalize(cx, vector, unit, length=None):
    square = emit_dot3(cx, vector, vector)
    zero = cx.binary('fill', square, 0.)
    positive = cx.binary('greater', square, zero)
    safe = cx.select(positive, square, 1.)
    inverse = emit_rsqrt(cx, safe)
    if length is not None:
        cx.issue('mul', length, square, inverse)
    _scale3(cx, unit, vector, inverse)
    for tile in (square, zero, positive, safe, inverse):
        cx.release(tile)


def _rest(cx, endpoints, reference, directions):
    origin, first, second, third = [conv.gather_static(cx, reference, indices) for indices in endpoints.T]
    for edge in (first, second, third):
        cx.issue('sub', edge, edge, origin)
    cx.release(origin)
    normals = (emit_cross(cx, second, third), emit_cross(cx, third, first), emit_cross(cx, first, second))
    det = emit_dot3(cx, first, normals[0])
    for edge in (first, second, third):
        cx.release(edge)
    magnitude = cx.binary('abs', det)
    zero = cx.binary('fill', det, 0.)
    nonsingular = cx.binary('greater', magnitude, zero)
    inverse = emit_recip_or(cx, det, nonsingular, 0.)
    for tile in (det, magnitude, zero, nonsingular):
        cx.release(tile)
    unit = cx.temp(*directions.shape)
    _normalize(cx, directions, unit)
    coeff = cx.temp(len(endpoints), 4)
    for corner, normal in enumerate(normals, 1):
        _scale3(cx, normal, normal, inverse)
        value = emit_dot3(cx, unit, normal)
        cx.issue('copy', coeff.cols(corner), value)
        cx.release(value)
        cx.release(normal)
    cx.release(unit)
    cx.release(inverse)
    cx.issue('add', coeff.cols(0), coeff.cols(1), coeff.cols(2))
    cx.issue('add', coeff.cols(0), coeff.cols(0), coeff.cols(3))
    cx.issue('neg', coeff.cols(0), coeff.cols(0))
    return coeff


def _measure(cx, endpoints, coeff):
    fields = cx.fields
    origin = conv.gather_static(cx, fields['position'], endpoints[:, 0])
    fiber = cx.temp(len(endpoints), 3)
    for corner in range(1, 4):
        edge = conv.gather_static(cx, fields['position'], endpoints[:, corner])
        cx.issue('sub', edge, edge, origin)
        _scale3(cx, edge, edge, coeff.cols(corner))
        if corner == 1:
            cx.issue('copy', fiber, edge)
        else:
            cx.issue('add', fiber, fiber, edge)
        cx.release(edge)
    cx.release(origin)
    _normalize(cx, fiber, fiber, fields['stretch'])
    for corner in range(4):
        _scale3(cx, fields['gradient'].cols(3 * corner, 3), fiber, coeff.cols(corner))
    cx.release(fiber)


def _project(cx, endpoints, count, weights, enabled, lower, upper, alpha):
    fields = cx.fields
    response = cx.temp(len(endpoints), 1)
    cx.issue('fill', response, response, 0.)
    weighted = []
    for corner, weight in enumerate(weights):
        grad = fields['gradient'].cols(3 * corner, 3)
        vector = cx.temp(*grad.shape)
        _scale3(cx, vector, grad, weight)
        weighted.append(vector)
        term = emit_dot3(cx, vector, grad)
        cx.issue('add', response, response, term)
        cx.release(term)
    multiplier = fields['multiplier']
    zero = cx.binary('fill', response, 0.)
    positive = cx.binary('greater', response, zero)
    solve = cx.select(enabled, positive, 0.)
    product = cx.binary('mul', response, multiplier)
    free = cx.binary('sub', fields['stretch'], product)
    below = cx.binary('greater', lower, free)
    above = cx.binary('greater', free, upper)
    clipped = cx.select(below, lower, free)
    cx.issue('copy_if', clipped, upper, above)
    cx.issue('sub', clipped, clipped, free)
    cx.issue('add', response, response, alpha)
    safe = cx.select(solve, response, 1.)
    numerator = cx.select(solve, clipped, 0.)
    updated = emit_div(cx, numerator, safe)
    delta = cx.binary('sub', updated, multiplier)
    # Every direction of a tet is its own scalar row: a node's count is its number of solved directions. A row's
    # change is scaled by the reciprocal of the largest count among its nodes, for the multiplier and the motion.
    rows = cx.binary('fill', fields['inv_mass'], 0.)
    emit_count(cx, rows, solve, endpoints)
    scale = emit_row_scale(cx, rows, endpoints)
    cx.release(rows)
    cx.issue('mul', delta, delta, scale)
    cx.release(scale)
    cx.issue('add', multiplier, multiplier, delta)
    for tile in (zero, positive, solve, product, free, below, above, clipped, response, safe, numerator, updated):
        cx.release(tile)
    total = cx.temp(*fields['position'].shape)
    cx.issue('fill', total, total, 0.)
    for vector in weighted:
        _scale3(cx, vector, vector, delta)
    cx.release(delta)
    summed = cx.temp(1, 3)
    for start in range(0, len(endpoints), count):
        for corner, vector in enumerate(weighted):
            cx.issue('copy', summed, vector.rows(start, 1))
            for offset in range(1, count):
                cx.issue('add', summed, summed, vector.rows(start + offset, 1))
            target = total.rows(int(endpoints[start, corner]), 1)
            cx.issue('add', target, target, summed)
    for tile in (*weighted, summed):
        cx.release(tile)
    moved = cx.binary('add', fields['position'], total)
    cx.issue('copy_if', fields['position'], moved, total)
    cx.release(moved)
    cx.release(total)


def emit(cx, model, constants):
    dt, endpoints, count, iterations = model
    fields = cx.fields
    original, velocity = fields['position'], fields['velocity']
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    dynamic = cx.binary('greater', mass, zero)
    cx.release(zero)
    prediction = fields['predicted_position']
    cx.issue('scale', prediction, fields['acceleration'], dt)
    cx.issue('add', prediction, velocity, prediction)
    cx.issue('scale', prediction, prediction, dt)
    cx.issue('add', prediction, original, prediction)
    for axis in range(3):
        initial = cx.select(fields['valid'], original.cols(axis), 0.)
        cx.issue('copy_if', initial, prediction.cols(axis), dynamic)
        cx.issue('copy', prediction.cols(axis), initial)
        cx.release(initial)
    fields['position'] = cx.binary('copy', prediction)
    if len(endpoints):
        _solve(cx, model, constants, mass)
    cx.release(mass)
    change = cx.binary('sub', fields['position'], original)
    cx.issue('scale', change, change, 1. / dt)
    fields['velocity'] = cx.binary('fill', change, 0.)
    for axis in range(3):
        cx.issue('copy_if', fields['velocity'].cols(axis), change.cols(axis), dynamic)
    cx.release(change)
    cx.release(dynamic)


def _solve(cx, model, constants, mass):
    dt, endpoints, count, iterations = model
    fields = cx.fields
    enabled = cx.binary('copy', fields['constraint_valid'])
    weights = []
    for indices in endpoints.T:
        weights.append(conv.gather_static(cx, mass, indices))
        valid = conv.gather_static(cx, fields['valid'], indices)
        cx.issue('mul', enabled, enabled, valid)
        cx.release(valid)
    lower, upper, alpha = [cx.select(enabled, fields[name], 0.) for name in ('compression', 'extension', 'compliance')]
    cx.issue('neg', lower, lower)
    cx.issue('offset', lower, lower, 1.)
    cx.issue('offset', upper, upper, 1.)
    cx.issue('scale', alpha, alpha, float(np.float32(1) / np.float32(dt * dt)))
    cx.issue('fill', fields['multiplier'], fields['multiplier'], 0.)
    coeff = _rest(cx, endpoints, *constants)
    _measure(cx, endpoints, coeff)
    for _ in range(iterations):
        _project(cx, endpoints, count, weights, enabled, lower, upper, alpha)
        _measure(cx, endpoints, coeff)
    for tile in (*weights, enabled, lower, upper, alpha, coeff):
        cx.release(tile)
    magnitude = cx.binary('abs', fields['multiplier'])
    zero = cx.binary('fill', magnitude, 0.)
    cx.issue('greater', fields['active'], magnitude, zero)
    cx.release(magnitude)
    cx.release(zero)


def _empty(cx, model, particles):
    reads = (*BINDING.reads[:4], 'valid')
    writes = BINDING.writes[:3]
    for name in (*reads, 'predicted_position'):
        width = 1 if name in ('valid', 'inv_mass') else 3
        cx.fields[name] = cx.temp(particles, width, nl.int32 if name == 'valid' else nl.float32)
    emit(cx, model, ())
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(reads) + len(writes)

    @nki.jit
    def free_step(position, velocity, acceleration, inv_mass, valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((position, velocity, acceleration, inv_mass, valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2]

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, cx.G, cx.instructions, cx.slot_bytes,
                       free_step, shapes[:len(reads)], (np.float32,) * 4 + (np.int32,), reads, writes)


def build(timestep, reference, tets, directions, iterations, G=1):
    """Specialize the rest frame, topology, step size and fixed projection count."""
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive timestep')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative iteration count')
    if reference.dtype != np.float32 or directions.dtype != np.float32:
        raise TypeError('expected float32 reference and directions')
    if reference.ndim != 2 or reference.shape[1] != 3 or not np.isfinite(reference).all():
        raise ValueError('expected finite reference (N,3)')
    if (tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu'
            or (tets < 0).any() or (tets >= len(reference)).any()):
        raise ValueError('expected in-range integer tets (T,4)')
    if directions.ndim != 3 or directions.shape[::2] != (len(tets), 3) or not np.isfinite(directions).all():
        raise ValueError('expected finite directions (T,D,3)')
    count = directions.shape[1]
    endpoints = tets.repeat(count, axis=0)
    rows = len(endpoints)
    cx = conv.Context(G)
    model = (float(dt), endpoints, count, iterations)
    if not rows:
        return _empty(cx, model, len(reference))
    for name in (*BINDING.reads, 'predicted_position', *BINDING.writes[3:]):
        particle = name in ('position', 'velocity', 'acceleration', 'predicted_position', 'inv_mass', 'valid')
        width = 3 if particle and name not in ('valid', 'inv_mass') else 12 if name == 'gradient' else 1
        dtype = nl.int32 if name in ('valid', 'constraint_valid', 'active') else nl.float32
        cx.fields[name] = cx.temp(len(reference) if particle else rows, width, dtype)
    constants = (cx.temp(len(reference), 3), cx.temp(rows, 3))
    rest = np.broadcast_to(reference, (128, G, len(reference), 3)).copy()
    axes = np.broadcast_to(directions.reshape(rows, 3), (128, G, rows, 3)).copy()
    emit(cx, model, constants)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    rest_slot, axes_slot = (tile.slot for tile in constants)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs) + len(constants)

    @nki.jit
    def fiber_kernel(position, velocity, acceleration, inv_mass, compression, extension, compliance,
                     valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (position, velocity, acceleration, inv_mass, compression, extension, compliance,
                  valid, constraint_valid)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        nisa.dma_copy(dst=slots[rest_slot], src=conv.shared_constant(rest))
        nisa.dma_copy(dst=slots[axes_slot], src=conv.shared_constant(axes))
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2], result[3], result[4], result[5], result[6]

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       fiber_kernel, shapes[:len(BINDING.reads)], (np.float32,) * 7 + (np.int32,) * 2)
