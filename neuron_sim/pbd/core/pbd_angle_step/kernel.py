"""Fused PBD prediction, Jacobi cosine projections (each row scaled by its nodes' row count) and velocity recovery."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('pbd_angle_step', ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid',
                                     'rest_cosine', 'constraint_valid'),
                  ('predicted_position', 'projected_position', 'recovered_velocity'))


def _reciprocal(cx, value):
    return cx.binary('recip_exact', value)


def _scale(cx, vector, factor):
    for axis in range(3):
        column = vector.cols(axis)
        cx.issue('mul', column, column, factor)


def _gradients(cx, projected, triples, mask):
    left, vertex, right = (conv.gather_static(cx, projected, indices) for indices in triples.T)
    zero_edge = cx.binary('fill', left, 0.)
    for edge in (left, right):
        cx.issue('sub', edge, edge, vertex)
        for axis in range(3):
            cx.issue('copy_if', zero_edge.cols(axis), edge.cols(axis), mask)
        cx.issue('copy', edge, zero_edge)
    cx.release(zero_edge)
    cx.release(vertex)
    normal = emit_cross(cx, left, right)
    inverses = []
    for edge in (left, right):
        square = emit_dot3(cx, edge, edge)
        zero = cx.binary('le', square, 0.)
        one = cx.binary('fill', square, 1.)
        cx.issue('copy_if', square, one, zero)
        cx.release(one)
        cx.release(zero)
        inverse = emit_rsqrt(cx, square, seed=lambda ctx, value: ctx.binary('rsqrt_exact', value), steps=0)
        cx.release(square)
        _scale(cx, edge, inverse)
        _scale(cx, normal, inverse)
        inverses.append(inverse)
    cosine = emit_dot3(cx, left, right)
    first = emit_cross(cx, normal, left)
    last = emit_cross(cx, right, normal)
    for tile in (normal, left, right):
        cx.release(tile)
    for gradient, inverse in zip((first, last), inverses, strict=True):
        _scale(cx, gradient, inverse)
        cx.release(inverse)
    middle = cx.binary('add', first, last)
    cx.issue('neg', middle, middle)
    return cosine, (first, middle, last)


def _project(cx, projected, triples, enabled, weights, mask):
    """One synchronous round; each row's step is scaled by the reciprocal of the largest solved-row count at its nodes.

    A plain sum over-shoots by up to a node's row count, a divergent iteration on a mesh; one scale per row keeps
    its correction momentum-balanced. pbd_mixed_step reuses
    this round for its bend rows.
    """
    cosine, gradients = _gradients(cx, projected, triples, mask)
    denominator = cx.binary('fill', cosine, 0.)
    for gradient, weight in zip(gradients, weights, strict=True):
        term = emit_dot3(cx, gradient, gradient)
        cx.issue('mul', term, term, weight)
        cx.issue('add', denominator, denominator, term)
        cx.release(term)
    zero = cx.binary('fill', cosine, 0.)
    positive = cx.binary('greater', denominator, zero)
    cx.release(zero)
    # Zero the gradients of rows that are not solved: a NaN gradient times a zero
    # scale is still NaN and would reach every node of the triple, as in the reference.
    masked = cx.binary('fill', gradients[0], 0.)
    for gradient in gradients:
        for axis in range(3):
            cx.issue('copy_if', masked.cols(axis), gradient.cols(axis), positive)
        cx.issue('copy', gradient, masked)
        cx.issue('fill', masked, masked, 0.)
    cx.release(masked)
    count = cx.binary('fill', enabled, 0.)
    emit_count(cx, count, positive, triples)
    safe = cx.select(positive, denominator, 1.)
    cx.release(denominator)
    cx.issue('sub', cosine, cx.fields['rest_cosine'], cosine)
    error = cx.select(positive, cosine, 0.)
    cx.release(positive)
    cx.release(cosine)
    scale = emit_div(cx, error, safe, seed=_reciprocal, steps=0)
    cx.release(error)
    cx.release(safe)
    share = emit_row_scale(cx, count, triples)
    cx.release(count)
    cx.issue('mul', scale, scale, share)
    cx.release(share)
    total = cx.binary('fill', projected, 0.)
    for gradient, weight in zip(gradients, weights, strict=True):
        share = cx.binary('mul', scale, weight)
        _scale(cx, gradient, share)
        cx.release(share)
    cx.release(scale)
    for slot, triple in enumerate(triples):
        for node, gradient in zip(triple, gradients, strict=True):
            part = total.rows(int(node), 1)
            cx.issue('add', part, part, gradient.rows(slot, 1))
    for gradient in gradients:
        cx.release(gradient)
    cx.issue('add', total, projected, total)
    for axis in range(3):
        cx.issue('copy_if', projected.cols(axis), total.cols(axis), enabled)
    cx.release(total)


def emit(cx, model, constants):
    triples, iterations = model
    fields = cx.fields
    step, mass, valid = fields['timestep'], fields['inv_mass'], fields['valid']
    predicted, projected, velocity = (fields[name] for name in BINDING.writes)
    zero = cx.binary('fill', mass, 0.)
    positive = cx.binary('greater', mass, zero)
    cx.release(zero)
    dynamic = cx.select(valid, positive, 0.)
    cx.release(positive)
    cx.issue('mul_rows', velocity, fields['acceleration'], step)
    cx.issue('add', velocity, velocity, fields['velocity'])
    cx.issue('mul_rows', velocity, velocity, step)
    cx.issue('add', velocity, velocity, fields['position'])
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), fields['position'].cols(axis), valid)
        cx.issue('copy_if', predicted.cols(axis), velocity.cols(axis), dynamic)
    cx.issue('copy', projected, predicted)
    if len(triples) and iterations:
        ones = cx.binary('fill', mass, 1.)
        present = cx.select(valid, ones, 0.)
        cx.release(ones)
        active = conv.gather_static(cx, present, triples[:, 0])
        for indices in triples.T[1:]:
            partner = conv.gather_static(cx, present, indices)
            cx.issue('mul', active, active, partner)
            cx.release(partner)
        cx.release(present)
        mask = cx.select(fields['constraint_valid'], active, 0.)
        cx.release(active)
        weights = []
        for indices in triples.T:
            weight = conv.gather_static(cx, mass, indices)
            weights.append(cx.select(mask, weight, 0.))
            cx.release(weight)
        for _ in range(iterations):
            _project(cx, projected, triples, dynamic, weights, mask)
        cx.release(mask)
        for weight in weights:
            cx.release(weight)
    change = cx.binary('sub', projected, fields['position'])
    divisor = cx.binary('fill', change, 1.)
    cx.issue('mul_rows', divisor, divisor, step)
    recovered = emit_div(cx, change, divisor, seed=_reciprocal, steps=0)
    cx.release(change)
    cx.release(divisor)
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), recovered.cols(axis), dynamic)
    cx.release(recovered)
    cx.release(dynamic)


def build(endpoints, nparticle, iterations, G=1):
    """Specialize only the shared topology, particle count, rounds and grouping."""
    triples = np.asarray(endpoints)
    if triples.ndim != 2 or triples.shape[1] != 3 or triples.dtype.kind not in 'iu':
        raise ValueError('expected integer particle triples')
    if nparticle < 1 or np.any(triples < 0) or np.any(triples >= nparticle):
        raise ValueError('particle index out of range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    cx = conv.Context(G)
    reads = BINDING.reads if len(triples) else BINDING.reads[:-2]
    for name in (*reads, *BINDING.writes):
        rows = len(triples) if name in ('rest_cosine', 'constraint_valid') else nparticle
        width = 1 if name in ('inv_mass', 'valid', 'rest_cosine', 'constraint_valid') else 3
        dtype = nl.int32 if name in ('valid', 'constraint_valid') else nl.float32
        cx.fields[name] = cx.temp(1 if name == 'timestep' else rows, width, dtype)
    emit(cx, (triples, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(reads) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')

    @nki.jit
    def angle_kernel(timestep, position, velocity, acceleration, inv_mass, valid,
                     rest_cosine=None, constraint_valid=None):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        if rest_cosine is not None:
            nisa.dma_copy(dst=slots[6], src=rest_cosine)
            nisa.dma_copy(dst=slots[7], src=constraint_valid)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2]

    physical = tuple(np.int32 if name in ('valid', 'constraint_valid') else np.float32 for name in reads)
    return conv.Kernel(BINDING.segment, reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       angle_kernel, shapes[:len(reads)], physical)
