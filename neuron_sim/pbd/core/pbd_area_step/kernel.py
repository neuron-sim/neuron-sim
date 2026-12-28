"""Resident Jacobi projection of unsigned triangle areas, each face scaled by its corners' face count."""

from types import SimpleNamespace
from typing import NamedTuple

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


class AreaStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


BINDING = Binding('pbd_area_step', ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass',
                                    'valid', 'rest_area', 'constraint_valid'), AreaStep._fields)


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def _predict(cx, dynamic):
    fields = cx.fields
    step = fields['timestep']
    predicted = fields['predicted_position']
    delta = cx.binary('mul_rows', fields['acceleration'], step)
    cx.issue('add', delta, fields['velocity'], delta)
    cx.issue('mul_rows', delta, delta, step)
    cx.issue('add', delta, fields['position'], delta)
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), fields['position'].cols(axis), fields['valid'])
        cx.issue('copy_if', predicted.cols(axis), delta.cols(axis), dynamic)
    cx.release(delta)


def _geometry(cx, points):
    first, second, third = points
    left = cx.binary('sub', second, first)
    right = cx.binary('sub', third, first)
    normal = emit_cross(cx, left, right)
    cx.release(left)
    cx.release(right)
    squared = emit_dot3(cx, normal, normal)
    zero = cx.binary('fill', squared, 0.)
    positive = cx.binary('greater', squared, zero)
    safe = cx.select(positive, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    area = cx.binary('mul', squared, inverse)
    cx.issue('scale', area, area, 0.5)
    unit = cx.binary('fill', normal, 0.)
    for axis in range(3):
        cx.issue('mul', normal.cols(axis), normal.cols(axis), inverse)
        cx.issue('copy_if', unit.cols(axis), normal.cols(axis), positive)
    for tile in (normal, inverse, squared, positive, zero):
        cx.release(tile)
    gradients = []
    for start, end in ((second, third), (third, first), (first, second)):
        opposite = cx.binary('sub', start, end)
        gradient = emit_cross(cx, opposite, unit)
        cx.release(opposite)
        cx.issue('scale', gradient, gradient, 0.5)
        gradients.append(gradient)
    cx.release(unit)
    return area, gradients


def _project(cx, triangles, weights, enabled, dynamic):
    position = cx.fields['position']
    points = [conv.gather_static(cx, position, indices) for indices in triangles.T]
    area, gradients = _geometry(cx, points)
    for point in points:
        cx.release(point)
    response = cx.binary('fill', area, 0.)
    for gradient, weight in zip(gradients, weights, strict=True):
        term = emit_dot3(cx, gradient, gradient)
        cx.issue('mul', term, term, weight)
        cx.issue('add', response, response, term)
        cx.release(term)
    zero = cx.binary('fill', area, 0.)
    active = cx.binary('greater', response, zero)
    cx.release(zero)
    cx.issue('mul', active, active, enabled)
    cx.issue('sub', area, cx.fields['rest_area'], area)
    residual = cx.select(active, area, 0.)
    divisor = cx.select(active, response, 1.)
    for tile in (area, response):
        cx.release(tile)
    scale = emit_div(cx, residual, divisor, seed=_vector_recip, steps=0)
    cx.release(residual)
    cx.release(divisor)
    # Zero the gradients of faces that are not solved: a NaN gradient times a zero
    # scale is still NaN and would reach every corner, fixed and padding ones too.
    masked = cx.binary('fill', gradients[0], 0.)
    for gradient in gradients:
        for axis in range(3):
            cx.issue('copy_if', masked.cols(axis), gradient.cols(axis), active)
        cx.issue('copy', gradient, masked)
        cx.issue('fill', masked, masked, 0.)
    cx.release(masked)
    count = cx.binary('fill', cx.fields['inv_mass'], 0.)
    emit_count(cx, count, active, triangles)
    cx.release(active)
    share = emit_row_scale(cx, count, triangles)
    cx.release(count)
    cx.issue('mul', scale, scale, share)
    cx.release(share)
    for gradient, weight in zip(gradients, weights, strict=True):
        share = cx.binary('mul', scale, weight)
        for axis in range(3):
            cx.issue('mul', gradient.cols(axis), gradient.cols(axis), share)
        cx.release(share)
    cx.release(scale)
    total = cx.binary('fill', position, 0.)
    for face, vertices in enumerate(triangles):
        for node, gradient in zip(vertices, gradients, strict=True):
            target = total.rows(int(node), 1)
            cx.issue('add', target, target, gradient.rows(face, 1))
    for gradient in gradients:
        cx.release(gradient)
    # Only dynamic nodes are written: a fixed corner's move is gradient * 0.
    cx.issue('add', total, position, total)
    for axis in range(3):
        cx.issue('copy_if', position.cols(axis), total.cols(axis), dynamic)
    cx.release(total)


def emit(cx, model, constants):
    triangles, iterations = model
    fields = cx.fields
    position, velocity = fields['position'], fields['velocity']
    original = cx.binary('copy', position)
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    dynamic = cx.binary('greater', mass, zero)
    cx.release(zero)
    _predict(cx, dynamic)
    cx.issue('copy', position, fields['predicted_position'])
    if iterations and len(triangles):
        ones = cx.binary('fill', mass, 1.)
        valid = cx.select(fields['valid'], ones, 0.)
        cx.release(ones)
        enabled = cx.binary('fill', fields['rest_area'], 1.)
        for indices in triangles.T:
            mask = conv.gather_static(cx, valid, indices)
            cx.issue('mul', enabled, enabled, mask)
            cx.release(mask)
        cx.release(valid)
        active = cx.select(fields['constraint_valid'], enabled, 0.)
        cx.release(enabled)
        weights = [conv.gather_static(cx, mass, indices) for indices in triangles.T]
        for _ in range(iterations):
            _project(cx, triangles, weights, active, dynamic)
        for tile in (*weights, active):
            cx.release(tile)
    cx.release(mass)
    cx.issue('sub', original, position, original)
    step = cx.binary('fill', velocity, 1.)
    cx.issue('mul_rows', step, step, fields['timestep'])
    recovered = emit_div(cx, original, step, seed=_vector_recip, steps=0)
    cx.release(original)
    cx.release(step)
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), recovered.cols(axis), dynamic)
    cx.release(recovered)
    cx.release(dynamic)


def build(triangles, nparticle, iterations, G=1):
    """Specialize topology and round count, not masses, masks or frame values."""
    triangles = np.asarray(triangles)
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu':
        raise ValueError('expected integer triangle triples')
    if (triangles < 0).any() or (triangles >= nparticle).any():
        raise ValueError('particle index out of range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    cx = conv.Context(G)
    reads = BINDING.reads if len(triangles) else BINDING.reads[:-2]
    for name in (*reads, 'predicted_position'):
        rows = len(triangles) if name in ('rest_area', 'constraint_valid') else nparticle
        width = 1 if name in ('valid', 'inv_mass', 'constraint_valid', 'rest_area') else 3
        dtype = nl.int32 if name in ('valid', 'constraint_valid') else nl.float32
        cx.fields[name] = cx.temp(1 if name == 'timestep' else rows, width, dtype)
    emit(cx, (triangles, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def area_kernel(timestep, position, velocity, acceleration, inv_mass, valid, rest_area=None, constraint_valid=None):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        args = (timestep, position, velocity, acceleration, inv_mass, valid, rest_area, constraint_valid)
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm) for slot in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2]

    physical = tuple(np.int32 if name in ('valid', 'constraint_valid') else np.float32 for name in reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       area_kernel, shapes[:inputs], physical, input_names=reads)


def pbd_area_step(timestep, position, velocity, acceleration, inv_mass, rest_area,
                  triangles, valid, constraint_valid, iterations) -> AreaStep:
    """Validate the standalone float32 interface and launch physical NKI batches."""
    if (position.ndim != 3 or position.shape[2] != 3 or velocity.shape != position.shape
            or acceleration.shape != position.shape):
        raise ValueError('expected matching particle vectors')
    if valid.shape != position.shape[:2] or inv_mass.shape != valid.shape or valid.dtype != np.bool_:
        raise ValueError('expected per-particle inverse mass and boolean validity')
    if any(array.dtype != np.float32 for array in (position, velocity, acceleration, inv_mass, rest_area)):
        raise TypeError('expected float32 arrays')
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if not (inv_mass[valid] >= 0).all():
        raise ValueError('valid particles require nonnegative inverse mass')
    nenv, particles = valid.shape
    kernel = build(triangles, particles, iterations)
    if (rest_area.shape != (nenv, len(triangles)) or constraint_valid.shape != rest_area.shape
            or constraint_valid.dtype != np.bool_):
        raise ValueError('expected per-face rest areas and boolean validity')
    active = constraint_valid & valid[:, triangles].all(axis=-1)
    if (active & (~np.isfinite(rest_area) | (rest_area < 0))).any():
        raise ValueError('active faces require finite nonnegative rest areas')
    if not nenv or not particles:
        return AreaStep(*(np.empty_like(position) for _ in AreaStep._fields))
    data = SimpleNamespace(nenv=nenv, timestep=np.broadcast_to(step, (nenv, 3)), position=position,
                           velocity=velocity, acceleration=acceleration, inv_mass=inv_mass, valid=valid,
                           rest_area=rest_area, constraint_valid=constraint_valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return AreaStep(*(np.concatenate(parts)[:nenv, 0] for parts in zip(*batches, strict=True)))
