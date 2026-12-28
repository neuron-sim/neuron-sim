"""Resident float32 Jacobi projections for triangular material shear, each face scaled by its nodes' face count."""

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


class ShearStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray


BINDING = Binding('pbd_shear', ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid',
                                'material', 'compliance', 'constraint_valid'),
                  ShearStep._fields + ('dynamic', 'active'))


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    mask = cx.binary('greater', value, zero)
    cx.release(zero)
    return mask


def _scale(cx, vector, factor):
    for axis in range(3):
        cx.issue('mul', vector.cols(axis), vector.cols(axis), factor)


def _reference(cx, triangles):
    """Use adj(UV) for both transforms: the common determinant cancels in the cosine and its gradient."""
    fields = cx.fields
    active = fields['active']
    cx.issue('copy', active, fields['constraint_valid'])
    weights = []
    for nodes in triangles.T:
        valid = conv.gather_static(cx, fields['valid'], nodes)
        cx.issue('mul', active, active, valid)
        mass = conv.gather_static(cx, fields['inv_mass'], nodes)
        weights.append(cx.select(valid, mass, 0.))
        cx.release(valid)
        cx.release(mass)

    uv = fields['material']
    edges = []
    for col in range(2, 6):
        edge = cx.binary('sub', uv.cols(col), uv.cols(col % 2))
        edges.append(cx.select(active, edge, 0.))
        cx.release(edge)
    du1, dv1, du2, dv2 = edges
    det = cx.binary('mul', du1, dv2)
    product = cx.binary('mul', dv1, du2)
    cx.issue('sub', det, det, product)
    cx.release(product)
    magnitude = cx.binary('abs', det)
    invertible = _positive(cx, magnitude)
    cx.release(magnitude)
    cx.release(det)
    cx.issue('neg', dv1, dv1)
    cx.issue('neg', du2, du2)
    transform = tuple(cx.select(invertible, entry, 0.) for entry in (dv2, dv1, du2, du1))
    for entry in edges:
        cx.release(entry)
    cx.release(invertible)

    compliance = cx.select(active, fields['compliance'], 0.)
    squared = cx.binary('fill', compliance, 1.)
    for _ in range(2):
        cx.issue('mul_rows', squared, squared, fields['timestep'].cols(0))
    alpha = emit_div(cx, compliance, squared)
    cx.release(compliance)
    cx.release(squared)
    return transform, weights, alpha


def _transform(cx, first, second, matrix):
    result = []
    for left, right in (matrix[:2], matrix[2:]):
        vector = cx.binary('copy', first)
        term = cx.binary('copy', second)
        _scale(cx, vector, left)
        _scale(cx, term, right)
        cx.issue('add', vector, vector, term)
        cx.release(term)
        result.append(vector)
    cx.release(first)
    cx.release(second)
    return result


def _gradients(cx, triangles, transform):
    origin, first, second = [conv.gather_static(cx, cx.fields['position'], nodes) for nodes in triangles.T]
    for edge in (first, second):
        cx.issue('sub', edge, edge, origin)
    cx.release(origin)
    first, second = _transform(cx, first, second, transform)
    normal = emit_cross(cx, first, second)
    factors = []
    for direction in (first, second):
        squared = emit_dot3(cx, direction, direction)
        positive = _positive(cx, squared)
        safe = cx.select(positive, squared, 1.)
        cx.release(positive)
        cx.release(squared)
        factor = emit_rsqrt(cx, safe)
        cx.release(safe)
        _scale(cx, direction, factor)
        _scale(cx, normal, factor)
        factors.append(factor)
    cosine = emit_dot3(cx, first, second)
    left, right = emit_cross(cx, normal, first), emit_cross(cx, second, normal)
    for tile in (normal, first, second):
        cx.release(tile)
    for derivative, factor in zip((left, right), factors, strict=True):
        _scale(cx, derivative, factor)
        cx.release(factor)
    first, second = _transform(cx, left, right, (transform[0], transform[2], transform[1], transform[3]))
    origin = cx.binary('add', first, second)
    cx.issue('neg', origin, origin)
    return cosine, (origin, first, second)


def _project(cx, triangles, transform, weights, alpha):
    position, multiplier = cx.fields['position'], cx.fields['multiplier']
    cosine, gradients = _gradients(cx, triangles, transform)
    response = cx.binary('fill', cosine, 0.)
    for gradient, weight in zip(gradients, weights, strict=True):
        term = emit_dot3(cx, gradient, gradient)
        cx.issue('mul', term, term, weight)
        cx.issue('add', response, response, term)
        cx.release(term)
    positive = _positive(cx, response)
    cx.issue('add', response, response, alpha)
    denominator = cx.select(positive, response, 1.)
    cx.release(response)
    residual = cx.binary('mul', alpha, multiplier)
    cx.issue('add', residual, residual, cosine)
    cx.release(cosine)
    cx.issue('neg', residual, residual)
    numerator = cx.select(positive, residual, 0.)
    cx.release(residual)
    delta = emit_div(cx, numerator, denominator)
    cx.release(numerator)
    cx.release(denominator)
    # Every face with a response counts, whatever its error; a face's change is scaled by the reciprocal of the
    # largest count among its nodes, for the multiplier and the motion alike.
    count = cx.binary('fill', position.cols(0), 0.)
    emit_count(cx, count, positive, triangles)
    cx.release(positive)
    scale = emit_row_scale(cx, count, triangles)
    cx.release(count)
    cx.issue('mul', delta, delta, scale)
    cx.release(scale)
    cx.issue('add', multiplier, multiplier, delta)
    for gradient, weight in zip(gradients, weights, strict=True):
        factor = cx.binary('mul', delta, weight)
        _scale(cx, gradient, factor)
        cx.release(factor)
    cx.release(delta)
    total = cx.binary('fill', position, 0.)
    for face, nodes in enumerate(triangles):
        for node, correction in zip(nodes, gradients, strict=True):
            target = total.rows(int(node), 1)
            cx.issue('add', target, target, correction.rows(face, 1))
    for gradient in gradients:
        cx.release(gradient)
    moved = cx.binary('add', position, total)
    magnitude = cx.binary('abs', total)
    changed = _positive(cx, magnitude)
    cx.issue('copy_if', position, moved, changed)
    for tile in (total, moved, magnitude, changed):
        cx.release(tile)


def emit(cx, model, constants):
    triangles, iterations = model
    fields = cx.fields
    position, velocity, step = fields['position'], fields['velocity'], fields['timestep']
    dynamic, predicted = fields['dynamic'], fields['predicted_position']
    positive = _positive(cx, fields['inv_mass'])
    cx.issue('fill', dynamic, dynamic, 0)
    cx.issue('copy_if', dynamic, fields['valid'], positive)
    cx.release(positive)
    original = cx.binary('fill', position, 0.)
    cx.issue('fill', predicted, predicted, 0.)
    motion = cx.binary('mul_rows', fields['acceleration'], step)
    cx.issue('add', motion, motion, velocity)
    cx.issue('mul_rows', motion, motion, step)
    cx.issue('add', motion, motion, position)
    for axis in range(3):
        cx.issue('copy_if', original.cols(axis), position.cols(axis), dynamic)
        cx.issue('copy_if', predicted.cols(axis), position.cols(axis), fields['valid'])
        cx.issue('copy_if', predicted.cols(axis), motion.cols(axis), dynamic)
    cx.release(motion)
    cx.issue('copy', position, predicted)
    if len(triangles):
        transform, weights, alpha = _reference(cx, triangles)
        cx.issue('fill', fields['multiplier'], fields['multiplier'], 0.)
        for _ in range(iterations):
            _project(cx, triangles, transform, weights, alpha)
        for tile in (*transform, *weights, alpha):
            cx.release(tile)
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), position.cols(axis), dynamic)
    cx.issue('sub', velocity, velocity, original)
    cx.release(original)
    divisor = cx.binary('fill', velocity, 1.)
    cx.issue('mul_rows', divisor, divisor, step)
    recovered = emit_div(cx, velocity, divisor)
    cx.issue('copy', velocity, recovered)
    cx.release(divisor)
    cx.release(recovered)


def build(triangles, nparticle, iterations, G=1):
    triangles = np.asarray(triangles)
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu':
        raise ValueError('expected integer triangle triples')
    if np.any(triangles < 0) or np.any(triangles >= nparticle):
        raise ValueError('particle index out of range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    cx = conv.Context(G)
    faces = len(triangles)
    reads = BINDING.reads if faces else BINDING.reads[:6]
    writes = BINDING.writes if faces else ('predicted_position', 'position', 'velocity', 'dynamic')
    masks = ('valid', 'constraint_valid', 'dynamic', 'active')
    for name in dict.fromkeys(reads + writes):
        rows = faces if name in ('material', 'compliance', 'constraint_valid', 'multiplier', 'active') else nparticle
        width = 1 if name in (*masks, 'inv_mass', 'compliance', 'multiplier') else 3
        cx.fields[name] = cx.temp(1 if name == 'timestep' else rows, 6 if name == 'material' else width,
                                  nl.int32 if name in masks else nl.float32)
    emit(cx, (triangles, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(reads)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def shear_kernel(timestep, position, velocity, acceleration, inv_mass, valid,
                     material=None, compliance=None, constraint_valid=None):
        args = (timestep, position, velocity, acceleration, inv_mass, valid, material, compliance, constraint_valid)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if name in masks else np.float32 for name in reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       shear_kernel, shapes[:inputs], types, input_names=reads, output_names=writes)


def pbd_shear(timestep, position, velocity, acceleration, inv_mass, material, compliance,
              triangles, valid, constraint_valid, iterations) -> ShearStep:
    """Validate and launch a standalone step in physical batches."""
    if (position.ndim != 3 or position.shape[2] != 3 or velocity.shape != position.shape
            or acceleration.shape != position.shape):
        raise ValueError('expected matching particle vectors')
    nenv, particles = position.shape[:2]
    kernel = build(triangles, particles, iterations)
    shape = (nenv, len(triangles))
    if valid.shape != (nenv, particles) or inv_mass.shape != valid.shape or valid.dtype != np.bool_:
        raise ValueError('expected per-particle mass and validity')
    if constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected boolean face validity')
    if material.shape != shape + (3, 2) or compliance.shape != shape:
        raise ValueError('expected per-face material coordinates and compliance')
    if any(array.dtype != np.float32 for array in (position, velocity, acceleration, inv_mass, material, compliance)):
        raise TypeError('expected float32 particle and face arrays')
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if not (inv_mass[valid] >= 0).all():
        raise ValueError('valid particles require nonnegative inverse mass')
    active = constraint_valid & valid[:, triangles].all(axis=-1)
    if not np.isfinite(material[active]).all() or np.any(active & (~np.isfinite(compliance) | (compliance < 0))):
        raise ValueError('invalid active face data')
    if not nenv or not particles:
        return ShearStep(position.copy(), position.copy(), velocity.copy(), compliance.copy())
    data = SimpleNamespace(nenv=nenv, timestep=np.broadcast_to(step, (nenv, 3)), position=position, velocity=velocity,
                           acceleration=acceleration, inv_mass=inv_mass, valid=valid, material=material,
                           compliance=compliance, constraint_valid=constraint_valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    chunks = list(zip(*batches, strict=True))
    vectors = [np.concatenate(parts).reshape(-1, particles, 3)[:nenv] for parts in chunks[:3]]
    multiplier = np.concatenate(chunks[3]).reshape(-1, len(triangles))[:nenv] if len(triangles) else compliance.copy()
    return ShearStep(*vectors, multiplier)
