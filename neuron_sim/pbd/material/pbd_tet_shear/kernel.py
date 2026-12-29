"""Resident Jacobi XPBD shear, one row per tetrahedron/material pair, each scaled by its nodes' row count."""

from functools import lru_cache
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as pbd_velocity_recovery
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3, emit_mat_t_vec, emit_scale_add
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.types import Binding


class TetShearStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray


BINDING = Binding('pbd_tet_shear',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'compliance',
                   'valid', 'constraint_valid'), TetShearStep._fields)


def _validate(model):
    reference, nodes, pairs = model.reference, model.tets, model.axis_pairs
    if reference.dtype != np.float32 or reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError('expected float32 reference (P,3)')
    if not np.isfinite(reference).all():
        raise ValueError('nonfinite reference')
    if nodes.dtype.kind not in 'iu' or nodes.ndim != 2 or nodes.shape[1] != 4 or not len(nodes):
        raise ValueError('expected nonempty integer tets (T,4)')
    if (nodes < 0).any() or (nodes >= len(reference)).any():
        raise ValueError('invalid node index')
    if pairs.dtype.kind not in 'iu' or pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs):
        raise ValueError('expected nonempty integer axis_pairs (A,2)')
    if (pairs < 0).any() or (pairs > 2).any() or (pairs[:, 0] == pairs[:, 1]).any():
        raise ValueError('expected distinct axes in 0..2')
    if (isinstance(model.iterations, bool) or not isinstance(model.iterations, (int, np.integer))
            or model.iterations < 0):
        raise ValueError('expected nonnegative integer iterations')


def _slopes(cx, model, reference):
    origin, *edges = [conv.gather_static(cx, reference, indices) for indices in model.tets.T]
    for edge in edges:
        cx.issue('sub', edge, edge, origin)
    cx.release(origin)
    normals = [emit_cross(cx, edges[index - 2], edges[index - 1]) for index in range(3)]
    det = emit_dot3(cx, edges[0], normals[0])
    _release(cx, *edges)
    magnitude = cx.binary('abs', det)
    zero = cx.binary('fill', det, 0.)
    nonsingular = cx.binary('greater', magnitude, zero)
    inverse = emit_recip_or(cx, det, nonsingular, 0.)
    _release(cx, det, magnitude, zero, nonsingular)
    columns = [_scale(cx, inverse, normal) for normal in normals]
    _release(cx, inverse, *normals)
    count = len(model.axis_pairs)
    packed = cx.temp(len(model.tets) * count, 6)
    for element in range(len(model.tets)):
        for pair, axes in enumerate(model.axis_pairs.tolist()):
            row = packed.rows(element * count + pair, 1)
            for side, axis in enumerate(axes):
                for index, column in enumerate(columns):
                    cx.issue('copy', row.cols(side * 3 + index), column.rows(element, 1).cols(axis))
    _release(cx, *columns)
    return packed


def _predict(cx):
    fields = cx.fields
    mass, valid = fields['inv_mass'], fields['valid']
    zero = cx.binary('fill', mass, 0.)
    positive = cx.binary('greater', mass, zero)
    moving = cx.select(valid, positive, 0.)
    change = cx.binary('mul_rows', fields['acceleration'], fields['timestep'])
    cx.issue('add', change, fields['velocity'], change)
    cx.issue('mul_rows', change, change, fields['timestep'])
    cx.issue('add', change, fields['position'], change)
    predicted = fields['predicted_position']
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), fields['position'].cols(axis), valid)
        cx.issue('copy_if', predicted.cols(axis), change.cols(axis), moving)
    _release(cx, zero, positive, moving, change)
    cx.issue('copy', fields['projected_position'], predicted)


def _parameters(cx, nodes, elements):
    fields = cx.fields
    active = conv.gather_static(cx, fields['constraint_valid'], elements)
    for indices in nodes.T:
        valid = conv.gather_static(cx, fields['valid'], indices)
        cx.issue('mul', active, active, valid)
        cx.release(valid)
    weights = []
    for indices in nodes.T:
        mass = conv.gather_static(cx, fields['inv_mass'], indices)
        weights.append(cx.select(active, mass, 0.))
        cx.release(mass)
    compliance = cx.select(active, fields['compliance'], 0.)
    step = cx.binary('fill', compliance, 1.)
    cx.issue('mul_rows', step, step, fields['timestep'].cols(0))
    cx.issue('mul', step, step, step)
    alpha = emit_div(cx, compliance, step)
    _release(cx, active, compliance, step)
    return weights, alpha


def _geometry(cx, nodes, slopes):
    position = cx.fields['projected_position']
    edges = cx.temp(len(nodes), 9)
    origin = conv.gather_static(cx, position, nodes[:, 0])
    for index, indices in enumerate(nodes[:, 1:].T):
        point = conv.gather_static(cx, position, indices)
        cx.issue('sub', edges.cols(index * 3, 3), point, origin)
        cx.release(point)
    cx.release(origin)
    left, right = slopes.cols(0, 3), slopes.cols(3, 3)
    first, second = emit_mat_t_vec(cx, edges, left), emit_mat_t_vec(cx, edges, right)
    cx.release(edges)
    strain = emit_dot3(cx, first, second)
    cx.issue('scale', strain, strain, .5)
    tails = []
    for index in range(3):
        term = _scale(cx, left.cols(index), second)
        gradient = emit_scale_add(cx, term, right.cols(index), first)
        cx.release(term)
        cx.issue('scale', gradient, gradient, .5)
        tails.append(gradient)
    _release(cx, first, second)
    head = cx.binary('add', tails[0], tails[1])
    cx.issue('add', head, head, tails[2])
    cx.issue('neg', head, head)
    return strain, (head, *tails)


def _project(cx, model, strain, gradients, weights, alpha):
    multiplier = cx.fields['multiplier']
    zero = cx.binary('fill', strain, 0.)
    response = cx.binary('copy', zero)
    for weight, gradient in zip(weights, gradients, strict=True):
        norm = emit_dot3(cx, gradient, gradient)
        cx.issue('mul', norm, norm, weight)
        cx.issue('add', response, response, norm)
        cx.release(norm)
    active = cx.binary('greater', response, zero)
    cx.issue('add', response, response, alpha)
    safe = cx.select(active, response, 1.)
    residual = cx.binary('mul', alpha, multiplier)
    cx.issue('add', residual, strain, residual)
    cx.issue('neg', residual, residual)
    numerator = cx.select(active, residual, 0.)
    _release(cx, strain, zero, response, residual)
    delta = emit_div(cx, numerator, safe)
    _release(cx, numerator, safe)
    # Every (element, pair) row with a response counts at the element's nodes, whatever its strain; a row's change
    # is scaled by the reciprocal of the largest count among its nodes, for the multiplier and the motion alike.
    nodes = np.repeat(model.tets, len(model.axis_pairs), axis=0)
    rows = cx.binary('fill', cx.fields['inv_mass'], 0.)
    emit_count(cx, rows, active, nodes)
    cx.release(active)
    factor = emit_row_scale(cx, rows, nodes)
    cx.release(rows)
    cx.issue('mul', delta, delta, factor)
    cx.release(factor)
    cx.issue('add', multiplier, multiplier, delta)
    position = cx.fields['projected_position']
    total = cx.binary('fill', position, 0.)
    corrections = []
    for weight, gradient in zip(weights, gradients, strict=True):
        scale = cx.binary('mul', delta, weight)
        corrections.append(_scale(cx, scale, gradient))
        _release(cx, scale, gradient)
    cx.release(delta)
    count = len(model.axis_pairs)
    for element, indices in enumerate(model.tets.tolist()):
        start = element * count
        for node, correction in zip(indices, corrections, strict=True):
            summed = correction.rows(start, 1)
            for pair in range(1, count):
                cx.issue('add', summed, summed, correction.rows(start + pair, 1))
            target = total.rows(node, 1)
            cx.issue('add', target, target, summed)
    _release(cx, *corrections)
    updated = cx.binary('add', position, total)
    cx.issue('copy_if', position, updated, total)
    _release(cx, updated, total)


def emit(cx, model, constants):
    reference, = constants
    fields = cx.fields
    _predict(cx)
    cx.issue('fill', fields['multiplier'], fields['multiplier'], 0.)
    if model.iterations:
        slopes = _slopes(cx, model, reference)
        elements = [element for element in range(len(model.tets)) for _ in model.axis_pairs]
        nodes = model.tets[elements]
        weights, alpha = _parameters(cx, nodes, elements)
        for _ in range(model.iterations):
            strain, gradients = _geometry(cx, nodes, slopes)
            _project(cx, model, strain, gradients, weights, alpha)
        _release(cx, *weights, alpha, slopes)
    fields['original_position'] = fields['position']
    fields['position'] = fields['projected_position']
    fields['velocity'] = fields['recovered_velocity']
    pbd_velocity_recovery.emit(cx, model, ())


def build(m, G=1):
    _validate(m)
    particles, rows = len(m.reference), len(m.tets) * len(m.axis_pairs)
    cx = conv.Context(G)
    layouts = ((1, 3), (particles, 3), (particles, 3), (particles, 3), (particles, 1), (rows, 1),
               (particles, 1), (len(m.tets), 1))
    for name, layout in zip(BINDING.reads, layouts, strict=True):
        dtype = nl.int32 if name in ('valid', 'constraint_valid') else nl.float32
        cx.fields[name] = cx.temp(*layout, dtype)
    for name in ('predicted_position', 'projected_position', 'recovered_velocity'):
        cx.fields[name] = cx.temp(particles, 3)
    cx.fields['multiplier'] = cx.temp(rows, 1)
    reference = cx.temp(particles, 3)
    slot = reference.slot
    constants = np.broadcast_to(m.reference, cx.shapes[slot]).copy()
    emit(cx, m, (reference,))
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(layouts) + 1 + len(outputs)

    @nki.jit
    def shear(timestep, position, velocity, acceleration, inv_mass, compliance, valid, constraint_valid):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (timestep, position, velocity, acceleration, inv_mass, compliance, valid, constraint_valid)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        nisa.dma_copy(dst=slots[slot], src=conv.shared_constant(constants))
        conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       shear, shapes[:len(layouts)], (np.float32,) * 6 + (np.int32,) * 2)


def _frozen(array):
    return array.dtype.str, array.shape, array.tobytes()


def _thawed(frozen):
    dtype, shape, data = frozen
    return np.frombuffer(data, dtype).reshape(shape)


@lru_cache(maxsize=8)
def _built(reference, tets, axis_pairs, iterations):
    """The kernel of one validated model, built once: each build is a new kernel function, which the trainium
    executor compiles anew, so a model stepped repeatedly compiled every step."""
    return build(SimpleNamespace(reference=_thawed(reference), tets=_thawed(tets), axis_pairs=_thawed(axis_pairs),
                                 iterations=iterations))


def pbd_tet_shear(timestep, position, velocity, acceleration, inv_mass, reference, compliance,
                  tets, axis_pairs, valid, constraint_valid, iterations) -> TetShearStep:
    """Pack the standalone PBD arrays and run the NKI simulator."""
    _validate(SimpleNamespace(reference=reference, tets=tets, axis_pairs=axis_pairs, iterations=iterations))
    kernel = _built(_frozen(reference), _frozen(tets), _frozen(axis_pairs), int(iterations))
    count = len(position)
    shape = (count, len(reference), 3)
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if any(array.dtype != np.float32 for array in (position, velocity, acceleration, inv_mass, compliance)):
        raise TypeError('expected float32 inputs')
    if any(array.shape != shape for array in (position, velocity, acceleration)) or inv_mass.shape != shape[:2]:
        raise ValueError('expected particle vectors (E,P,3) and inverse mass (E,P)')
    if valid.shape != shape[:2] or constraint_valid.shape != (count, len(tets)):
        raise ValueError('expected node and tetrahedron masks')
    if valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    if compliance.shape != (*constraint_valid.shape, len(axis_pairs)):
        raise ValueError('expected compliance (E,T,A)')
    masses = inv_mass[valid]
    if not np.isfinite(masses).all() or (masses < 0).any():
        raise ValueError('expected finite nonnegative valid inverse masses')
    enabled = constraint_valid & valid[:, tets].all(axis=2)
    values = compliance[enabled]
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('expected finite nonnegative active compliance')
    if not count:
        return TetShearStep(position.copy(), position.copy(), velocity.copy(), compliance.copy())
    data = SimpleNamespace(nenv=count, timestep=np.broadcast_to(step, (count, 3)), position=position,
                           velocity=velocity, acceleration=acceleration, inv_mass=inv_mass, compliance=compliance,
                           valid=valid, constraint_valid=constraint_valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return TetShearStep(*(np.concatenate(parts)[:count].reshape(target) for parts, target in
                          zip(zip(*batches, strict=True), (shape, shape, shape, compliance.shape), strict=True)))
