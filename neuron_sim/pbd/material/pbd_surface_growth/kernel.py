"""Resident regional material growth followed by coupled Jacobi projections, each face scaled by its face count."""

from math import factorial
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_correction_gather import emit_count, emit_row_scale
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_dot3
from neuron_sim.pbd.core.pbd_area_step.kernel import _geometry
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.pbd.material.pbd_surface_fiber.kernel import _coefficients, _det, _positive, _reciprocal_seed, _sample
from neuron_sim.pbd.material.pbd_triangle_conformal.kernel import _combine, _difference, _predict
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('pbd_surface_growth',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'material', 'direction',
                   'region', 'growth_rate', 'effective_time', 'lower', 'upper', 'valid', 'constraint_valid'),
                  ('material', 'rest_metric', 'rest_area', 'predicted_position', 'position', 'velocity',
                   'reaction_force'))


class GrowthModel(NamedTuple):
    nparticle: int
    triangles: np.ndarray
    nregion: int
    iterations: int


def _special(cx, op, source, index=None):
    result = cx.temp(*source.shape)
    cx.ops.append((op, result.ref(), source.ref(), index))
    cx.instructions['Vector' if op == 'region_eq' else 'GpSimd'] += 1
    return result


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, source, index = instruction
        if kind == 'region_eq':
            nisa.tensor_scalar(dst=conv._view(slots, dest), data=conv._view(slots, source), op0=nl.equal,
                               operand0=index, engine=nisa.vector_engine)
        elif kind in ('log', 'growth_exp'):
            nisa.activation(dst=conv._view(slots, dest), data=conv._view(slots, source),
                            op=nl.log if kind == 'log' else nl.exp, engine=nisa.engine.gpsimd)
        else:
            conv.execute_ops(slots, (instruction,))


def _regional(cx, enabled):
    fields = cx.fields
    rates = fields['growth_rate']
    values = [cx.binary('fill', enabled, 0.) for _ in range(3)]
    for index in range(rates.shape[0]):
        match = _special(cx, 'region_eq', fields['region'], index)
        cx.issue('mul', match, match, enabled)
        for dst, src in zip(values, (rates.cols(0), rates.cols(1), fields['effective_time']), strict=True):
            expanded = cx.binary('fill', enabled, 1.)
            cx.issue('mul_rows', expanded, expanded, src.rows(index, 1))
            cx.issue('copy_if', dst, expanded, match)
            cx.release(expanded)
        cx.release(match)
    return values


def _stretch(cx, exponent):
    scale = _special(cx, 'growth_exp', exponent)
    magnitude = cx.binary('abs', exponent)
    small = cx.binary('le', magnitude, 1.)
    value = cx.binary('fill', exponent, 1. / factorial(10))
    for degree in reversed(range(10)):
        cx.issue('mul', value, value, exponent)
        cx.issue('offset', value, value, 1. / factorial(degree))
    cx.issue('copy_if', scale, value, small)
    _release(cx, value, magnitude, small)
    return scale


def _stretches(cx, enabled, area):
    along, across, duration = _regional(cx, enabled)
    trace = cx.binary('add', along, across)
    positive = _positive(cx, trace)
    bound = cx.select(positive, cx.fields['upper'], cx.fields['lower'])
    magnitude = cx.binary('abs', trace)
    limited = _positive(cx, magnitude)
    _release(cx, magnitude, positive)
    inverse = emit_recip_or(cx, area, limited, 0., seed=_reciprocal_seed, steps=0)
    cx.issue('mul', inverse, inverse, bound)
    ratio = cx.select(limited, inverse, 1.)
    stop = _special(cx, 'log', ratio)
    _release(cx, ratio, inverse)
    reciprocal = emit_recip_or(cx, trace, limited, 0., seed=_reciprocal_seed, steps=0)
    cx.issue('mul', stop, stop, reciprocal)
    _release(cx, trace, reciprocal)
    past = cx.binary('lt', stop, 0.)
    later = cx.binary('greater', stop, duration)
    cx.issue('copy_if', stop, duration, later)
    zero = cx.binary('fill', stop, 0.)
    cx.issue('copy_if', stop, zero, past)
    elapsed = cx.select(limited, stop, duration)
    cx.issue('copy_if', limited, zero, later)
    cx.issue('copy_if', limited, zero, past)
    _release(cx, zero, later, past, stop, duration)
    scales = []
    for rate in (along, across):
        cx.issue('mul', rate, rate, elapsed)
        scale = _stretch(cx, rate)
        cx.issue('mul', area, area, scale)
        scales.append(scale)
        cx.release(rate)
    cx.issue('copy_if', area, bound, limited)
    _release(cx, bound, elapsed, limited)
    return scales


def _dot2(cx, first, second):
    products = cx.binary('mul', first, second)
    result = cx.binary('add', products.cols(0), products.cols(1))
    cx.release(products)
    return result


def _grow(cx, nodes):
    fields = cx.fields
    chart, area = fields['material'], fields['rest_area']
    active = cx.binary('copy', fields['constraint_valid'])
    for indices in nodes.T:
        valid = conv.gather_static(cx, fields['valid'], indices)
        cx.issue('mul', active, active, valid)
        cx.release(valid)
    edges = [cx.binary('sub', chart.cols(start, 2), chart.cols(0, 2)) for start in (2, 4)]
    det = _det(cx, *edges)
    magnitude = cx.binary('abs', det)
    cx.issue('fill', area, area, 0.)
    cx.issue('copy_if', area, magnitude, active)
    cx.issue('scale', area, area, .5)
    _release(cx, det, magnitude)
    unit = cx.temp(len(nodes), 3)
    cx.issue('fill', unit, unit, 0.)
    for axis in range(2):
        cx.issue('copy_if', unit.cols(axis), fields['direction'].cols(axis), active)
    length = _normalize(cx, unit)
    enabled = _positive(cx, length)
    usable = _positive(cx, area)
    cx.issue('mul', enabled, enabled, usable)
    _release(cx, length, usable)
    along, across = _stretches(cx, enabled, area)
    cx.issue('sub', along, along, across)
    cx.issue('offset', across, across, -1.)
    for start, edge in zip((2, 4), edges, strict=True):
        axial = _dot2(cx, edge, unit.cols(0, 2))
        projected = _scale(cx, axial, unit.cols(0, 2))
        change = _combine(cx, across, edge, along, projected)
        _release(cx, axial, projected)
        moved = cx.binary('abs', change)
        target = chart.cols(start, 2)
        cx.issue('add', change, target, change)
        for axis in range(2):
            update = cx.select(enabled, moved.cols(axis), 0.)
            cx.issue('copy_if', target.cols(axis), change.cols(axis), update)
            cx.release(update)
        cx.issue('sub', edge, target, chart.cols(0, 2))
        _release(cx, change, moved)
    _release(cx, along, across, unit)
    metric = fields['rest_metric']
    cx.issue('fill', metric, metric, 0.)
    for col, left, right in ((0, 0, 0), (1, 0, 1), (3, 1, 1)):
        value = _dot2(cx, edges[left], edges[right])
        cx.issue('copy_if', metric.cols(col), value, active)
        cx.release(value)
    cx.issue('copy', metric.cols(2), metric.cols(1))
    _release(cx, active, *edges)
    return enabled


def _solve(cx, area, gradients, weights):
    diagonal, axial, cross = [cx.binary('fill', area, 0.) for _ in range(3)]
    for (normal, tangent), weight in zip(gradients, weights, strict=True):
        for entry, left, right in ((diagonal, normal, normal), (axial, tangent, tangent), (cross, normal, tangent)):
            term = emit_dot3(cx, left, right)
            cx.issue('mul', term, weight, term)
            cx.issue('add', entry, entry, term)
            cx.release(term)
    product = cx.binary('mul', diagonal, axial)
    squared = cx.binary('mul', cross, cross)
    det = cx.binary('sub', product, squared)
    cx.issue('scale', product, product, float(np.finfo(np.float32).eps))
    independent = cx.binary('greater', det, product)
    _release(cx, product, squared, det)
    first = _positive(cx, diagonal)
    second = _positive(cx, axial)
    # One row per face: the two constraints are one joint solve, counted when either has a response.
    solved = cx.binary('add', first, second)
    cx.issue('ge', solved, solved, 0.5)
    cx.issue('copy_if', second, independent, first)
    cx.issue('sub', area, cx.fields['rest_area'], area)
    stretch = cx.binary('offset', cx.fields['stretch'], -1.)
    cx.issue('neg', stretch, stretch)
    rhs = [cx.select(first, area, 0.), cx.select(second, stretch, 0.)]
    diag = [cx.select(first, diagonal, 1.), cx.select(second, axial, 1.)]
    coupling = cx.select(second, cross, 0.)
    _release(cx, area, stretch, first, second, independent, diagonal, axial, cross)
    determinant = _difference(cx, *diag, coupling, coupling)
    positive = _positive(cx, determinant)
    inverse = emit_recip_or(cx, determinant, positive, 0., seed=_reciprocal_seed, steps=0)
    delta = []
    for col in range(2):
        value = _difference(cx, rhs[col], diag[1 - col], coupling, rhs[1 - col])
        cx.issue('mul', value, value, inverse)
        delta.append(value)
    _release(cx, *diag, *rhs, coupling, determinant, positive, inverse)
    return delta, solved


def _project(cx, nodes, coefficients, weights, mass, fixed):
    fields = cx.fields
    position = fields['position']
    points = [conv.gather_static(cx, position, indices) for indices in nodes.T]
    area, normals = _geometry(cx, points)
    _release(cx, *points)
    tangent = _sample(cx, nodes, coefficients, False)
    gradients = [(normal, _scale(cx, factor, tangent)) for normal, factor in zip(normals, coefficients, strict=True)]
    cx.release(tangent)
    (left, right), solved = _solve(cx, area, gradients, weights)
    # A face's load is scaled by the reciprocal of the largest solved-face count among its nodes, for the motion and
    # the reaction alike.
    count = cx.binary('fill', mass, 0.)
    emit_count(cx, count, solved, nodes)
    scale = emit_row_scale(cx, count, nodes)
    _release(cx, count, solved)
    for value in (left, right):
        cx.issue('mul', value, value, scale)
    cx.release(scale)
    moves = []
    for normal, axial in gradients:
        moves.append(_combine(cx, left, normal, right, axial))
        _release(cx, normal, axial)
    _release(cx, left, right)
    total = cx.binary('fill', position, 0.)
    for face, triangle in enumerate(nodes):
        for node, move in zip(triangle, moves, strict=True):
            target = total.rows(int(node), 1)
            cx.issue('add', target, target, move.rows(face, 1))
    _release(cx, *moves)
    reaction = fields['reaction_force']
    load = cx.binary('add', reaction, total)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), load.cols(axis), fixed)
        cx.issue('mul', total.cols(axis), total.cols(axis), mass)
    changed = cx.binary('abs', total)
    cx.issue('add', total, position, total)
    cx.issue('copy_if', position, total, changed)
    _release(cx, load, changed, total)


def emit(cx, model, constants):
    fields = cx.fields
    nodes = model.triangles
    _predict(cx)
    original = cx.binary('copy', fields['position'])
    cx.issue('copy', fields['position'], fields['predicted_position'])
    reaction = fields['reaction_force']
    cx.issue('fill', reaction, reaction, 0.)
    enabled = _grow(cx, nodes)
    if model.iterations:
        mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
        fixed = cx.binary('le', mass, 0.)
        weights = []
        for indices in nodes.T:
            weight = conv.gather_static(cx, mass, indices)
            cx.issue('mul', weight, weight, enabled)
            weights.append(weight)
        coefficients = _coefficients(cx, enabled)
        fields['stretch'] = cx.temp(len(nodes), 1)
        for _ in range(model.iterations):
            _project(cx, nodes, coefficients, weights, mass, fixed)
        _release(cx, fields.pop('stretch'), *weights, *coefficients, mass, fixed)
        squared = cx.binary('mul', fields['timestep'])
        inverse = emit_recip(cx, squared, seed=_reciprocal_seed, steps=0)
        cx.issue('mul_rows', reaction, reaction, inverse)
        _release(cx, squared, inverse)
    cx.release(enabled)
    inverse = emit_recip(cx, fields['timestep'], seed=_reciprocal_seed, steps=0)
    cx.issue('sub', original, fields['position'], original)
    cx.issue('mul_rows', original, original, inverse)
    positive = _positive(cx, fields['inv_mass'])
    dynamic = cx.select(fields['valid'], positive, 0.)
    velocity = fields['velocity']
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), original.cols(axis), dynamic)
    _release(cx, original, inverse, positive, dynamic)


def build(m: GrowthModel, G=1):
    nodes = np.asarray(m.triangles)
    if nodes.ndim != 2 or nodes.shape[1] != 3 or not len(nodes) or nodes.dtype.kind not in 'iu':
        raise ValueError('expected nonempty integer triangle triples')
    if nodes.min() < 0 or nodes.max() >= m.nparticle or m.nregion < 1:
        raise ValueError('invalid particle index or region count')
    if isinstance(m.iterations, bool) or not isinstance(m.iterations, (int, np.integer)) or m.iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    particles, faces, regions = m.nparticle, len(nodes), m.nregion
    layout = ((1, 3), (particles, 3), (particles, 3), (particles, 3), (particles, 1), (faces, 6), (faces, 2),
              (faces, 1), (regions, 2), (regions, 1), (faces, 1), (faces, 1), (particles, 1), (faces, 1))
    cx = conv.Context(G)
    integers = ('valid', 'constraint_valid', 'region')
    for name, shape in zip(BINDING.reads, layout, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integers else nl.float32)
    cx.fields['rest_metric'] = cx.temp(faces, 4)
    cx.fields['rest_area'] = cx.temp(faces, 1)
    for name in ('predicted_position', 'reaction_force'):
        cx.fields[name] = cx.temp(particles, 3)
    emit(cx, GrowthModel(particles, nodes, regions, int(m.iterations)), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(layout) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')

    @nki.jit
    def growth_kernel(timestep, position, velocity, acceleration, inv_mass, material, direction, region,
                      growth_rate, effective_time, lower, upper, valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (timestep, position, velocity, acceleration, inv_mass, material, direction, region,
                  growth_rate, effective_time, lower, upper, valid, constraint_valid)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _execute(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    input_dtypes = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       growth_kernel, shapes[:len(layout)], input_dtypes)
