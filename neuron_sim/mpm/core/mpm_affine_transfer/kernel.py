"""Affine MPM on exchange arrays with a supplied trilinear stencil."""

from itertools import product
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_particle_to_grid import Grid
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

_STENCIL = ('particle_position', 'particle_valid', 'node_index', 'weight', 'neighbor_valid')
_GRID = ('grid_mass', 'grid_momentum', 'grid_velocity')
_PARTICLES = ('particle_velocity_new', 'particle_affine_new')
BINDING = Binding('mpm_affine_transfer', _STENCIL + ('particle_mass', 'particle_velocity', 'particle_affine'),
                  _GRID + _PARTICLES)
RECONSTRUCT = Binding('mpm_affine_reconstruct', _STENCIL + ('grid_mass', 'grid_velocity'), _PARTICLES)


def _special(cx, op, dest, source, other):
    cx.ops.append((op, dest.ref(), source.ref(), other if isinstance(other, int) else other.ref()))
    cx.instructions['Vector'] += 1


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, source, other = instruction
        if op not in ('match', 'expand', 'read_node', 'sum_node'):
            _conv.execute_ops(slots, (instruction,))
            continue
        target = _conv._view(slots, dest)
        data = _conv._view(slots, source)
        if op == 'match':
            nisa.tensor_scalar(dst=target, data=data, op0=nl.equal, operand0=other, engine=nisa.vector_engine)
        elif op == 'sum_node':
            nisa.tensor_reduce(dst=target, data=data, axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        elif op == 'expand':
            nisa.tensor_copy(dst=target, src=data.broadcast(3, target.shape[3]), engine=nisa.vector_engine)
        else:
            values = data.broadcast(2, target.shape[2]).broadcast(3, target.shape[3])
            nisa.tensor_copy_predicated(dst=target, src=values, predicate=_conv._view(slots, other).view(nl.uint32))


def _expand(cx, column):
    result = cx.temp(*cx.fields['weight'].shape)
    _special(cx, 'expand', result, column, 0)
    return result


def _positive(cx, value, floor=0.):
    zero = cx.binary('fill', value, floor)
    positive = cx.binary('greater', value, zero)
    cx.release(zero)
    return positive


def _inverse(cx, value, floor=0.):
    positive = _positive(cx, value, floor)
    result = emit_recip_or(cx, value, positive, 0., seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)
    cx.release(positive)
    return result


def _geometry(cx, axes):
    fields = cx.fields
    position = fields['particle_position']
    active = cx.binary('copy', fields['particle_valid'])
    coords = []
    for axis, (count, origin, step, upper) in enumerate(axes):
        point = position.cols(axis)
        for op, limit in (('ge', origin), ('le', upper)):
            inside = cx.binary(op, point, limit)
            cx.issue('mul', active, active, inside)
            cx.release(inside)
        coord = cx.select(active, point, origin)
        cx.issue('offset', coord, coord, -origin)
        cx.issue('scale', coord, coord, 1. / step)
        endpoint = cx.binary('ge', point, upper)
        last = cx.binary('fill', coord, float(count - 1))
        cx.issue('copy_if', coord, last, endpoint)
        cx.release(last)
        cx.release(endpoint)
        coords.append(coord)
    enabled = _expand(cx, active)
    cx.release(active)
    weight = cx.select(fields['neighbor_valid'], fields['weight'], 0.)
    positive = _positive(cx, weight)
    cx.issue('mul', enabled, enabled, positive)
    cx.release(positive)
    effective = cx.select(enabled, weight, 0.)
    cx.release(weight)
    cx.release(enabled)
    offsets = [cx.binary('fill', effective, 0.) for _ in axes]
    match = cx.temp(*effective.shape)
    value = cx.temp(*effective.shape)
    for node, indices in enumerate(product(*(range(axis[0]) for axis in axes))):
        _special(cx, 'match', match, fields['node_index'], node)
        for offset, index in zip(offsets, indices, strict=True):
            if index:
                cx.issue('fill', value, value, float(index))
                cx.issue('copy_if', offset, value, match)
    cx.release(match)
    cx.release(value)
    for offset, coord in zip(offsets, coords, strict=True):
        expanded = _expand(cx, coord)
        cx.issue('sub', offset, offset, expanded)
        cx.release(expanded)
        cx.release(coord)
    return effective, offsets


def _deposit(cx, weight, offsets, steps):
    fields = cx.fields
    mass = _expand(cx, fields['particle_mass'])
    positive = _positive(cx, mass)
    enabled = _positive(cx, weight)
    cx.issue('mul', enabled, enabled, positive)
    cx.release(positive)
    deposited = cx.select(enabled, mass, 0.)
    cx.release(mass)
    cx.issue('mul', deposited, deposited, weight)
    delta = [cx.binary('scale', offset, step) for offset, step in zip(offsets, steps, strict=True)]
    contributions = [deposited]
    for row in range(3):
        speed = _expand(cx, fields['particle_velocity'].cols(row))
        for axis, distance in enumerate(delta):
            term = _expand(cx, fields['particle_affine'].cols(3 * row + axis))
            cx.issue('mul', term, term, distance)
            cx.issue('add', speed, speed, term)
            cx.release(term)
        safe = cx.select(enabled, speed, 0.)
        cx.release(speed)
        cx.issue('mul', safe, safe, deposited)
        contributions.append(safe)
    for tile in (*delta, enabled):
        cx.release(tile)
    grid_mass, momentum, velocity = (fields[name] for name in _GRID)
    match = cx.temp(*weight.shape)
    targets = [grid_mass, *(momentum.cols(axis) for axis in range(3))]
    for node in range(grid_mass.shape[0]):
        _special(cx, 'match', match, fields['node_index'], node)
        for target, source in zip(targets, contributions, strict=True):
            selected = cx.select(match, source, 0.)
            _special(cx, 'sum_node', target.rows(node, 1), selected, 0)
            cx.release(selected)
    for tile in (match, *contributions):
        cx.release(tile)
    # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    inverse = _inverse(cx, grid_mass, NODE_TINY)
    for axis in range(3):
        cx.issue('mul', velocity.cols(axis), momentum.cols(axis), inverse)
    cx.release(inverse)


def _samples(cx, weight):
    mass = cx.fields['grid_mass']
    grid = cx.fields['grid_velocity']
    sources = [mass, *(grid.cols(axis) for axis in range(3))]
    values = [cx.binary('fill', weight, 0.) for _ in sources]
    match = cx.temp(*weight.shape)
    for node in range(mass.shape[0]):
        _special(cx, 'match', match, cx.fields['node_index'], node)
        for target, source in zip(values, sources, strict=True):
            _special(cx, 'read_node', target, source.rows(node, 1), match)
    cx.release(match)
    supported = _positive(cx, values[0], NODE_TINY)
    cx.release(values[0])
    cx.issue('mul', weight, weight, supported)
    cx.release(supported)
    enabled = _positive(cx, weight)
    samples = [cx.select(enabled, value, 0.) for value in values[1:]]
    count = _sum(cx, enabled)
    for tile in (enabled, *values[1:]):
        cx.release(tile)
    total = _sum(cx, weight)
    inverse = _inverse(cx, total)
    scale = _expand(cx, inverse)
    cx.issue('mul', weight, weight, scale)
    for tile in (total, inverse, scale):
        cx.release(tile)
    return samples, count


def _sum(cx, values):
    result = cx.temp(values.shape[0], 1)
    cx.issue('sum_cols', result, values)
    return result


def _dot(cx, first, second):
    term = cx.binary('mul', first, second)
    result = _sum(cx, term)
    cx.release(term)
    return result


def _center(cx, weight, values):
    mean = _dot(cx, weight, values)
    expanded = _expand(cx, mean)
    cx.issue('sub', values, values, expanded)
    cx.release(expanded)
    return mean


def _trace(cx, matrix):
    result = cx.binary('add', matrix[0][0], matrix[1][1])
    cx.issue('add', result, result, matrix[2][2])
    return result


def _contract(cx, row, column):
    result = cx.binary('mul', row[0], column[0])
    for axis in (1, 2):
        term = cx.binary('mul', row[axis], column[axis])
        cx.issue('add', result, result, term)
        cx.release(term)
    return result


def _solver(cx, matrix, count):
    """Apply Cayley-Hamilton on the range of a symmetric positive semidefinite moment."""
    adj = [[None] * 3 for _ in range(3)]
    for row in range(3):
        first, second = (row + 1) % 3, (row + 2) % 3
        for col in range(row, 3):
            left, right = (col + 1) % 3, (col + 2) % 3
            minor = cx.binary('mul', matrix[first][left], matrix[second][right])
            term = cx.binary('mul', matrix[first][right], matrix[second][left])
            cx.issue('sub', minor, minor, term)
            cx.release(term)
            adj[row][col] = adj[col][row] = minor
    trace = _trace(cx, matrix)
    second_order = _trace(cx, adj)
    det = _contract(cx, matrix[0], adj[0])
    threshold = cx.binary('scale', trace, float(3 * np.finfo(np.float32).eps))
    masks = []
    for value, lower, minimum in ((second_order, trace, 3.), (det, second_order, 4.)):
        cutoff = cx.binary('mul', threshold, lower)
        mask = cx.binary('greater', value, cutoff)
        enough = cx.binary('ge', count, minimum)
        cx.issue('mul', mask, mask, enough)
        masks.append(mask)
        cx.release(cutoff)
        cx.release(enough)
    plane, full = masks
    cx.issue('mul', full, full, plane)
    denom = cx.select(plane, second_order, trace)
    cx.issue('copy_if', denom, det, full)
    inverse = _inverse(cx, denom)
    observed = cx.binary('ge', count, 2.)
    cx.issue('mul', inverse, inverse, observed)
    for row in range(3):
        for col in range(row, 3):
            entry = matrix[row][col]
            numerator = cx.binary('fill', trace, float(row == col))
            if row == col:
                cx.issue('sub', entry, trace, entry)
            else:
                cx.issue('scale', entry, entry, -1.)
            cx.issue('copy_if', numerator, entry, plane)
            cx.issue('copy_if', numerator, adj[row][col], full)
            cx.issue('mul', entry, numerator, inverse)
            cx.release(numerator)
            cx.release(adj[row][col])
    for tile in (trace, second_order, det, threshold, plane, full, denom, inverse, observed):
        cx.release(tile)


def emit(cx, model, axes):
    steps = [axis[2] for axis in axes]
    weight, offsets = _geometry(cx, axes)
    if 'particle_mass' in cx.fields:
        _deposit(cx, weight, offsets, steps)
    samples, count = _samples(cx, weight)
    center = [_center(cx, weight, offset) for offset in offsets]
    weighted = [cx.binary('mul', weight, offset) for offset in offsets]
    matrix = [[None] * 3 for _ in axes]
    for row in range(3):
        for col in range(row, 3):
            matrix[row][col] = matrix[col][row] = _dot(cx, offsets[row], weighted[col])
    _solver(cx, matrix, count)
    velocity, affine = (cx.fields[name] for name in _PARTICLES)
    for row, sample in enumerate(samples):
        mean = _center(cx, weight, sample)
        cross = [_dot(cx, sample, component) for component in weighted]
        slope = [_contract(cx, cross, column) for column in matrix]
        correction = _contract(cx, slope, center)
        cx.issue('sub', velocity.cols(row), mean, correction)
        for col, step in enumerate(steps):
            cx.issue('scale', affine.cols(3 * row + col), slope[col], 1. / step)
        for tile in (mean, *cross, *slope, correction):
            cx.release(tile)
    for tile in (weight, count, *offsets, *weighted, *center, *samples):
        cx.release(tile)
    for row in range(3):
        for tile in matrix[row][row:]:
            cx.release(tile)


def build(m: Grid, G=1, *, reconstruct=False, nneighbor=8):
    """Build a force-free round trip, or fit an independently supplied velocity grid."""
    axes = m.axes()
    particles, nodes = m.nparticle, prod(axis[0] for axis in axes)
    if type(particles) is not int or particles < 1 or type(nneighbor) is not int or nneighbor < 1:
        raise ValueError('expected positive particle and neighbor capacities')
    binding = RECONSTRUCT if reconstruct else BINDING
    cx = _conv.Context(G)
    names = binding.reads + binding.writes
    for name in names:
        rows = nodes if name in _GRID else particles
        width = 3
        if name in ('particle_mass', 'grid_mass', 'particle_valid'):
            width = 1
        elif name in ('node_index', 'weight', 'neighbor_valid'):
            width = nneighbor
        elif name in ('particle_affine', 'particle_affine_new'):
            width = 9
        dtype = nl.int32 if name in ('particle_valid', 'node_index', 'neighbor_valid') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx, m, axes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in binding.writes)
    cx.instructions['DMA'] = len(names)

    @nki.jit
    def kernel(position, valid, node_index, weight, neighbor_valid, mass, velocity, affine=None):
        inputs = (position, valid, node_index, weight, neighbor_valid, mass, velocity)
        if affine is not None:
            inputs = (*inputs, affine)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    inputs = len(binding.reads)
    return _conv.Kernel(binding.segment, binding.reads, binding.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:inputs], dtypes[:inputs])
