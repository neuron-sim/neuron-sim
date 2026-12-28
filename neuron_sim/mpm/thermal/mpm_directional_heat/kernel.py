"""Particle-local polar transport and conservative MPM heat exchange on trn2."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('mpm_directional_heat', (
    'grid_temperature', 'mass', 'specific_heat', 'temperature', 'valid', 'node_index', 'weight',
    'weight_gradient', 'neighbor_valid', 'deformation_gradient', 'reference_volume', 'reference_axes',
    'conductivity', 'dt', 'fixed', 'fixed_temperature'), (
    'current_axes', 'conductivity_tensor', 'temperature_gradient', 'heat_flux', 'grid_capacity',
    'slot_conduction', 'conduction_heat', 'boundary_heat', 'grid_temperature_new', 'slot_heat',
    'particle_heat', 'particle_temperature'))
DirectionalHeat = namedtuple('DirectionalHeat', BINDING.writes)
_LARGE = float(np.finfo(np.float32).max)  # |x| <= _LARGE holds for every finite float32


def _issue(cx, op, dst, src, other=None):
    cx.ops.append((op, dst.ref(), src.ref(), other.ref() if isinstance(other, _conv.Tile) else other))
    cx.instructions['Vector'] += 1


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op not in ('scale_rows', 'insert', 'match', 'reduce'):
            _conv.execute_ops(slots, (instruction,))
            continue
        dst, src = _conv._view(slots, dest), _conv._view(slots, left)
        if op == 'match':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == 'reduce':
            nisa.tensor_reduce(dst=dst, data=src, axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        elif op == 'scale_rows':
            factor = _conv._view(slots, right).broadcast(3, dst.shape[3])
            nisa.tensor_tensor(dst=dst, data1=src, data2=factor, op=nl.multiply, engine=nisa.vector_engine)
        else:
            mask = _conv._view(slots, right).view(nl.uint32)
            if src.shape[2] != dst.shape[2]:
                src = src.broadcast(2, dst.shape[2])
            if src.shape[3] != dst.shape[3]:
                src = src.broadcast(3, dst.shape[3])
            if mask.shape[3] != dst.shape[3]:
                mask = mask.broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=mask)


def _scale(cx, values, factor):
    result = cx.temp(*values.shape)
    _issue(cx, 'scale_rows', result, values, factor)
    return result


def _masked(cx, values, mask):
    result = cx.binary('fill', values, 0.)
    _issue(cx, 'insert', result, values, mask)
    return result


def _positive(cx, values, floor=0.):
    zero = cx.binary('fill', values, floor)
    result = cx.binary('greater', values, zero)
    cx.release(zero)
    return result


def _cofactor(cx, matrix):
    rows = [matrix.cols(3 * row, 3) for row in range(3)]
    result = cx.temp(*matrix.shape)
    for row in range(3):
        cross = _math.emit_cross(cx, rows[row - 2], rows[row - 1])
        cx.issue('copy', result.cols(3 * row, 3), cross)
        cx.release(cross)
    return result


def _sum(cx, values):
    result = cx.temp(values.shape[0], 1)
    cx.issue('sum_cols', result, values)
    return result


def _normalize(cx, matrix):
    square = cx.binary('mul', matrix, matrix)
    norm2 = _sum(cx, square)
    inverse = emit_rsqrt(cx, norm2)
    _issue(cx, 'scale_rows', matrix, matrix, inverse)
    for tile in (square, norm2, inverse):
        cx.release(tile)


def _material(cx, fields):
    """Scaled polar Newton: normalize F and its positive multiple of F^-T separately."""
    deformation = fields['deformation_gradient']
    cof = _cofactor(cx, deformation)
    determinant = _math.emit_dot3(cx, deformation.cols(0, 3), cof.cols(0, 3))
    active = _positive(cx, determinant)
    for mask in (cx.binary('lt', determinant, float('inf')), _positive(cx, fields['mass']),
                 _positive(cx, fields['specific_heat'])):
        cx.issue('mul', active, active, mask)
    # As in the reference (and mpm_heat_transfer, which makes grid_temperature): a particle whose mass, specific heat
    # or temperature is not finite takes no part. |x| <= _LARGE is false for NaN and both infinities.
    for name in ('mass', 'specific_heat', 'temperature'):
        for mask in (cx.binary('ge', fields[name], -_LARGE), cx.binary('le', fields[name], _LARGE)):
            cx.issue('mul', active, active, mask)
            cx.release(mask)
    active = cx.select(fields['valid'], active, 0.)
    rotation = _masked(cx, deformation, active)
    one = cx.binary('fill', active, 1.)
    for diagonal in (0, 4, 8):
        cx.issue('copy', rotation.cols(diagonal), cx.select(active, deformation.cols(diagonal), one))
    cx.release(cof)
    for _ in range(5):
        inverse_t = _cofactor(cx, rotation)
        _normalize(cx, rotation)
        _normalize(cx, inverse_t)
        cx.issue('add', rotation, rotation, inverse_t)
        cx.release(inverse_t)
    cx.issue('scale', rotation, rotation, 3.**.5 / 2)
    inverse_t = _cofactor(cx, rotation)
    det = _math.emit_dot3(cx, rotation.cols(0, 3), inverse_t.cols(0, 3))
    rotation = cx.binary('add', rotation, _scale(cx, inverse_t, emit_recip(cx, det)))
    cx.issue('scale', rotation, rotation, .5)
    axes = _math.emit_mat_mat(cx, _masked(cx, fields['reference_axes'], active), _math.emit_mat_t(cx, rotation))
    fields['current_axes'] = axes
    weighted = cx.temp(*axes.shape)
    principal = _masked(cx, fields['conductivity'], active)
    for row in range(3):
        _issue(cx, 'scale_rows', weighted.cols(row * 3, 3), axes.cols(row * 3, 3), principal.cols(row))
    fields['conductivity_tensor'] = _math.emit_mat_mat(cx, _math.emit_mat_t(cx, axes), weighted)
    return active, cx.select(active, determinant, 0.)


def _scatter(cx, target, values, matches):
    for node, mask in enumerate(matches):
        terms = cx.select(mask, values, 0.)
        _issue(cx, 'reduce', target.rows(node, 1), terms)
        cx.release(terms)


def _gather(cx, grid, matches):
    result = cx.binary('fill', matches[0], 0.)
    for node, mask in enumerate(matches):
        _issue(cx, 'insert', result, grid.rows(node, 1), mask)
    return result


def emit(cx):
    fields = cx.fields
    op = cx.binary
    active, ratio = _material(cx, fields)
    grid, weight = fields['grid_temperature'], fields['weight']
    particles, width = weight.shape
    support = _masked(cx, cx.select(fields['neighbor_valid'], _positive(cx, weight), 0.), active)
    effective = cx.select(support, weight, 0.)
    total = _sum(cx, effective)
    # a weight total at or below the smallest normal float32 is no support (mpm_grid_update.static.held): its
    # reciprocal is inf
    inverse = emit_recip_or(cx, total, op('gt', total, NODE_TINY), 0.)
    fraction = _scale(cx, effective, inverse)
    capacity = cx.select(active, op('mul', fields['mass'], fields['specific_heat']), 0.)
    share = _scale(cx, fraction, capacity)
    matches = []
    for node in range(grid.shape[0]):
        mask = cx.temp(particles, width)
        _issue(cx, 'match', mask, fields['node_index'], node)
        cx.issue('mul', mask, mask, support)
        matches.append(mask)
    grid_capacity = fields['grid_capacity'] = cx.temp(*grid.shape)
    _scatter(cx, grid_capacity, share, matches)
    # a node capacity at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal
    # is inf
    occupied = _positive(cx, grid_capacity, NODE_TINY)
    fixed = cx.select(fields['fixed'], occupied, 0.)
    source = cx.select(fixed, fields['fixed_temperature'], grid)
    samples = _gather(cx, source, matches)
    # the conduction stencil, as the reference's: the slots of occupied nodes, weights and gradients renormalised
    # over them (a particle's slot conduction sums to zero), no support where their total is at or below NODE_TINY
    conduct = op('mul', support, _gather(cx, occupied, matches))
    near = _sum(cx, cx.select(conduct, weight, 0.))
    near_inverse = emit_recip_or(cx, near, op('gt', near, NODE_TINY), 0.)
    near_fraction = _scale(cx, cx.select(conduct, weight, 0.), near_inverse)
    baseline = op('fill', total, 0.)
    gradients = []
    grad_sum = cx.temp(particles, 3)
    cx.issue('fill', grad_sum, grad_sum, 0.)
    for slot in reversed(range(width)):
        cx.issue('copy_if', baseline, samples.cols(slot), conduct.cols(slot))
    for slot in range(width):
        raw = _masked(cx, fields['weight_gradient'].cols(3 * slot, 3), conduct.cols(slot))
        gradients.append(raw)
        cx.issue('add', grad_sum, grad_sum, raw)
    gradient = fields['temperature_gradient'] = op('fill', grad_sum, 0.)
    for slot, raw in enumerate(gradients):
        correction = _scale(cx, grad_sum, near_fraction.cols(slot))
        cx.issue('sub', raw, raw, correction)
        _issue(cx, 'scale_rows', raw, raw, near_inverse)
        delta = op('sub', samples.cols(slot), baseline)
        cx.issue('add', gradient, gradient, _scale(cx, raw, delta))
    flux = fields['heat_flux'] = op('neg', _math.emit_mat_vec(cx, fields['conductivity_tensor'], gradient))
    volume = cx.select(active, fields['reference_volume'], 0.)
    scale = op('mul', op('mul_rows', volume, fields['dt']), ratio)
    local = fields['slot_conduction'] = cx.temp(particles, width)
    for slot, raw in enumerate(gradients):
        cx.issue('mul', local.cols(slot), scale, _math.emit_dot3(cx, raw, flux))
    internal = fields['conduction_heat'] = cx.temp(*grid.shape)
    _scatter(cx, internal, local, matches)
    reset = op('mul', grid_capacity, op('sub', source, grid))
    change = cx.select(fixed, reset, internal)
    fields['boundary_heat'] = op('sub', change, internal)
    grid_inverse = emit_recip_or(cx, grid_capacity, occupied, 0.)
    delta = op('mul', change, grid_inverse)
    moving = op('mask_bits', delta, 0x7fffffff)
    updated = cx.select(moving, op('add', source, delta), source)
    fields['grid_temperature_new'] = cx.select(fixed, source, updated)
    portion = op('mul', share, _gather(cx, grid_inverse, matches))
    heat = fields['slot_heat'] = op('mul', portion, _gather(cx, change, matches))
    net = fields['particle_heat'] = _sum(cx, heat)
    delta = op('mul', net, emit_recip_or(cx, capacity, active, 0.))
    initial = fields['temperature']
    fields['particle_temperature'] = cx.select(op('mask_bits', net, 0x7fffffff), op('add', initial, delta), initial)


def build(m=None, G=1, *, nnode, nparticle, nneighbor):
    sizes = nnode, nparticle, nneighbor
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('physical dimensions must be positive')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nnode=nnode, nparticle=nparticle, nneighbor=nneighbor))
    cx = _conv.Context(G)
    grid, scalar, stencil = (nnode, 1), (nparticle, 1), (nparticle, nneighbor)
    matrix = (nparticle, 9)
    tails = (grid, scalar, scalar, scalar, scalar, stencil, stencil, (nparticle, 3 * nneighbor), stencil,
             matrix, scalar, matrix, (nparticle, 3), (1, 1), grid, grid)
    integers = ('valid', 'node_index', 'neighbor_valid', 'fixed')
    for name, tail in zip(BINDING.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*tail, nl.int32 if name in integers else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(tails) + len(outputs)

    @nki.jit
    def kernel(grid_temperature, mass, specific_heat, temperature, valid, node_index, weight, weight_gradient,
               neighbor_valid, deformation_gradient, reference_volume, reference_axes, conductivity, dt,
               fixed, fixed_temperature):
        inputs = (grid_temperature, mass, specific_heat, temperature, valid, node_index, weight, weight_gradient,
                  neighbor_valid, deformation_gradient, reference_volume, reference_axes, conductivity, dt,
                  fixed, fixed_temperature)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(tails)], types)


def prepare(grid_temperature, mass, specific_heat, temperature, valid, node_index, weight,
            weight_gradient, neighbor_valid, deformation_gradient, reference_volume,
            reference_axes, conductivity, dt, *, fixed=None, fixed_temperature=None):
    """Pack only shapes and defaults; active slots must address existing nodes."""
    real = (mass, grid_temperature, specific_heat, temperature, weight, weight_gradient, deformation_gradient)
    if any(value.dtype != np.float32 for value in real):
        raise TypeError('expected float32 fields')
    if valid.dtype != bool or neighbor_valid.dtype != bool or node_index.dtype.kind not in 'iu':
        raise TypeError('expected boolean masks and integer node indices')
    if mass.ndim != 2 or grid_temperature.ndim != 2 or weight.ndim != 3:
        raise ValueError('expected batched grids, particles and slots')
    nenv, particles = mass.shape
    if (grid_temperature.shape[0] != nenv or not mass.shape == specific_heat.shape == temperature.shape == valid.shape
            or not weight.shape == node_index.shape == neighbor_valid.shape or weight.shape[:2] != mass.shape
            or weight_gradient.shape != (*weight.shape, 3) or deformation_gradient.shape != (*mass.shape, 3, 3)):
        raise ValueError('inconsistent field shapes')
    if fixed is None:
        if fixed_temperature is not None:
            raise ValueError('fixed_temperature requires fixed')
        fixed = np.zeros_like(grid_temperature, dtype=bool)
    if fixed.dtype != bool or fixed.shape != grid_temperature.shape:
        raise ValueError('expected boolean grid mask')
    if fixed_temperature is None:
        fixed_temperature = grid_temperature
    data = SimpleNamespace(nenv=nenv, grid_temperature=grid_temperature, mass=mass, specific_heat=specific_heat,
                           temperature=temperature, valid=valid, node_index=node_index, weight=weight,
                           weight_gradient=weight_gradient, neighbor_valid=neighbor_valid,
                           deformation_gradient=deformation_gradient, fixed=fixed,
                           reference_volume=np.broadcast_to(reference_volume, mass.shape),
                           reference_axes=np.broadcast_to(reference_axes, deformation_gradient.shape),
                           conductivity=np.broadcast_to(conductivity, (*mass.shape, 3)),
                           dt=np.broadcast_to(dt, (nenv,)),
                           fixed_temperature=np.broadcast_to(fixed_temperature, grid_temperature.shape))
    nodes, width = grid_temperature.shape[1], weight.shape[2]
    if not nodes or not particles or not width:
        for name in BINDING.reads:
            value = getattr(data, name)
            padding = [(0, 0)] + [(0, int(size == 0)) for size in value.shape[1:]]
            setattr(data, name, np.pad(value, padding))
    return data


def run(grid_temperature, mass, specific_heat, temperature, valid, node_index, weight,
        weight_gradient, neighbor_valid, deformation_gradient, reference_volume,
        reference_axes, conductivity, dt, *, fixed=None, fixed_temperature=None):
    """Run the directional heat float32 step on the NKI simulator for valid material inputs."""
    data = prepare(grid_temperature, mass, specific_heat, temperature, valid, node_index, weight,
                   weight_gradient, neighbor_valid, deformation_gradient, reference_volume,
                   reference_axes, conductivity, dt, fixed=fixed, fixed_temperature=fixed_temperature)
    kernel = build(nnode=data.grid_temperature.shape[1], nparticle=data.mass.shape[1], nneighbor=data.weight.shape[2])
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    grid, scalar, stencil = grid_temperature.shape, mass.shape, weight.shape
    matrix, vector = deformation_gradient.shape, (*scalar, 3)
    shapes = (matrix, matrix, vector, vector, grid, stencil, grid, grid, grid, stencil, scalar, scalar)
    results = []
    for index, shape in enumerate(shapes):
        if 0 in shape:
            results.append(np.empty(shape, np.float32))
        else:
            values = np.concatenate([batch[index] for batch in batches])[:data.nenv]
            results.append(values.reshape(shape))
    return DirectionalHeat(*results)
