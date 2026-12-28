"""Runtime two-phase MPM scatter, contact and PIC transfer on resident tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('mpm_multimaterial',
                  ('mass', 'velocity', 'material', 'node_index', 'weight', 'normal', 'friction',
                   'particle_valid', 'neighbor_valid'),
                  ('grid_mass', 'momentum', 'impulse', 'grid_velocity', 'particle_velocity'))


def _equal(cx, source, value):
    mask = cx.temp(*source.shape)
    cx.ops.append(('equal', mask.ref(), source.ref(), value))
    cx.instructions['Vector'] += 1
    return mask


def _reduce(cx, target, source):
    cx.ops.append(('particles', target.ref(), source.ref(), None))
    cx.instructions['Vector'] += 1


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, source, value = instruction
        if op == 'equal':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               op0=nl.equal, operand0=value, engine=nisa.vector_engine)
        elif op == 'particles':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    positive = cx.binary('greater', value, zero)
    cx.release(zero)
    return positive


def _links(cx):
    fields = cx.fields
    mass, weight = fields['mass'], fields['weight']
    active = _positive(cx, mass)
    cx.issue('mul', active, active, fields['particle_valid'])
    phases = [_equal(cx, fields['material'], phase) for phase in range(2)]
    for mask in phases:
        cx.issue('mul', mask, mask, active)
    cx.release(active)
    enabled = _positive(cx, weight)
    cx.issue('mul', enabled, enabled, fields['neighbor_valid'])
    valid_weight = cx.select(enabled, weight, 0.)
    cx.release(enabled)
    links = []
    for node in range(fields['grid_mass'].shape[0]):
        match = _equal(cx, fields['node_index'], node)
        selected = cx.select(match, valid_weight, 0.)
        cx.release(match)
        total = cx.temp(*mass.shape)
        cx.issue('sum_cols', total, selected)
        cx.release(selected)
        for mask in phases:
            links.append(cx.select(mask, total, 0.))
        cx.release(total)
    for tile in (*phases, valid_weight):
        cx.release(tile)
    return links


def _scatter(cx, links):
    fields = cx.fields
    for index, weight in enumerate(links):
        node, phase = divmod(index, 2)
        active = _positive(cx, weight)
        amount = cx.select(active, fields['mass'], 0.)
        cx.issue('mul', amount, amount, weight)
        _reduce(cx, fields['grid_mass'].rows(node, 1).cols(phase), amount)
        for axis in range(3):
            term = cx.select(active, fields['velocity'].cols(axis), 0.)
            cx.issue('mul', term, term, amount)
            _reduce(cx, fields['momentum'].rows(node, 1).cols(3 * phase + axis), term)
            cx.release(term)
        cx.release(amount)
        cx.release(active)


def _inverse_length(cx, vector):
    square = emit_dot3(cx, vector, vector)
    positive = _positive(cx, square)
    safe = cx.select(positive, square, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.issue('mul', inverse, inverse, positive)
    for tile in (square, positive, safe):
        cx.release(tile)
    return inverse


def _scale3(cx, dst, vector, factor):
    for axis in range(3):
        cx.issue('mul', dst.cols(axis), vector.cols(axis), factor)


def _contact(cx):
    fields = cx.fields
    mass, momentum = fields['grid_mass'], fields['momentum']
    impulse, grid = fields['impulse'], fields['grid_velocity']
    # a phase mass at or below the smallest normal float32 is absent (mpm_grid_update.static.held): its reciprocal is
    # inf; an absent phase's reciprocal is 0, so its velocity is 0 also where its momentum is not
    tiny = cx.binary('fill', mass, NODE_TINY)
    occupied = cx.binary('greater', mass, tiny)
    cx.release(tiny)
    inverse = emit_recip_or(cx, mass, occupied, 0., seed=lambda ctx, value: ctx.binary('recip_exact', value),
                            steps=0)
    for phase in range(2):
        _scale3(cx, grid.cols(3 * phase, 3), momentum.cols(3 * phase, 3), inverse.cols(phase))
    relative = cx.binary('sub', grid.cols(0, 3), grid.cols(3, 3))
    normal = fields['normal']
    length_inv = _inverse_length(cx, normal)
    direction = cx.temp(*normal.shape)
    _scale3(cx, direction, normal, length_inv)
    cx.release(length_inv)
    closing = emit_dot3(cx, relative, direction)
    hit = _positive(cx, closing)
    for phase in range(2):
        cx.issue('mul', hit, hit, occupied.cols(phase))
    cx.release(occupied)
    _scale3(cx, direction, direction, closing)
    cx.issue('sub', relative, relative, direction)
    fraction = _inverse_length(cx, relative)
    cx.issue('mul', closing, closing, fields['friction'])
    cx.issue('mul', fraction, fraction, closing)
    cx.release(closing)
    sliding = cx.binary('lt', fraction, 1.)
    capped = cx.select(sliding, fraction, 1.)
    cx.release(sliding)
    cx.release(fraction)
    _scale3(cx, relative, relative, capped)
    cx.release(capped)
    cx.issue('add', direction, direction, relative)
    cx.release(relative)

    first_heavier = cx.binary('greater', mass.cols(0), mass.cols(1))
    lighter = cx.select(first_heavier, mass.cols(1), mass.cols(0))
    ratio = cx.select(first_heavier, inverse.cols(0), inverse.cols(1))
    cx.release(first_heavier)
    cx.issue('mul', ratio, ratio, lighter)
    cx.issue('offset', ratio, ratio, 1.)
    reduced = emit_recip(cx, ratio)
    cx.release(ratio)
    cx.issue('mul', reduced, reduced, lighter)
    cx.release(lighter)
    _scale3(cx, direction, direction, reduced)
    cx.release(reduced)
    cx.issue('fill', impulse, impulse, 0.)
    for axis in range(3):
        cx.issue('copy_if', impulse.cols(3 + axis), direction.cols(axis), hit)
    cx.issue('scale', direction, direction, -1.)
    for axis in range(3):
        cx.issue('copy_if', impulse.cols(axis), direction.cols(axis), hit)
    cx.release(hit)
    cx.release(direction)
    cx.issue('add', grid, momentum, impulse)
    for phase in range(2):
        part = grid.cols(3 * phase, 3)
        _scale3(cx, part, part, inverse.cols(phase))
    cx.release(inverse)


def emit(cx):
    links = _links(cx)
    _scatter(cx, links)
    _contact(cx)
    result = cx.fields['particle_velocity']
    cx.issue('fill', result, result, 0.)
    for index, weight in enumerate(links):
        node, phase = divmod(index, 2)
        speed = cx.fields['grid_velocity'].rows(node, 1).cols(3 * phase, 3)
        for axis in range(3):
            term = cx.binary('mul_rows', weight, speed.cols(axis))
            cx.issue('add', result.cols(axis), result.cols(axis), term)
            cx.release(term)
        cx.release(weight)


def build(m=None, G=1, *, nparticle, nnode, nneighbor):
    """Specialize only the capacities; all nine inputs have an environment axis."""
    sizes = (nparticle, nnode, nneighbor)
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('particle, node and slot counts must be positive integers')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nparticle=nparticle, nnode=nnode, nneighbor=nneighbor))
    cx = _conv.Context(G)
    stencil = (nparticle, nneighbor)
    tails = ((nparticle, 1), (nparticle, 3), (nparticle, 1), stencil, stencil,
             (nnode, 3), (nnode, 1), (nparticle, 1), stencil,
             (nnode, 2), (nnode, 6), (nnode, 6), (nnode, 6), (nparticle, 3))
    for name, tail in zip(BINDING.reads + BINDING.writes, tails, strict=True):
        dtype = nl.int32 if name in ('material', 'node_index', 'particle_valid', 'neighbor_valid') else nl.float32
        cx.fields[name] = cx.temp(*tail, dtype)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(tails)

    @nki.jit
    def kernel(mass, velocity, material, node_index, weight, normal, friction, particle_valid, neighbor_valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (mass, velocity, material, node_index, weight, normal, friction, particle_valid, neighbor_valid)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in range(9, 14):
            target = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            outputs.append(target)
        return tuple(outputs)

    input_types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:9])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:9], input_types)
