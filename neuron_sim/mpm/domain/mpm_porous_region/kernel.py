"""Moving, oriented MPM drag regions with resident grid-to-particle transfer."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as pic
from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('mpm_porous_region', (
    'position', 'mass', 'momentum', 'center', 'half_extent', 'rotation', 'region_velocity',
    'drag', 'enabled', 'time', 'dt', 'node_index', 'weight', 'particle_valid', 'neighbor_valid',
), ('updated', 'grid_velocity', 'impulse', 'reaction', 'dissipation', 'particle_velocity'))


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)


def _expand(cx, row, nodes):
    result = cx.temp(nodes, row.shape[1])
    cx.ops.append(('expand', result.ref(), row.ref(), None))
    cx.instructions['Vector'] += 1
    return result


def _sum_nodes(cx, destination, values):
    cx.ops.append(('sum_nodes', destination.ref(), values.ref(), None))
    cx.instructions['Vector'] += 1
    cx.release(values)


def _region(cx, index, occupied):
    fields = cx.fields
    mass, velocity, updated = (fields[name] for name in ('mass', 'grid_velocity', 'updated'))
    nodes = mass.shape[0]

    def row(name):
        return fields[name].rows(index, 1)

    frame = _expand(cx, row('rotation'), nodes)
    medium = row('region_velocity')
    origin = _math.emit_scale_add(cx, row('center'), fields['time'], medium)
    offset = _expand(cx, origin, nodes)
    cx.release(origin)
    cx.issue('sub', offset, fields['position'], offset)
    local = _math.emit_mat_t_vec(cx, frame, offset)
    cx.release(offset)
    cx.issue('abs', local, local)
    extent = _expand(cx, row('half_extent'), nodes)
    outside = cx.binary('greater', local, extent)
    cx.release(local)
    cx.release(extent)
    misses = cx.temp(nodes, 1)
    cx.issue('sum_cols', misses, outside)
    cx.release(outside)
    inside = cx.binary('lt', misses, 1.)
    cx.release(misses)
    cx.issue('mul', inside, inside, occupied)
    active = cx.temp(1, 1)
    cx.issue('sum_cols', active, row('drag'))
    cx.issue('le', active, active, 0.)
    step = cx.select(row('enabled'), fields['dt'], 0.)
    cx.issue('le', step, step, 0.)
    cx.issue('add', active, active, step)
    cx.release(step)
    cx.issue('lt', active, active, 1.)
    cx.issue('mul_rows', inside, inside, active)
    cx.release(active)

    relative = _expand(cx, medium, nodes)
    cx.issue('sub', relative, velocity, relative)
    before = _math.emit_mat_t_vec(cx, frame, relative)
    cx.release(relative)
    strength = cx.temp(1, 3)
    for axis in range(3):
        cx.issue('mul', strength.cols(axis), row('drag').cols(axis), fields['dt'])
    denominator = cx.binary('offset', strength, 1.)
    inverse = _inverse(cx, denominator)
    cx.release(denominator)
    finite = cx.binary('lt', strength, float('inf'))
    safe = cx.select(finite, strength, 0.)
    cx.release(strength)
    cx.issue('mul', safe, safe, inverse)
    cx.release(inverse)
    fraction = cx.select(finite, safe, 1.)
    cx.release(safe)
    cx.release(finite)
    lost = cx.binary('mul_rows', before, fraction)
    cx.release(fraction)
    cx.issue('scale', before, before, 2.)
    cx.issue('sub', before, before, lost)
    energy = _math.emit_dot3(cx, lost, before)
    cx.release(before)
    cx.issue('mul', energy, energy, mass)
    cx.issue('scale', energy, energy, .5)
    _sum_nodes(cx, row('dissipation'), cx.select(inside, energy, 0.))
    cx.release(energy)

    change = _math.emit_mat_vec(cx, frame, lost)
    cx.release(frame)
    cx.release(lost)
    for axis in range(3):
        speed, old = velocity.cols(axis), updated.cols(axis)
        delta = cx.select(inside, change.cols(axis), 0.)
        nonzero = cx.binary('mask_bits', delta, 0x7fffffff)
        cx.issue('sub', speed, speed, delta)
        cx.release(delta)
        new = cx.binary('mul', speed, mass)
        difference = cx.binary('sub', old, new)
        _sum_nodes(cx, row('reaction').cols(axis), cx.select(nonzero, difference, 0.))
        cx.release(difference)
        cx.issue('copy_if', old, new, nonzero)
        cx.release(new)
        cx.release(nonzero)
    cx.release(change)
    cx.release(inside)


def emit(cx):
    fields = cx.fields
    mass, momentum = fields['mass'], fields['momentum']
    cx.issue('copy', fields['updated'], momentum)
    # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    tiny = cx.binary('fill', mass, NODE_TINY)
    occupied = cx.binary('greater', mass, tiny)
    cx.release(tiny)
    safe = cx.select(occupied, mass, 1.)
    inverse = _inverse(cx, safe)
    cx.release(safe)
    for axis in range(3):
        component = cx.select(occupied, momentum.cols(axis), 0.)
        cx.issue('mul', fields['grid_velocity'].cols(axis), component, inverse)
        cx.release(component)
    cx.release(inverse)
    for index in range(fields['enabled'].shape[0]):
        _region(cx, index, occupied)
    for axis in range(3):
        delta = cx.binary('sub', fields['updated'].cols(axis), momentum.cols(axis))
        output = fields['impulse'].cols(axis)
        cx.issue('fill', output, output, 0.)
        cx.issue('copy_if', output, delta, occupied)
        cx.release(delta)
    cx.release(occupied)
    pic.emit(cx)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, target, source, _ = instruction
        if kind == 'expand':
            dest = _conv._view(slots, target)
            nisa.tensor_copy(dst=dest, src=_conv._view(slots, source).broadcast(2, dest.shape[2]),
                             engine=nisa.vector_engine)
        elif kind == 'sum_nodes':
            nisa.tensor_reduce(dst=_conv._view(slots, target), data=_conv._view(slots, source),
                               axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        else:
            pic.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nnode, nregion, nparticle, nneighbor):
    """Specialize dimensions only. Supply time and dt replicated per environment."""
    sizes = (nnode, nregion, nparticle, nneighbor)
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive integer dimensions')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nnode=nnode, nregion=nregion,
                                                          nparticle=nparticle, nneighbor=nneighbor))
    cx = _conv.Context(G)
    grid, region, stencil = (nnode, 3), (nregion, 3), (nparticle, nneighbor)
    tails = (grid, (nnode, 1), grid, region, region, (nregion, 9), region, region, (nregion, 1),
             (1, 1), (1, 1), stencil, stencil, (nparticle, 1), stencil)
    integers = ('enabled', 'node_index', 'particle_valid', 'neighbor_valid')
    for name, tail in zip(BINDING.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*tail, dtype=nl.int32 if name in integers else nl.float32)
    outputs = (grid, grid, grid, region, (nregion, 1), (nparticle, 3))
    for name, tail in zip(BINDING.writes, outputs, strict=True):
        cx.fields[name] = cx.temp(*tail)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    results = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(tails) + len(results)

    @nki.jit
    def kernel(position, mass, momentum, center, half_extent, rotation, region_velocity, drag, enabled,
               time, dt, node_index, weight, particle_valid, neighbor_valid):
        sources = (position, mass, momentum, center, half_extent, rotation, region_velocity, drag, enabled,
                   time, dt, node_index, weight, particle_valid, neighbor_valid)
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(sources):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        out = [nl.ndarray(shapes[num], dtype=nl.float32, buffer=nl.shared_hbm) for num in results]
        for index, num in enumerate(results):
            nisa.dma_copy(dst=out[index], src=slots[num])
        return tuple(out)

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(tails)], types)
