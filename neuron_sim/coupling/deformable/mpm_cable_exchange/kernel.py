"""Two-way cable exchange with supplied stencils or a resident particle grid."""

from dataclasses import dataclass
from itertools import product
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.coupling.deformable.mpm_cloth_exchange import kernel as mpm_cloth_exchange
from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as mpm_grid_to_particle
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_dot3, emit_scale_add
from neuron_sim.coupling.deformable.mpm_cloth_exchange.kernel import _interpolate, _inverse, _scratch, _sum
from neuron_sim.mpm.core.mpm_particle_to_grid import Grid
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.coupling.deformable.mpm_cable_exchange.static import BINDING, TRANSFER_BINDING
from neuron_sim.types import make_data_class

TransferData = make_data_class(dict.fromkeys(TRANSFER_BINDING.reads + TRANSFER_BINDING.writes))


@dataclass(frozen=True)
class TransferModel(Grid):
    nnode: int
    edges: tuple
    sample_edge: tuple


def prepare(position, mass, velocity, valid, cable_position, cable_velocity, inv_mass, coordinate,
            coefficient, fixed=False, sample_valid=True, *, origin, spacing, grid_shape, edges, sample_edge):
    """Pack the transfer interface for build(model).simulate(data), broadcasting scalar ports."""
    count, particles = mass.shape
    nodes, samples, grid = cable_position.shape[1], len(sample_edge), prod(grid_shape)
    model = TransferModel(particles, origin, spacing, grid_shape, nodes, edges, sample_edge)
    fields = dict(position=position, mass=mass, velocity=velocity, valid=valid, cable_position=cable_position,
                  cable_velocity=cable_velocity)
    if position.shape != (count, particles, 3) or velocity.shape != position.shape or valid.shape != mass.shape:
        raise ValueError('inconsistent particle shapes')
    if cable_position.shape != (count, nodes, 3) or cable_velocity.shape != cable_position.shape:
        raise ValueError('inconsistent cable shapes')
    for name, value, size in (('fixed', fixed, nodes), ('sample_valid', sample_valid, samples)):
        fields[name] = np.broadcast_to(value, (count, size))
    if any(fields[name].dtype != np.bool_ for name in ('fixed', 'valid', 'sample_valid')):
        raise TypeError('expected boolean masks')
    for name, value, size in (('inv_mass', inv_mass, nodes), ('coordinate', coordinate, samples),
                              ('coefficient', coefficient, samples)):
        fields[name] = np.broadcast_to(np.asarray(value, np.float32), (count, size))
    tails = ((samples, 3),) * 4 + ((grid,),) + ((grid, 3),) * 3 + ((nodes, 3),) * 3 + ((particles, 3),)
    for name, tail in zip(TRANSFER_BINDING.writes, tails, strict=True):
        if name not in fields:
            fields[name] = np.empty((count, *tail), np.float32)
    return model, TransferData(count, np.float32, **fields)


def _positive(cx, value, floor=0.):
    zero = cx.binary('fill', value, floor)
    mask = cx.binary('greater', value, zero)
    cx.release(zero)
    return mask


def _inverse_norm(cx, vector):
    squared = emit_dot3(cx, vector, vector)
    active = _positive(cx, squared)
    safe = cx.select(active, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    _release(cx, squared, safe)
    return inverse, active


def _drag(cx, component, gain, limit):
    inverse, active = _inverse_norm(cx, component)
    cap = cx.binary('mul', limit, inverse)
    clipped = cx.binary('greater', gain, cap)
    cx.issue('mul', clipped, clipped, active)
    factor = cx.select(clipped, cap, gain)
    result = _scale(cx, factor, component)
    _release(cx, inverse, active, cap, clipped, factor)
    return result


def _gather(cx, source, index):
    nodes = source.shape[0]
    table = cx.temp(nodes + 1, 1)
    cx.issue('copy', table.rows(0, nodes), source)
    padding = table.rows(nodes, 1)
    cx.issue('fill', padding, padding, 0.)
    result = cx.temp(*index.shape)
    cx.ops.append(('gather', result.ref(), table.ref(), index.ref()))
    cx.instructions['GpSimd'] += cx.G
    cx.release(table)
    return result


def _stencil(cx, active, speed):
    fields = cx.fields
    weight = fields['weight']
    samples, width = weight.shape
    enabled = cx.select(fields['neighbor_valid'], weight, 0.)
    positive = _positive(cx, enabled)
    for slot in range(width):
        cx.issue('mul', positive.cols(slot), positive.cols(slot), active)
    index = cx.temp(samples, width, nl.int32)
    cx.issue('fill', index, index, fields['grid_mass'].shape[0])
    cx.issue('copy_if', index, fields['node_index'], positive)
    _release(cx, positive, enabled)
    mass = _gather(cx, fields['grid_mass'], index)
    # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    occupied = _positive(cx, mass, NODE_TINY)
    share = cx.select(occupied, weight, 0.)
    total = cx.binary('copy', share.cols(0))
    for slot in range(1, width):
        cx.issue('add', total, total, share.cols(slot))
    supported = _positive(cx, total)
    inverse = emit_recip_or(cx, total, supported, 0.)
    for slot in range(width):
        cx.issue('mul', share.cols(slot), share.cols(slot), inverse)
    _release(cx, mass, total, inverse)
    relative = cx.temp(samples, 3)
    material = cx.temp(samples, 3)
    for axis in range(3):
        values = _gather(cx, fields['grid_velocity'].cols(axis), index)
        for slot in range(width):
            cx.issue('sub', values.cols(slot), values.cols(slot), speed.cols(axis))
        slip = cx.select(occupied, values, 0.)
        cx.issue('mul', slip, slip, share)
        component = relative.cols(axis)
        cx.issue('copy', component, slip.cols(0))
        for slot in range(1, width):
            cx.issue('add', component, component, slip.cols(slot))
        combined = cx.binary('add', speed.cols(axis), component)
        cx.issue('fill', material.cols(axis), component, 0.)
        cx.issue('copy_if', material.cols(axis), combined, supported)
        _release(cx, combined, slip, values)
    _release(cx, occupied, supported)
    fields['material_velocity'] = material
    return relative, share, index


def _deposit(cx, index, share, impulse):
    grid = cx.temp(*cx.fields['grid_velocity'].shape)
    amounts = []
    for axis in range(3):
        amount = cx.temp(*share.shape)
        for slot in range(share.shape[1]):
            cx.issue('mul', amount.cols(slot), share.cols(slot), impulse.cols(axis))
        cx.issue('neg', amount, amount)
        amounts.append(amount)
    owner = cx.temp(*share.shape, nl.int32)
    for node in range(grid.shape[0]):
        cx.ops.append(('owner', owner.ref(), index.ref(), node))
        cx.instructions['Vector'] += 1
        for axis, amount in enumerate(amounts):
            terms = cx.select(owner, amount, 0.)
            cx.ops.append(('deposit', grid.rows(node, 1).cols(axis).ref(), terms.ref(), None))
            cx.instructions['Vector'] += 1
            cx.release(terms)
    _release(cx, owner, *amounts)
    return grid


def _commit(cx, name, impulse, inverse, free):
    original = cx.fields[name]
    updated = emit_scale_add(cx, original, inverse, impulse)
    result = cx.binary('copy', original)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), updated.cols(axis), free)
    cx.release(updated)
    cx.fields[name] = result


def emit(cx, start, end):
    fields = cx.fields
    fraction = fields['coordinate']
    for name in ('position', 'velocity'):
        first = _conv.gather_static(cx, fields[name], start)
        delta = _conv.gather_static(cx, fields[name], end)
        cx.issue('sub', delta, delta, first)
        fields['sample_' + name] = emit_scale_add(cx, first, fraction, delta)
        cx.release(first)
        if name == 'position':
            segment = delta
        else:
            cx.release(delta)
    inverse, active = _inverse_norm(cx, segment)
    direction = _scale(cx, inverse, segment)
    _release(cx, inverse, segment)
    enabled = cx.select(fields['sample_valid'], active, 0.)
    relative, share, index = _stencil(cx, enabled, fields['sample_velocity'])
    _release(cx, active, enabled)
    rate = emit_dot3(cx, relative, direction)
    axial = _scale(cx, rate, direction)
    transverse = cx.binary('sub', relative, axial)
    _release(cx, relative, direction, rate)
    impulse = _drag(cx, axial, fields['axial_gain'], fields['axial_limit'])
    lateral = _drag(cx, transverse, fields['transverse_gain'], fields['transverse_limit'])
    cx.issue('add', impulse, impulse, lateral)
    _release(cx, lateral, axial, transverse)
    fields['sample_impulse'] = impulse
    grid = fields['grid_impulse'] = _deposit(cx, index, share, impulse)
    _release(cx, index, share)
    load = fields['node_impulse'] = cx.binary('fill', fields['velocity'], 0.)
    complement = cx.binary('fill', fraction, 1.)
    cx.issue('sub', complement, complement, fraction)
    for nodes, factor in ((start, complement), (end, fraction)):
        part = _scale(cx, factor, impulse)
        _conv.scatter_add_static(cx, load, nodes, part)
        cx.release(part)
    cx.release(complement)
    live = _positive(cx, fields['grid_mass'], NODE_TINY)
    inverse = emit_recip_or(cx, fields['grid_mass'], live, 0.)
    _commit(cx, 'grid_velocity', grid, inverse, live)
    _release(cx, inverse, live)
    movable = _positive(cx, fields['inv_mass'])
    zero = cx.binary('fill', movable, 0.)
    cx.issue('copy_if', movable, zero, fields['fixed'])
    reaction = fields['reaction'] = cx.binary('neg', load)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), zero, movable)
    _commit(cx, 'velocity', load, fields['inv_mass'], movable)
    _release(cx, movable, zero)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, source, value = instruction
        if kind == 'owner':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               op0=nl.equal, operand0=value, engine=nisa.vector_engine)
        elif kind == 'deposit':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        else:
            mpm_grid_to_particle.execute_ops(slots, (instruction,))


def build(m, G=1):
    """Use nnode, edges, sample_edge with either nparticle/origin/spacing/grid_shape or ngrid/nneighbor."""
    if hasattr(m, 'cache'):
        return m.cache((__name__, G), lambda: _build(m, G))
    return _build(m, G)


def _build(m, G):
    endpoints = _topology(m)
    if hasattr(m, 'grid_shape'):
        return _build_transfer(m, G, endpoints)
    if min(m.ngrid, m.nneighbor) < 1:
        raise ValueError('expected positive grid and stencil sizes')
    return _build_exchange(m, G, endpoints)


def _topology(m):
    edges, samples = np.asarray(m.edges), np.asarray(m.sample_edge)
    if edges.ndim != 2 or edges.shape[1] != 2 or samples.ndim != 1 or not len(samples):
        raise ValueError('expected edge pairs and a nonempty sample list')
    if edges.dtype.kind not in 'iu' or samples.dtype.kind not in 'iu':
        raise TypeError('expected integer topology')
    if not all(0 <= node < m.nnode for node in edges.flat) or not all(0 <= edge < len(edges) for edge in samples):
        raise IndexError('invalid cable topology')
    return edges[samples]


def _build_exchange(m, G, endpoints):
    cx = _conv.Context(G)
    scalar = (len(endpoints), 1)
    stencil = (len(endpoints), m.nneighbor)
    tails = ((m.nnode, 3), (m.nnode, 3), (m.nnode, 1), scalar, (m.ngrid, 1), (m.ngrid, 3),
             stencil, stencil, stencil, scalar, scalar, scalar, scalar, (m.nnode, 1), scalar)
    integers = ('node_index', 'neighbor_valid', 'fixed', 'sample_valid')
    for name, tail in zip(BINDING.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*tail, nl.int32 if name in integers else nl.float32)
    emit(cx, *endpoints.T)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(tails) + len(outputs)

    @nki.jit
    def kernel(position, velocity, inv_mass, coordinate, grid_mass, grid_velocity, node_index, weight,
               neighbor_valid, axial_gain, transverse_gain, axial_limit, transverse_limit, fixed, sample_valid):
        inputs = (position, velocity, inv_mass, coordinate, grid_mass, grid_velocity, node_index, weight,
                  neighbor_valid, axial_gain, transverse_gain, axial_limit, transverse_limit, fixed, sample_valid)
        slots = [nl.ndarray(shape, types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        results = []
        for num in outputs:
            result = nl.ndarray(shapes[num], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[num])
            results.append(result)
        return tuple(results)

    dtypes = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(tails)], dtypes)


def _weights(cx, point, enabled, coords, axes):
    """Evaluate the closed-grid trilinear stencil in z-fastest node order."""
    active = cx.binary('copy', enabled)
    weights = cx.temp(coords.shape[0], 1)
    with _scratch(cx):
        for axis, (_, start, _, upper) in enumerate(axes):
            for op, bound in (('ge', start), ('le', upper)):
                cx.issue('mul', active, active, cx.binary(op, point.cols(axis), bound))
        ones = cx.binary('fill', weights, 1.)
        cx.issue('mul_rows', weights, ones, active)
        for axis, (count, start, step, upper) in enumerate(axes):
            with _scratch(cx):
                value = point.cols(axis)
                coord = cx.select(active, value, start)
                cx.issue('offset', coord, coord, -start)
                cx.issue('scale', coord, coord, 1. / step)
                last = cx.binary('fill', coord, float(count - 1))
                cx.issue('copy_if', coord, last, cx.binary('ge', value, upper))
                expanded = cx.binary('mul_rows', ones, coord)
                node = coords.cols(axis)
                rising = cx.binary('sub', expanded, cx.binary('offset', node, -1.))
                falling = cx.binary('sub', ones, cx.binary('sub', expanded, node))
                hat = cx.select(cx.binary('greater', node, expanded), rising, falling)
                cx.issue('mul', weights, weights, cx.select(_positive(cx, hat), hat, 0.))
    return weights, active


def _particles(cx, coords, axes):
    fields = cx.fields
    mass, momentum = fields['grid_mass'], fields['grid_momentum']
    stencils = []
    for particle in range(fields['position'].shape[0]):
        weights, active = _weights(cx, fields['position'].rows(particle, 1), fields['valid'].rows(particle, 1),
                                   coords, axes)
        stencils.append(weights)
        with _scratch(cx):
            amount = cx.binary('mul_rows', weights, cx.select(active, fields['mass'].rows(particle, 1), 0.))
            cx.issue('add', mass, mass, amount)
            for axis in range(3):
                speed = cx.select(active, fields['velocity'].rows(particle, 1).cols(axis), 0.)
                dest = momentum.cols(axis)
                cx.issue('add', dest, dest, cx.binary('mul_rows', amount, speed))
        cx.release(active)
    return stencils


def _sample(cx, sample, nodes, coords, axes, occupied, grid_inv, inverse):
    fields = cx.fields
    point, speed, material, impulse = (fields[name].rows(sample, 1) for name in TRANSFER_BINDING.writes[:4])
    alpha = fields['coordinate'].rows(sample, 1)
    for name, target in (('cable_position', point), ('cable_velocity', speed)):
        first, last = (fields[name].rows(node, 1) for node in nodes)
        delta = cx.binary('sub', last, first)
        cx.issue('copy', target, emit_scale_add(cx, first, alpha, delta))
        if name == 'cable_position':
            length = cx.temp(1, 1)
            cx.issue('sum_cols', length, cx.binary('abs', delta))
    enabled = cx.select(fields['sample_valid'].rows(sample, 1), _positive(cx, length), 0.)
    weights, _ = _weights(cx, point, enabled, coords, axes)
    cx.issue('mul', weights, weights, occupied)
    shape = tuple(spec[0] for spec in axes)
    total = _sum(cx, weights, shape)
    supported = _positive(cx, total)
    cx.issue('mul_rows', weights, weights, _inverse(cx, total, supported))
    scaled = cx.binary('mul', weights, grid_inv)
    mobility = _sum(cx, cx.binary('mul', weights, scaled), shape)
    portions = (cx.binary('sub', cx.binary('fill', alpha, 1.), alpha), alpha)
    ends = [(node, part, inverse.rows(node, 1)) for node, part in zip(nodes, portions, strict=True)]
    terms = [cx.binary('mul', cx.binary('mul', part), inv) for _, part, inv in ends]
    cx.issue('add', mobility, mobility, cx.binary('add', *terms))
    effective = _inverse(cx, mobility, supported)
    grid = fields['grid_velocity']
    for axis in range(3):
        with _scratch(cx):
            difference = cx.temp(*weights.shape)
            cx.ops.append(('relative', difference.ref(), grid.cols(axis).ref(), speed.cols(axis).ref()))
            cx.instructions['Vector'] += 1
            slip = _interpolate(cx, weights, difference)
            value = cx.binary('add', speed.cols(axis), slip)
            cx.issue('copy', material.cols(axis), cx.select(supported, value, 0.))
            gain = fields['coefficient'].rows(sample, 1)
            component = impulse.cols(axis)
            cx.issue('mul', component, cx.binary('mul', gain, slip), effective)
            for target, factor in ((fields['grid_impulse'], weights), (grid, scaled)):
                dest = target.cols(axis)
                cx.issue('sub', dest, dest, cx.binary('mul_rows', factor, component))
    for node, part, inv in ends:
        load = fields['node_impulse'].rows(node, 1)
        change = _scale(cx, part, impulse)
        cx.issue('add', load, load, change)
        velocity = fields['cable_velocity'].rows(node, 1)
        cx.issue('copy', velocity, emit_scale_add(cx, velocity, inv, change))


def emit_transfer(cx, endpoints, coords, axes):
    """Build the grid, apply ordered impulses and gather final PIC velocities once."""
    fields = cx.fields
    for name in ('grid_mass', 'grid_momentum', 'grid_impulse', 'node_impulse'):
        cx.issue('fill', fields[name], fields[name], 0.)
    stencils = _particles(cx, coords, axes)
    occupied = _positive(cx, fields['grid_mass'], NODE_TINY)
    grid_inv = _inverse(cx, fields['grid_mass'], occupied)
    grid = fields['grid_velocity'] = _scale(cx, grid_inv, fields['grid_momentum'])
    fields['cable_velocity'] = cx.binary('copy', fields['cable_velocity'])
    inverse = cx.binary('copy', fields['inv_mass'])
    zero = cx.binary('fill', inverse, 0.)
    cx.issue('copy_if', inverse, zero, fields['fixed'])
    for sample, nodes in enumerate(endpoints):
        with _scratch(cx):
            _sample(cx, sample, tuple(map(int, nodes)), coords, axes, occupied, grid_inv, inverse)
    reaction = fields['reaction'] = cx.binary('neg', fields['node_impulse'])
    free = _positive(cx, inverse)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), zero, free)
        for particle, weights in enumerate(stencils):
            value = _interpolate(cx, weights, grid.cols(axis))
            cx.issue('copy', fields['particle_velocity'].rows(particle, 1).cols(axis), value)
            cx.release(value)
    _release(cx, *stencils, occupied, grid_inv, inverse, zero, free)


def _build_transfer(model, G, endpoints):
    particles, nodes, samples = model.nparticle, model.nnode, len(endpoints)
    if particles < 1:
        raise ValueError('expected a positive particle count')
    axes = Grid(particles, model.origin, model.spacing, model.grid_shape).axes()
    grid = prod(axis[0] for axis in axes)
    binding = TRANSFER_BINDING
    cx = _conv.Context(G)
    tails = ((particles, 3), (particles, 1), (particles, 3), (particles, 1), (nodes, 3), (nodes, 3),
             (nodes, 1), (samples, 1), (samples, 1), (nodes, 1), (samples, 1))
    integers = ('valid', 'fixed', 'sample_valid')
    for name, tail in zip(binding.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*tail, nl.int32 if name in integers else nl.float32)
    for name in binding.writes[:4]:
        cx.fields[name] = cx.temp(samples, 3)
    cx.fields.update(grid_mass=cx.temp(grid, 1), grid_momentum=cx.temp(grid, 3), grid_impulse=cx.temp(grid, 3),
                     node_impulse=cx.temp(nodes, 3), particle_velocity=cx.temp(particles, 3))
    coords = cx.temp(grid, 3)
    indices = np.array(list(product(*(range(axis[0]) for axis in axes))), np.float32)
    slot = coords.slot
    constant = np.broadcast_to(indices, cx.shapes[slot]).copy()
    emit_transfer(cx, endpoints, coords, axes)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in binding.writes)
    cx.instructions['DMA'] += len(tails) + 1 + len(outputs)

    @nki.jit
    def kernel(position, mass, velocity, valid, cable_position, cable_velocity, inv_mass, coordinate,
               coefficient, fixed, sample_valid):
        inputs = (position, mass, velocity, valid, cable_position, cable_velocity, inv_mass, coordinate,
                  coefficient, fixed, sample_valid)
        slots = [nl.ndarray(shape, types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[num], src=source)
        nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(constant))
        mpm_cloth_exchange._execute(slots, ops)
        results = []
        for num in outputs:
            result = nl.ndarray(shapes[num], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[num])
            results.append(result)
        return tuple(results)

    dtypes = tuple(np.int32 if name in integers else np.float32 for name in binding.reads)
    return _conv.Kernel(binding.segment, binding.reads, binding.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(tails)], dtypes)
