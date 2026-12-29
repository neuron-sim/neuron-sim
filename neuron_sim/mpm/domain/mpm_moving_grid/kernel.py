"""Quadratic APIC in two runtime frames, packed as origin, wxyz, velocity, omega."""

from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding(
    'mpm_moving_grid', ('position', 'mass', 'velocity', 'affine', 'valid', 'frame', 'frame_out', 'dt'),
    ('local_position', 'relative_velocity', 'relative_affine', 'node_index', 'neighbor_valid', 'weight_sum',
     'weight', 'status', 'updated', 'grid_mass', 'grid_momentum', 'grid_velocity', 'relative_velocity_new',
     'relative_affine_new', 'local_position_new', 'particle_position', 'particle_velocity_new', 'particle_affine_new'))
_INTEGER = {'valid', 'node_index', 'neighbor_valid', 'status', 'updated'}


@dataclass(frozen=True)
class Grid:
    nparticle: int
    spacing: float | tuple
    grid_shape: tuple


def pack_frame(frame, nenv):
    """Broadcast shared frame fields without evaluating the coordinate transform."""
    return np.concatenate([np.broadcast_to(np.asarray(value, np.float32), (nenv, width))
                           for value, width in zip(frame, (3, 4, 3, 3), strict=True)], axis=1)


def _issue(cx, kind, target, source, arg=None):
    cx.ops.append((kind, target.ref(), source.ref(), arg))
    if kind == 'gather':
        cx.instructions['GpSimd'] += cx.G
    else:
        cx.instructions['Vector'] += 1


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, source, arg = instruction
        if kind == 'expand':
            target, value = _conv._view(slots, dest), _conv._view(slots, source)
            if value.shape[2] != target.shape[2]:
                value = value.broadcast(2, target.shape[2])
            if value.shape[3] != target.shape[3]:
                value = value.broadcast(3, target.shape[3])
            nisa.tensor_copy(dst=target, src=value, engine=nisa.vector_engine)
        elif kind == 'match':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               op0=nl.equal, operand0=arg, engine=nisa.vector_engine)
        elif kind == 'deposit':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               op=nl.add, axis=(2, 3), engine=nisa.vector_engine)
        elif kind == 'gather':
            target, table, keys = (_conv._view(slots, ref) for ref in (dest, source, arg))
            for group in range(target.shape[1]):
                nisa.nc_n_gather(dst=target[:, group, :, :], data=table[:, group, :, 0],
                                 indices=keys[:, group, :, :].view(nl.uint32))
        else:
            _conv.execute_ops(slots, (instruction,))


def _expand(cx, value, rows, width):
    result = cx.temp(rows, width)
    _issue(cx, 'expand', result, value)
    return result


def _sum(cx, value):
    result = cx.temp(value.shape[0], 1)
    cx.issue('sum_cols', result, value)
    return result


def _positive(cx, value, floor=0.):
    zero = cx.binary('fill', value, floor)
    mask = cx.binary('greater', value, zero)
    cx.release(zero)
    return mask


def _held(cx, mass):
    """Nodes above the smallest normal float32 (``mpm_grid_update.static.held``); the others are empty, as the
    reciprocal of a subnormal mass is inf."""
    return _positive(cx, mass, NODE_TINY)


def _live(cx):
    return set(range(len(cx.shapes))) - cx.free


def _retain(cx, borrowed, *tiles):
    for slot in _live(cx) - borrowed - {tile.slot for tile in tiles}:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _frame(cx, name):
    count = cx.fields['mass'].shape[0]
    packed = cx.fields[name]
    quat = packed.cols(3, 4)
    inverse = emit_rsqrt(cx, _sum(cx, cx.binary('mul', quat, quat)))
    rotation = _math.emit_quat_to_mat(cx, _math._scale(cx, inverse, quat))
    spin = cx.temp(1, 9)
    cx.issue('fill', spin, spin, 0.)
    for axis in range(3):
        head, tail = (axis + 1) % 3, (axis + 2) % 3
        cx.issue('copy', spin.cols(3 * tail + head), packed.cols(10 + axis))
        cx.issue('neg', spin.cols(3 * head + tail), packed.cols(10 + axis))
    return tuple(_expand(cx, value, count, value.shape[1])
                 for value in (packed.cols(0, 3), rotation, packed.cols(7, 3), spin))


def _local(cx):
    fields = cx.fields
    origin, rotation, speed, spin = _frame(cx, 'frame')
    active = cx.binary('mul', cx.binary('copy', fields['valid']), _positive(cx, fields['mass']))
    mask = _expand(cx, active, active.shape[0], 3)
    arm = cx.binary('sub', cx.select(mask, fields['position'], origin), origin)
    slip = cx.binary('sub', cx.select(mask, fields['velocity'], speed), speed)
    cx.issue('sub', slip, slip, _math.emit_mat_vec(cx, spin, arm))
    gradient = cx.select(_expand(cx, active, active.shape[0], 9), fields['affine'], spin)
    cx.issue('sub', gradient, gradient, spin)
    inverse = _math.emit_mat_t(cx, rotation)
    cx.issue('copy', fields['local_position'], _math.emit_mat_vec(cx, inverse, arm))
    cx.issue('copy', fields['relative_velocity'], _math.emit_mat_vec(cx, inverse, slip))
    rotated = _math.emit_mat_mat(cx, _math.emit_mat_mat(cx, inverse, gradient), rotation)
    cx.issue('copy', fields['relative_affine'], rotated)
    return active


def _axis(cx, position, active, size, step, offset):
    borrowed = _live(cx)
    count = position.shape[0]
    coord = cx.binary('scale', position, 1. / step)
    overlap = cx.binary('mul', cx.binary('ge', coord, -1.5), cx.binary('lt', coord, size + .5))
    cx.issue('mul', overlap, overlap, active)
    coord = cx.select(overlap, coord, 0.)
    shifted = cx.binary('offset', coord, -.5)
    rounded = cx.temp(count, 1, nl.int32)
    cx.issue('copy', rounded, shifted)
    base = cx.binary('copy', rounded)
    cx.issue('sub', base, base, cx.binary('greater', base, shifted))
    nodes = cx.binary('add', _expand(cx, base, count, 27), offset)
    inside = cx.binary('mul', cx.binary('ge', nodes, 0.), cx.binary('lt', nodes, float(size)))
    cx.issue('mul', inside, inside, _expand(cx, overlap, count, 27))
    delta = cx.binary('sub', coord, cx.binary('offset', base, 1.))
    middle = cx.binary('offset', cx.binary('neg', cx.binary('mul', delta, delta)), .75)
    basis = _expand(cx, middle, count, 27)
    for side, distance in ((0., cx.binary('offset', cx.binary('neg', delta), .5)),
                           (2., cx.binary('offset', delta, .5))):
        factor = cx.binary('scale', cx.binary('mul', distance, distance), .5)
        mask = cx.temp(count, 27)
        _issue(cx, 'match', mask, offset, side)
        cx.issue('copy_if', basis, _expand(cx, factor, count, 27), mask)
    displacement = cx.binary('sub', cx.binary('scale', nodes, step), _expand(cx, position, count, 27))
    _retain(cx, borrowed, nodes, inside, basis, displacement)
    return nodes, inside, basis, displacement


def _stencil(cx, active, shape, spacing, offsets):
    fields = cx.fields
    count = active.shape[0]
    delta = []
    for axis, (size, step, offset) in enumerate(zip(shape, spacing, offsets, strict=True)):
        nodes, valid, basis, distance = _axis(cx, fields['local_position'].cols(axis), active, size, step, offset)
        delta.append(distance)
        if axis == 0:
            index, inside, weight = nodes, valid, basis
        else:
            cx.issue('scale', index, index, float(size))
            cx.issue('add', index, index, nodes)
            cx.issue('mul', inside, inside, valid)
            cx.issue('mul', weight, weight, basis)
            for tile in (nodes, valid, basis):
                cx.release(tile)
    index = cx.select(inside, index, -1.)
    cx.issue('copy', fields['node_index'], index)
    cx.issue('copy', fields['neighbor_valid'], inside)
    cx.issue('mul', weight, weight, inside)
    total = fields['weight_sum']
    cx.issue('sum_cols', total, weight)
    updated = _positive(cx, total)
    cx.issue('copy', fields['updated'], updated)
    inverse = emit_recip_or(cx, total, updated, 0.)
    cx.issue('mul', fields['weight'], weight, _expand(cx, inverse, count, 27))
    hits = _sum(cx, inside)
    status = cx.binary('add', active, _positive(cx, hits))
    cx.issue('add', status, status, updated)
    cx.issue('add', status, status, cx.binary('ge', hits, 27.))
    cx.issue('copy', fields['status'], status)
    positive = _positive(cx, fields['weight'])
    return index, [cx.select(positive, distance, 0.) for distance in delta], updated


def _scatter(cx, index, delta, active):
    fields = cx.fields
    count = active.shape[0]
    amount = cx.binary('mul', fields['weight'], _expand(cx, cx.select(active, fields['mass'], 0.), count, 27))
    contributions = [amount]
    for row in range(3):
        nodal = _expand(cx, fields['relative_velocity'].cols(row), count, 27)
        for axis, distance in enumerate(delta):
            component = fields['relative_affine'].cols(3 * row + axis)
            term = _expand(cx, component, count, 27)
            cx.issue('mul', term, term, distance)
            cx.issue('add', nodal, nodal, term)
            cx.release(term)
        cx.issue('mul', nodal, nodal, amount)
        contributions.append(nodal)
    mass, momentum = fields['grid_mass'], fields['grid_momentum']
    mask, selected = cx.temp(count, 27), cx.temp(count, 27)
    for node in range(mass.shape[0]):
        _issue(cx, 'match', mask, index, float(node))
        for channel, value in enumerate(contributions):
            target = mass if not channel else momentum.cols(channel - 1)
            cx.issue('mul', selected, mask, value)
            _issue(cx, 'deposit', target.rows(node, 1), selected)
    inverse = emit_recip_or(cx, mass, _held(cx, mass), 0.)
    cx.issue('mul', fields['grid_velocity'], momentum, _expand(cx, inverse, mass.shape[0], 3))


def _fit(cx, delta, offsets):
    fields = cx.fields
    weight, grid = fields['weight'], fields['grid_velocity']
    count = weight.shape[0]
    positive = _positive(cx, weight)
    keys = cx.temp(count, 27, nl.int32)
    cx.issue('fill', keys, keys, 0)
    cx.issue('copy_if', keys, fields['node_index'], positive)
    mean, center = cx.temp(count, 3), cx.temp(count, 3)
    samples = []
    for row in range(3):
        sample = cx.temp(count, 27)
        if grid.shape[0]:
            table = cx.binary('copy', grid.cols(row))
            _issue(cx, 'gather', sample, table, keys.ref())
            cx.release(table)
        else:
            cx.issue('fill', sample, sample, 0.)
        cx.issue('sum_cols', mean.cols(row), cx.binary('mul', sample, weight))
        cx.issue('sub', sample, sample, _expand(cx, mean.cols(row), count, 27))
        samples.append(sample)
    slope = fields['relative_affine_new']
    borrowed = _live(cx)
    for axis, (distance, offset) in enumerate(zip(delta, offsets, strict=True)):
        cx.issue('sum_cols', center.cols(axis), cx.binary('mul', distance, weight))
        centered = cx.binary('sub', distance, _expand(cx, center.cols(axis), count, 27))
        weighted = cx.binary('mul', weight, centered)
        moment = _sum(cx, cx.binary('mul', weighted, centered))
        low, negative_high = cx.temp(count, 1), cx.temp(count, 1)
        cx.issue('min_cols', low, cx.select(positive, offset, 3.))
        cx.issue('min_cols', negative_high, cx.select(positive, cx.binary('neg', offset), 1.))
        observed = cx.binary('lt', cx.binary('add', low, negative_high), 0.)
        cx.issue('mul', observed, observed, _positive(cx, moment))
        inverse = emit_recip_or(cx, moment, observed, 0.)
        for row, sample in enumerate(samples):
            cross = _sum(cx, cx.binary('mul', sample, weighted))
            cx.issue('mul', slope.cols(row * 3 + axis), cross, inverse)
        _retain(cx, borrowed)
    cx.issue('sub', fields['relative_velocity_new'], mean, _math.emit_mat_vec(cx, slope, center))


def _world(cx, updated):
    fields = cx.fields
    origin, rotation, speed, spin = _frame(cx, 'frame_out')
    fitted, advanced = fields['relative_velocity_new'], fields['local_position_new']
    step = _expand(cx, fields['dt'], updated.shape[0], 3)
    mask = _expand(cx, updated, updated.shape[0], 3)
    cx.issue('copy', advanced, fields['local_position'])
    trial = cx.binary('add', advanced, cx.binary('mul', fitted, step))
    cx.issue('copy_if', advanced, trial, mask)
    arm = _math.emit_mat_vec(cx, rotation, advanced)
    position = cx.binary('add', origin, arm)
    velocity = cx.binary('add', speed, _math.emit_mat_vec(cx, spin, arm))
    cx.issue('add', velocity, velocity, _math.emit_mat_vec(cx, rotation, fitted))
    rotated = _math.emit_mat_mat(cx, rotation, fields['relative_affine_new'])
    affine = cx.binary('add', spin, _math.emit_mat_mat(cx, rotated, _math.emit_mat_t(cx, rotation)))
    for name, source, value in (('particle_position', 'position', position),
                                ('particle_velocity_new', 'velocity', velocity),
                                ('particle_affine_new', 'affine', affine)):
        cx.issue('copy', fields[name], fields[source])
        commit = mask if value.shape[1] == 3 else _expand(cx, updated, updated.shape[0], 9)
        cx.issue('copy_if', fields[name], value, commit)


def emit(cx, shape, spacing, offsets):
    """Keep only phase outputs live between frame, stencil, scatter, fit and commit."""
    borrowed = _live(cx)
    active = _local(cx)
    _retain(cx, borrowed, active)
    index, delta, updated = _stencil(cx, active, shape, spacing, offsets)
    _retain(cx, borrowed, active, index, updated, *delta)
    if prod(shape):
        _scatter(cx, index, delta, active)
    _retain(cx, borrowed, updated, *delta)
    _fit(cx, delta, offsets)
    _retain(cx, borrowed, updated)
    _world(cx, updated)
    _retain(cx, borrowed)


def build(m, G=1):
    """Specialize particle capacity and grid geometry, never particle or frame data."""
    count = m.nparticle
    shape = np.asarray(m.grid_shape)
    spacing = np.asarray(m.spacing, np.float32)
    if type(count) is not int or count < 1 or shape.shape != (3,) or shape.dtype.kind not in 'iu' or min(shape) < 0:
        raise ValueError('expected positive particle capacity and three nonnegative grid counts')
    if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError('expected positive scalar or xyz spacing')
    shape = tuple(map(int, shape))
    nodes = prod(shape)
    cx = _conv.Context(G)
    reads, writes = BINDING.reads, BINDING.writes
    widths = (3, 1, 3, 9, 1, 13, 13, 1, 3, 3, 9, 27, 27, 1, 27, 1, 1, 1, 3, 3, 3, 9, 3, 3, 3, 9)
    for name, width in zip(reads + writes, widths, strict=True):
        rows = nodes if name.startswith('grid_') else (1 if name in ('frame', 'frame_out', 'dt') else count)
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in _INTEGER else nl.float32)
    offsets = [cx.temp(count, 27) for _ in range(3)]
    constants = tuple((tile.slot, np.broadcast_to(np.array([(slot // stride) % 3 for slot in range(27)], np.float32),
                                                 cx.shapes[tile.slot]).copy())
                      for tile, stride in zip(offsets, (9, 3, 1), strict=True))
    emit(cx, shape, tuple(map(float, np.broadcast_to(spacing, (3,)))), offsets)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    names = tuple(name for name in writes if cx.fields[name].shape[0])
    results = tuple(cx.fields[name].slot for name in names)
    cx.instructions['DMA'] += len(reads) + len(constants) + len(results)

    @nki.jit
    def kernel(position, mass, velocity, affine, valid, frame, frame_out, dt):
        slots = [nl.ndarray(size, dtype=types[num], buffer=nl.sbuf) if size[2] else None
                 for num, size in enumerate(shapes)]
        for num, source in enumerate((position, mass, velocity, affine, valid, frame, frame_out, dt)):
            nisa.dma_copy(dst=slots[num], src=source)
        for slot, values in constants:
            nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(values))
        execute_ops(slots, ops)
        outputs = []
        for slot in results:
            output = nl.ndarray(shapes[slot], dtype=types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[slot])
            outputs.append(output)
        return tuple(outputs)

    dtypes = tuple(np.int32 if name in _INTEGER else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, reads, writes, G, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:len(reads)], dtypes, output_names=names)
