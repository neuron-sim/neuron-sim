"""One resident quadratic APIC step, including periodic image reduction."""

from collections import namedtuple
from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_grid_update.static import NODE_SHARE
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('mpm_periodic_transfer',
                  ('position', 'mass', 'velocity', 'affine', 'valid', 'dt', 'crossings'),
                  ('node_index', 'neighbor_valid', 'weight', 'relative', 'updated', 'grid_mass',
                   'grid_momentum', 'grid_velocity', 'particle_velocity_new', 'particle_affine_new',
                   'particle_position', 'crossings'))
ParticleData = make_data_class(BINDING.reads + BINDING.writes[:-1])
Transfer = namedtuple('Transfer', BINDING.writes)
_LARGE = float(np.finfo(np.float32).max)  # the mass of a particle that did not scatter, for the lightest
_TINY = float(np.finfo(np.float32).tiny)  # the smallest normal float32; its reciprocal is finite


@dataclass(frozen=True)
class Grid:
    nparticle: int
    origin: tuple
    spacing: float | tuple
    grid_shape: tuple
    periodic: tuple

    def axes(self):
        shape, flags = np.asarray(self.grid_shape), np.asarray(self.periodic)
        start, step = np.asarray(self.origin, np.float32), np.asarray(self.spacing, np.float32)
        if shape.shape != (3,) or shape.dtype.kind not in 'iu' or min(shape) < 1 or self.nparticle < 1:
            raise ValueError('expected positive particle and xyz node counts')
        if flags.shape != (3,) or flags.dtype != np.bool_:
            raise ValueError('expected three boolean periodic flags')
        if start.shape != (3,) or not np.isfinite(start).all():
            raise ValueError('expected finite xyz origin')
        if step.shape not in ((), (3,)) or not np.isfinite(step).all() or (step <= 0).any():
            raise ValueError('expected positive finite scalar or xyz spacing')
        return tuple((int(size), float(base), float(delta), bool(flag)) for size, base, delta, flag in
                     zip(shape, start, np.broadcast_to(step, (3,)), flags, strict=True))


def _issue(cx, op, dst, src, arg=None):
    cx.ops.append((op, dst.ref(), src.ref(), arg.ref() if isinstance(arg, _conv.Tile) else arg))
    if op == 'sample':
        cx.instructions['GpSimd'] += cx.G
    else:
        cx.instructions['Vector'] += 1
    return dst


def _floor(cx, value):
    integer = cx.temp(*value.shape, nl.int32)
    cx.issue('copy', integer, value)
    rounded = cx.binary('copy', integer)
    cx.release(integer)
    return cx.binary('sub', rounded, cx.binary('greater', rounded, value))


def _wrap(cx, local, period):
    """Whole periods below ``local`` and the remainder in [0, period), both from the one floored count.

    The quotient may round across an integer, so the remainder corrects the count by one either way. Adding the
    period back to a remainder a fraction of an ulp below 0 rounds to the period itself: that is the seam, so the
    count takes one more period and the remainder is 0, as in the reference.
    """
    turns = _floor(cx, cx.binary('scale', local, 1. / period))
    rest = cx.binary('sub', local, cx.binary('scale', turns, period))
    correction = cx.binary('sub', cx.binary('ge', rest, period), cx.binary('lt', rest, 0.))
    cx.issue('add', turns, turns, correction)
    cx.issue('sub', rest, rest, cx.binary('scale', correction, period))
    seam = cx.binary('ge', rest, period)
    cx.issue('add', turns, turns, seam)
    cx.issue('sub', rest, rest, cx.binary('scale', seam, period))
    return turns, rest


def _sum3(cx, items):
    first, second, third = items
    return cx.binary('add', cx.binary('add', first, second), third)


def _reduce(cx, tile):
    result = cx.temp(tile.shape[0], 1)
    cx.issue('sum_cols', result, tile)
    return result


def _inverse(cx, value):
    positive = cx.binary('greater', value, cx.binary('fill', value, 0.))
    return prim_recip.emit_recip_or(cx, value, positive, 0.,
                                    seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)


def _axis(cx, coord, active, size, periodic):
    op = cx.binary
    base = _floor(cx, op('offset', coord, -.5))
    nodes = [op('offset', base, float(slot)) for slot in range(3)]
    distance = [op('sub', node, coord) for node in nodes]
    middle = distance[1]
    sides = [op('offset', middle, shift) for shift in (.5, -.5)]
    weights = [op('scale', op('mul', side, side), .5) for side in sides]
    weights.insert(1, op('offset', op('neg', op('mul', middle, middle)), .75))
    inside = []
    for slot, node in enumerate(nodes):
        if periodic:
            below = op('lt', node, 0.)
            above = op('ge', node, float(size))
            nodes[slot] = op('add', node, op('scale', op('sub', below, above), float(size)))
            inside.append(active if slot < size else op('fill', active, 0.))
        else:
            mask = op('mul', op('ge', node, 0.), op('lt', node, float(size)))
            inside.append(op('mul', active, mask))
            cx.issue('mul', weights[slot], weights[slot], mask)
    inverse = _inverse(cx, _sum3(cx, weights))
    if not periodic:
        zero = op('fill', coord, 0.)
        support = [op('greater', weight, zero) for weight in weights]
        singleton = op('le', _sum3(cx, support), 1.)
    for slot, weight in enumerate(weights):
        cx.issue('mul', weight, weight, inverse)
        if not periodic:
            cx.issue('copy_if', weight, support[slot], singleton)
    first = [op('mul', weight, dist) for weight, dist in zip(weights, distance, strict=True)]
    center = _sum3(cx, first)
    residuals = [op('sub', dist, center) for dist in distance]
    variance = _sum3(cx, (op('mul', weight, op('mul', diff, diff))
                          for weight, diff in zip(weights, residuals, strict=True)))
    if periodic:
        for slot in range(size, 3):
            target = slot % size
            for values in (weights, first):
                cx.issue('add', values[target], values[target], values[slot])
    for slot in range(3):
        if periodic and size < 3 and slot < size:
            distance[slot] = op('mul', first[slot], _inverse(cx, weights[slot]))
    return (nodes, inside, weights, distance), center, _inverse(cx, variance)


def _neighbors(cx, axes):
    fields, op = cx.fields, cx.binary
    mass = fields['mass']
    active = op('mul', op('copy', fields['valid']), op('greater', mass, op('fill', mass, 0.)))
    coords = []
    for axis, (size, start, step, periodic) in enumerate(axes):
        local = op('offset', cx.select(active, fields['position'].cols(axis), start), -start)
        if periodic:
            _, local = _wrap(cx, local, float(np.float32(size * step)))
        coord = op('scale', local, 1. / step)
        coords.append(coord)
        if not periodic:
            active = op('mul', active, op('mul', op('ge', coord, -1.5), op('lt', coord, size + .5)))

    offsets, centers, inverses = [], [], []
    index, valid, weight = (cx.temp(mass.shape[0], 27) for _ in range(3))
    for axis, (size, _, _, periodic) in enumerate(axes):
        columns, center, inverse = _axis(cx, cx.select(active, coords[axis], 0.), active, size, periodic)
        centers.append(center)
        inverses.append(inverse)
        expanded = []
        for values in columns:
            tile = cx.temp(*weight.shape)
            for slot, value in enumerate(values):
                _issue(cx, 'expand', tile, value, (axis, slot))
            expanded.append(tile)
        node, mask, basis, offset = expanded
        offsets.append(offset)
        if axis == 0:
            for dst, src in ((index, node), (valid, mask), (weight, basis)):
                cx.issue('copy', dst, src)
        else:
            cx.issue('scale', index, index, float(size))
            cx.issue('add', index, index, node)
            cx.issue('mul', valid, valid, mask)
            cx.issue('mul', weight, weight, basis)
        for tile in (node, mask, basis):
            cx.release(tile)
    cx.issue('copy', fields['neighbor_valid'], valid)
    cx.issue('copy', fields['node_index'], cx.select(valid, index, -1.))
    cx.issue('mul', fields['weight'], weight, valid)
    positive = op('greater', fields['weight'], op('fill', weight, 0.))
    cx.issue('copy', fields['updated'], op('ge', _reduce(cx, positive), 1.))
    keys = cx.temp(*index.shape, nl.int32)
    cx.issue('copy', keys, cx.select(positive, index, 0.))
    relative = []
    for axis, offset in enumerate(offsets):
        cx.issue('mul', offset, offset, positive)
        relative.append(op('scale', offset, axes[axis][2]))
        _issue(cx, 'interleave', fields['relative'], relative[-1], axis)
    return index, keys, relative, offsets, centers, inverses


def _wide(cx, op, tile, column):
    return _issue(cx, op, cx.temp(*tile.shape), tile, column)


def _scatter(cx, index, relative, node_ids):
    fields, op = cx.fields, cx.binary
    amount = _wide(cx, 'times', fields['weight'], cx.select(fields['updated'], fields['mass'], 0.))
    streams = [(amount, fields['grid_mass'])]
    for component in range(3):
        terms = (_wide(cx, 'times', offset, fields['affine'].cols(3 * component + axis))
                 for axis, offset in enumerate(relative))
        speed = _wide(cx, 'plus', _sum3(cx, terms), fields['velocity'].cols(component))
        momentum = op('mul', amount, speed)
        streams.append((cx.select(amount, momentum, 0.), fields['grid_momentum'].cols(component)))
    width = prod(index.shape)
    block = min(node_ids.shape[0], max(1, 8192 // width))
    matches, products = cx.temp(block, width), cx.temp(block, width)
    for start in range(0, node_ids.shape[0], block):
        length = min(block, node_ids.shape[0] - start)
        mask, work = matches.rows(0, length), products.rows(0, length)
        _issue(cx, 'match', mask, index, node_ids.rows(start, length))
        for source, target in streams:
            _issue(cx, 'deposit', work, source, mask)
            cx.issue('sum_cols', target.rows(start, length), work)
    cx.release(matches)
    cx.release(products)
    # mpm_grid_update.static.node_floor: a node at or below eps**3 of the lightest scattering particle (and below
    # the smallest normal float32) is empty, velocity 0; only the held nodes reach the reciprocal (a subnormal
    # mass's is inf)
    mass = fields['grid_mass']
    lightest = cx.temp(1, 1)
    _issue(cx, 'reduce_min', lightest, cx.select(fields['updated'], fields['mass'], _LARGE))
    floor = cx.binary('mul_rows', op('fill', mass, 1.), op('scale', lightest, NODE_SHARE))
    held = op('mul', op('greater', mass, floor), op('ge', mass, _TINY))
    inverse = _inverse(cx, cx.select(held, mass, 0.))
    for axis in range(3):
        velocity = fields['grid_velocity'].cols(axis)
        cx.issue('fill', velocity, velocity, 0.)
        cx.issue('copy_if', velocity, op('mul', fields['grid_momentum'].cols(axis), inverse), held)


def _fit(cx, axes, keys, offsets, centers, inverses):
    fields, op = cx.fields, cx.binary
    weight = fields['weight']
    weighted = [op('mul', weight, _wide(cx, 'minus', offsets[axis], centers[axis])) for axis in range(3)]
    diag = cx.temp(1, 1, nl.uint32)
    cx.ops.append(('partition_ids', diag.ref(), diag.ref(), None))
    cx.instructions['GpSimd'] += 1
    scratch = [cx.temp(1, 128) for _ in range(3)]
    for component in range(3):
        table = op('copy', fields['grid_velocity'].cols(component))
        samples = _issue(cx, 'sample', cx.temp(*weight.shape), table, keys)
        mean = cx.temp(weight.shape[0], 1)
        cx.ops.append(('dot', mean.ref(), weight.ref(), (samples.slot, diag.slot, *(tile.slot for tile in scratch))))
        products = cx.G * weight.shape[0]
        cx.instructions['Tensor'] += 3 * products
        cx.instructions['Vector'] += 3 * products
        cx.instructions['GpSimd'] += products
        residual = _wide(cx, 'minus', samples, mean)
        correction = []
        for axis in range(3):
            cross = _reduce(cx, op('mul', residual, weighted[axis]))
            slope = op('mul', cross, inverses[axis])
            correction.append(op('mul', slope, centers[axis]))
            col = 3 * component + axis
            value = op('scale', slope, 1. / axes[axis][2])
            cx.issue('copy', fields['particle_affine_new'].cols(col),
                     cx.select(fields['updated'], value, fields['affine'].cols(col)))
        recovered = op('sub', mean, _sum3(cx, correction))
        cx.issue('copy', fields['particle_velocity_new'].cols(component),
                 cx.select(fields['updated'], recovered, fields['velocity'].cols(component)))
    for tile in (diag, *scratch):
        cx.release(tile)


def _advance(cx, axes):
    fields, op = cx.fields, cx.binary
    counts = fields['crossings']
    for axis, (size, start, step, periodic) in enumerate(axes):
        position = fields['position'].cols(axis)
        speed = cx.select(fields['updated'], fields['particle_velocity_new'].cols(axis), 0.)
        advanced = op('add', position, op('mul_rows', speed, fields['dt']))
        if periodic:
            local = op('offset', cx.select(fields['updated'], advanced, start), -start)
            period = float(np.float32(size * step))
            turns, rest = _wrap(cx, local, period)
            # Outside [0, period), not turns != 0: a point a fraction of an ulp below the seam wraps to the seam
            # with no turn. Inside, the advanced bits are kept.
            outside = op('add', op('lt', local, 0.), op('ge', local, period))
            advanced = cx.select(outside, op('offset', rest, start), advanced)
            for word in range(4):
                digit = counts.cols(4 * axis + word)
                total = op('add', digit, turns)
                turns = _floor(cx, op('scale', total, 1. / 65536))
                cx.issue('sub', digit, total, op('scale', turns, 65536.))
        cx.issue('copy', fields['particle_position'].cols(axis), cx.select(fields['updated'], advanced, position))


def emit(cx, model, constants):
    axes = model.axes()
    index, keys, relative, offsets, centers, inverses = _neighbors(cx, axes)
    _scatter(cx, index, relative, constants)
    _fit(cx, axes, keys, offsets, centers, inverses)
    _advance(cx, axes)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        dst, src = _conv._view(slots, dest), _conv._view(slots, left)
        if kind == 'expand':
            axis, slot = right
            outer, inner = 3 ** axis, 3 ** (2 - axis)
            groups, count = dst.shape[1], dst.shape[2]
            pattern = ((groups * count * 27, 128), (count * 27, groups), (27, count), (3 * inner, outer), (1, inner))
            target = slots[dest[0]].ap(pattern=pattern, offset=slot * inner)
            source = slots[left[0]].ap(pattern=((groups * count, 128), (count, groups), (1, count),
                                                (0, outer), (0, inner)), offset=0)
            nisa.tensor_copy(dst=target, src=source, engine=nisa.vector_engine)
        elif kind == 'interleave':
            nisa.tensor_copy(dst=dst[:, :, :, right:81:3], src=src, engine=nisa.vector_engine)
        elif kind in ('times', 'plus', 'minus'):
            rhs = _conv._view(slots, right).broadcast(3, 27)
            func = nl.multiply if kind == 'times' else (nl.add if kind == 'plus' else nl.subtract)
            nisa.tensor_tensor(dst=dst, data1=src, data2=rhs, op=func, engine=nisa.vector_engine)
        elif kind in ('match', 'deposit'):
            flat = slots[left[0]].reshape((128, dst.shape[1], 1, dst.shape[3])).broadcast(2, dst.shape[2])
            rhs = _conv._view(slots, right)
            if kind == 'match':
                nisa.tensor_tensor(dst=dst, data1=flat, data2=rhs.broadcast(3, dst.shape[3]), op=nl.equal,
                                   engine=nisa.vector_engine)
            else:
                nisa.tensor_tensor(dst=dst, data1=flat, data2=rhs, op=nl.multiply, engine=nisa.vector_engine)
        elif kind == 'reduce_min':
            nisa.tensor_reduce(dst=dst, data=src, op=nl.min, axis=(2, 3), engine=nisa.vector_engine)
        elif kind == 'partition_ids':
            nisa.iota(dst=dst, pattern=[[0, dst.shape[1]], [0, 1], [0, 1]], channel_multiplier=1)
        elif kind == 'dot':
            samples, diag, fixed, moving, matrix = right
            for group in range(dst.shape[1]):
                for row in range(dst.shape[2]):
                    for source, target in ((left[0], fixed), (samples, moving)):
                        trans = nl.ndarray((27, 128), nl.float32, buffer=nl.psum)
                        nisa.nc_transpose(dst=trans, data=slots[source][:, group, row, :])
                        nisa.tensor_copy(dst=slots[target][:27, group, 0, :], src=trans, engine=nisa.vector_engine)
                    product = nl.ndarray((128, 128), nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=product, stationary=slots[fixed][:27, group, 0, :],
                                   moving=slots[moving][:27, group, 0, :], accumulate=False)
                    nisa.tensor_copy(dst=slots[matrix][:, group, 0, :], src=product, engine=nisa.vector_engine)
                    nisa.nc_n_gather(dst=dst[:, group, row, :], data=slots[matrix][:, group, 0, :],
                                     indices=slots[diag][:, group, 0, :])
        elif kind == 'sample':
            keys = _conv._view(slots, right)
            for group in range(dst.shape[1]):
                nisa.nc_n_gather(dst=dst[:, group, :, :], data=src[:, group, :, 0],
                                 indices=keys[:, group, :, :].view(nl.uint32))
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m, G=1):
    nodes = prod(axis[0] for axis in m.axes())
    count = m.nparticle
    cx = _conv.Context(G)
    names = BINDING.reads + BINDING.writes[:-1]
    widths = (3, 1, 3, 9, 1, 1, 12, 27, 27, 27, 81, 1, 1, 3, 3, 3, 9, 3)
    integers = ('valid', 'node_index', 'neighbor_valid', 'updated')
    for name, width in zip(names, widths, strict=True):
        rows = nodes if name.startswith('grid_') else (1 if name == 'dt' else count)
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in integers else nl.float32)
    ids = cx.temp(nodes, 1)
    values = np.broadcast_to(np.arange(nodes, dtype=np.float32)[:, None], cx.shapes[ids.slot]).copy()
    emit(cx, m, ids)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + 1 + len(outputs)
    constant = ids.slot

    @nki.jit
    def kernel(position, mass, velocity, affine, valid, dt, crossings):
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate((position, mass, velocity, affine, valid, dt, crossings)):
            nisa.dma_copy(dst=slots[num], src=source)
        nisa.dma_copy(dst=slots[constant], src=nl.shared_constant(values))
        execute_ops(slots, ops)
        results = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtype=dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            results.append(out)
        return tuple(results)

    inputs = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], inputs)


def pack(model, position, mass, velocity, affine, valid, dt, crossings=None):
    """Lay out runtime inputs. Each signed count travels as four little-endian digits."""
    if any(field.dtype != np.float32 for field in (position, mass, velocity, affine)) or valid.dtype != np.bool_:
        raise TypeError('expected float32 particles and boolean valid')
    if (mass.shape != (len(position), model.nparticle) or valid.shape != mass.shape
            or position.shape != (*mass.shape, 3) or velocity.shape != position.shape
            or affine.shape != (*position.shape, 3)):
        raise ValueError('inconsistent particle shapes')
    if crossings is None:
        crossings = np.zeros(position.shape, np.int64)
    if crossings.shape != position.shape or crossings.dtype != np.int64:
        raise ValueError('expected signed int64 xyz counts')
    digits = np.ascontiguousarray(crossings, dtype='<i8').view('<u2').astype(np.float32)
    step = np.broadcast_to(np.asarray(dt, np.float32), (len(position),))
    stencil = (*mass.shape, 27)
    grid = (len(position), prod(model.grid_shape))
    return ParticleData(len(position), np.float32, position, mass, velocity, affine, valid, step, digits,
                        np.empty(stencil, np.int32), np.empty(stencil, bool), np.empty(stencil, np.float32),
                        np.empty((*stencil, 3), np.float32), np.empty_like(valid), np.empty(grid, np.float32),
                        np.empty((*grid, 3), np.float32), np.empty((*grid, 3), np.float32),
                        np.empty_like(velocity), np.empty_like(affine), np.empty_like(position))


def unpack(data):
    counts = np.ascontiguousarray(data.crossings, dtype='<u2').view('<i8')
    return Transfer(*(getattr(data, name) for name in BINDING.writes[:-1]), counts)


def run(position, mass, velocity, affine, valid, origin, spacing, grid_shape, periodic, dt, crossings=None):
    """Run a single float32 step in the NKI simulator."""
    count = mass.shape[1]
    model = Grid(max(count, 1), origin, spacing, grid_shape, periodic)
    if not count:
        position, mass, velocity, affine, valid = (
            np.zeros((len(field), 1, *field.shape[2:]), field.dtype)
            for field in (position, mass, velocity, affine, valid))
        crossings = None
    data = pack(model, position, mass, velocity, affine, valid, dt, crossings)
    result = unpack(build(model).simulate(data))
    if not count:
        return Transfer(*(field if name.startswith('grid_') else field[:, :0]
                          for name, field in zip(BINDING.writes, result, strict=True)))
    return result
