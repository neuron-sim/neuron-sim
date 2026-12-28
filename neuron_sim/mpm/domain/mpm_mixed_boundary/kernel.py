"""Runtime quadratic MPM stencil and affine transfer on a mixed-boundary grid."""

from collections import namedtuple
from contextlib import contextmanager
from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.static import NODE_SHARE
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('mpm_mixed_boundary', ('position', 'mass', 'velocity', 'affine', 'valid', 'dt'),
                  ('node_index', 'neighbor_valid', 'weight_sum', 'weight', 'weight_gradient', 'relative', 'updated',
                   'grid_mass', 'grid_momentum', 'grid_velocity', 'particle_velocity_new', 'particle_affine_new',
                   'particle_position'))
Transfer = namedtuple('Transfer', BINDING.writes)
_LARGE = float(np.finfo(np.float32).max)  # the mass of a particle that did not scatter, for the lightest
_TINY = float(np.finfo(np.float32).tiny)  # the smallest normal float32; its reciprocal is finite
ParticleData = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class Grid:
    nparticle: int
    origin: tuple
    spacing: float | tuple
    grid_shape: tuple
    periodic: tuple

    def axes(self):
        shape, periodic = np.asarray(self.grid_shape), np.asarray(self.periodic)
        origin, spacing = np.asarray(self.origin, np.float32), np.asarray(self.spacing, np.float32)
        if periodic.shape != (3,) or periodic.dtype != np.bool_:
            raise ValueError('expected three periodic flags')
        if shape.shape != (3,) or shape.dtype.kind not in 'iu' or (shape < periodic).any():
            raise ValueError('invalid grid dimensions')
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError('expected finite origin')
        if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or (spacing <= 0).any():
            raise ValueError('expected positive spacing')
        return tuple((int(size), float(start), float(step), bool(wrap)) for size, start, step, wrap in
                     zip(shape, origin, np.broadcast_to(spacing, (3,)), periodic, strict=True))


@contextmanager
def _scratch(cx):
    """Release stage-local slots, retaining only the explicitly exported tiles."""
    resident = set(range(len(cx.shapes))) - cx.free
    exports = []
    yield exports
    for slot in set(range(len(cx.shapes))) - cx.free - resident - {tile.slot for tile in exports}:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _custom(cx, kind, dst, src, arg=None):
    cx.ops.append((kind, dst.ref(), src.ref(), arg))
    cx.instructions['Vector'] += 1
    return dst


def _inverse(cx, denominator):
    return prim_recip.emit_recip(cx, cx.select(denominator, denominator, 1.),
                                 seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)


def _floor(cx, value):
    integer = cx.temp(*value.shape, nl.int32)
    cx.issue('copy', integer, value)
    rounded = cx.binary('copy', integer)
    return cx.binary('sub', rounded, cx.binary('greater', rounded, value))


def _wrap(cx, value, period):
    """The remainder of ``value`` in [0, period), from one floored count of periods.

    The quotient may round across an integer, so the remainder is corrected by one period either way. Adding the
    period back to a remainder a fraction of an ulp below 0 rounds to the period itself: that is the seam, so the
    remainder is 0, as in the reference.
    """
    op = cx.binary
    turns = _floor(cx, op('scale', value, 1. / period))
    rest = op('sub', value, op('scale', turns, period))
    rest = op('sub', rest, op('scale', op('ge', rest, period), period))
    rest = op('add', rest, op('scale', op('lt', rest, 0.), period))
    return op('sub', rest, op('scale', op('ge', rest, period), period))


def _period(size, step):
    """The float32 period of a periodic axis, the value the reference wraps with."""
    return float(np.float32(size * step))


def _expand(cx, values, axis):
    result = cx.temp(values[0].shape[0], 27)
    for slot, value in enumerate(values):
        _custom(cx, 'expand', result, value, (3**axis, slot))
    return result


def _axis(cx, coord, active, spec, axis):
    size, _, step, wrap = spec
    op = cx.binary
    coord = cx.select(active, coord, 0.)
    base = _floor(cx, op('offset', coord, -.5))
    nodes = [base, op('offset', base, 1.), op('offset', base, 2.)]
    distance = [op('sub', node, coord) for node in nodes]
    delta = op('neg', distance[1])
    left, right = op('offset', distance[1], .5), op('offset', delta, .5)
    basis = [op('scale', op('mul', left), .5), op('offset', op('neg', op('mul', delta)), .75),
             op('scale', op('mul', right), .5)]
    slopes = [op('neg', left), op('scale', delta, -2.), right]
    inside = []
    for slot, node in enumerate(nodes):
        if wrap:
            if size == 1:
                nodes[slot] = op('fill', node, 0.)
            else:
                shift = op('sub', op('lt', node, 0.), op('ge', node, float(size)))
                nodes[slot] = op('add', node, op('scale', shift, float(size)))
            mask = active
        else:
            mask = op('mul', active, op('mul', op('ge', node, 0.), op('lt', node, float(size))))
        inside.append(mask)
        basis[slot] = op('mul', basis[slot], mask)
        slopes[slot] = op('mul', slopes[slot], mask)
    if wrap and size < 3:
        moment = op('mul', basis[0], distance[0])
        for slot in range(size, 3):
            moment = op('add', moment, op('mul', basis[slot], distance[slot]))
            for field in (basis, slopes):
                field[0] = op('add', field[0], field[slot])
                field[slot] = op('fill', coord, 0.)
            inside[slot] = basis[slot]
        distance[0] = op('mul', moment, _inverse(cx, basis[0]))
    total = op('add', op('add', basis[0], basis[1]), basis[2])
    derivative = op('add', op('add', slopes[0], slopes[1]), slopes[2])
    inverse = _inverse(cx, total)
    for slot in range(3):
        distance[slot] = op('scale', distance[slot], step)
        basis[slot] = op('mul', basis[slot], inverse)
        corrected = op('sub', slopes[slot], op('mul', basis[slot], derivative))
        slopes[slot] = op('scale', op('mul', corrected, inverse), 1. / step)
    return total, *(_expand(cx, field, axis) for field in (nodes, inside, basis, slopes, distance))


def _stencil(cx, axes):
    fields, op = cx.fields, cx.binary
    mass = fields['mass']
    active = op('mul', op('copy', fields['valid']), op('greater', mass, op('fill', mass, 0.)))
    coords = []
    for axis, (size, start, step, wrap) in enumerate(axes):
        local = op('offset', cx.select(active, fields['position'].cols(axis), start), -start)
        if wrap:
            local = _wrap(cx, local, _period(size, step))
        coord = op('scale', local, 1. / step)
        if not wrap:
            active = op('mul', active, op('mul', op('ge', coord, -1.5), op('lt', coord, size + .5)))
        coords.append(coord)
    factors = []
    for axis, spec in enumerate(axes):
        with _scratch(cx) as keep:
            keep.extend(_axis(cx, coords[axis], active, spec, axis))
            factors.append(keep)
    totals, nodes, masks, basis, slopes, offsets = zip(*factors, strict=True)

    def product(terms):
        return op('mul', op('mul', terms[0], terms[1]), terms[2])

    index = nodes[0]
    for axis in (1, 2):
        index = op('add', op('scale', index, float(axes[axis][0])), nodes[axis])
    valid = product(masks)
    index = cx.select(valid, index, -1.)
    weight = product(basis)
    positive = op('greater', weight, op('fill', weight, 0.))
    updated = cx.temp(*mass.shape)
    cx.issue('sum_cols', updated, positive)
    updated = op('ge', updated, 1.)
    for name, tile in (('node_index', index), ('neighbor_valid', valid), ('weight_sum', product(totals)),
                       ('weight', weight), ('updated', updated)):
        cx.issue('copy', fields[name], tile)
    gradients, relative = [], []
    for axis in range(3):
        gradients.append(product((slopes[axis], basis[(axis + 1) % 3], basis[(axis + 2) % 3])))
        relative.append(cx.select(positive, offsets[axis], 0.))
        _custom(cx, 'pack', fields['weight_gradient'], gradients[-1], axis)
        _custom(cx, 'pack', fields['relative'], relative[-1], axis)
    return index, positive, updated, gradients, relative


def _spread(cx, tile):
    return _custom(cx, 'spread', cx.temp(tile.shape[0], 27), tile)


def _scatter(cx, index, updated, relative):
    fields, op = cx.fields, cx.binary
    amount = op('mul', fields['weight'], _spread(cx, cx.select(updated, fields['mass'], 0.)))
    sources = [amount]
    for axis in range(3):
        with _scratch(cx) as keep:
            terms = [op('mul', offset, _spread(cx, cx.select(updated, fields['affine'].cols(3 * axis + col), 0.)))
                     for col, offset in enumerate(relative)]
            speed = _spread(cx, cx.select(updated, fields['velocity'].cols(axis), 0.))
            correction = op('add', op('add', terms[0], terms[1]), terms[2])
            keep.append(op('mul', amount, op('add', speed, correction)))
            sources.extend(keep)
    mass, momentum = fields['grid_mass'], fields['grid_momentum']
    for node in range(mass.shape[0]):
        mask = _custom(cx, 'equal', cx.temp(*index.shape), index, float(node))
        for dest, source in zip((mass, *(momentum.cols(axis) for axis in range(3))), sources, strict=True):
            part = cx.select(mask, source, 0.)
            _custom(cx, 'reduce', dest.rows(node, 1), part)
            cx.release(part)
        cx.release(mask)
    # mpm_grid_update.static.node_floor: a node at or below eps**3 of the lightest scattering particle (and below the
    # smallest normal float32) is empty, velocity 0; only the held nodes reach the reciprocal (a subnormal mass's is
    # inf)
    lightest = cx.temp(1, 1)
    _custom(cx, 'reduce_min', lightest, cx.select(updated, fields['mass'], _LARGE))
    floor = cx.binary('mul_rows', op('fill', mass, 1.), op('scale', lightest, NODE_SHARE))
    held = op('mul', op('greater', mass, floor), op('ge', mass, _TINY))
    inverse = _inverse(cx, cx.select(held, mass, 0.))
    for axis in range(3):
        velocity = fields['grid_velocity'].cols(axis)
        cx.issue('fill', velocity, velocity, 0.)
        cx.issue('copy_if', velocity, op('mul', momentum.cols(axis), inverse), held)


def _sample(cx, axes, positive, updated, gradients):
    fields, op = cx.fields, cx.binary
    grid = fields['grid_velocity']
    count = grid.shape[0]
    table = cx.temp(count + 1, 1)
    cx.issue('fill', table.rows(count, 1), table.rows(count, 1), 0.)
    safe = cx.temp(*positive.shape, nl.int32)
    cx.issue('fill', safe, safe, count)
    cx.issue('copy_if', safe, fields['node_index'], positive)
    values = cx.temp(*positive.shape)
    inactive = op('lt', updated, .5)
    for axis, (size, start, step, wrap) in enumerate(axes):
        cx.issue('copy', table.rows(0, count), grid.cols(axis))
        cx.ops.append(('gather', values.ref(), table.ref(), safe.ref()))
        cx.instructions['GpSimd'] += cx.G
        speed = fields['particle_velocity_new'].cols(axis)
        for component, factor in enumerate((fields['weight'], *gradients)):
            part = op('mul', values, factor)
            column = 3 * axis + component - 1
            dest = fields['particle_affine_new'].cols(column) if component else speed
            old = fields['affine'].cols(column) if component else fields['velocity'].cols(axis)
            cx.issue('sum_cols', dest, part)
            cx.release(part)
            cx.issue('copy_if', dest, old, inactive)
        position = fields['position'].cols(axis)
        advanced = op('add', position, op('mul_rows', cx.select(updated, speed, 0.), fields['dt']))
        if wrap:
            period = _period(size, step)
            local = op('offset', cx.select(updated, advanced, start), -start)
            outside = op('add', op('lt', local, 0.), op('ge', local, period))
            # origin + a remainder just below the period can round to the upper face itself (origin 2, period 1.5:
            # 2 + (1.5 - 2**-23) is 3.5); that is the seam too, so the particle goes on the lower face, the origin.
            moved = op('offset', _wrap(cx, local, period), start)
            moved = cx.select(op('lt', op('offset', moved, -start), period), moved, start)
            advanced = cx.select(outside, moved, advanced)
        cx.issue('copy', fields['particle_position'].cols(axis), cx.select(updated, advanced, position))


def emit(cx, axes):
    """Build one runtime stencil, then use it in both transfer directions."""
    with _scratch(cx):
        with _scratch(cx) as keep:
            index, positive, updated, gradients, relative = _stencil(cx, axes)
            keep.extend((index, positive, updated, *gradients, *relative))
        with _scratch(cx):
            _scatter(cx, index, updated, relative)
        _sample(cx, axes, positive, updated, gradients)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, target, source, arg = instruction
        dst, src = _conv._view(slots, target), _conv._view(slots, source)
        if kind == 'expand':
            before, slot = arg
            after = 9 // before
            view = slots[target[0]].reshape((128, dst.shape[1], dst.shape[2], before, 3, after))
            expanded = src.broadcast(3, before).expand_dim(4).broadcast(4, after)
            nisa.tensor_copy(dst=view[:, :, :, :, slot, :], src=expanded, engine=nisa.vector_engine)
        elif kind == 'pack':
            nisa.tensor_copy(dst=dst[:, :, :, arg:81:3], src=src, engine=nisa.vector_engine)
        elif kind == 'spread':
            nisa.tensor_copy(dst=dst, src=src.broadcast(3, 27), engine=nisa.vector_engine)
        elif kind == 'equal':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=arg, engine=nisa.vector_engine)
        elif kind == 'reduce':
            nisa.tensor_reduce(dst=dst, data=src, op=nl.add, axis=(2, 3), engine=nisa.vector_engine)
        elif kind == 'reduce_min':
            nisa.tensor_reduce(dst=dst, data=src, op=nl.min, axis=(2, 3), engine=nisa.vector_engine)
        else:
            mpm_grid_to_particle.execute_ops(slots, (instruction,))


def build(m, G=1):
    axes = m.axes()
    count, nodes = m.nparticle, max(1, prod(spec[0] for spec in axes))
    if count < 1:
        raise ValueError('build requires a positive particle capacity')
    cx = _conv.Context(G)
    specs = ((count, 3), (count, 1), (count, 3), (count, 9), (count, 1), (1, 1),
             (count, 27), (count, 27), (count, 1), (count, 27), (count, 81), (count, 81), (count, 1),
             (nodes, 1), (nodes, 3), (nodes, 3), (count, 3), (count, 9), (count, 3))
    for name, shape in zip(BINDING.reads + BINDING.writes, specs, strict=True):
        dtype = nl.int32 if name in ('valid', 'node_index', 'neighbor_valid', 'updated') else nl.float32
        cx.fields[name] = cx.temp(*shape, dtype)
    emit(cx, axes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(specs)

    @nki.jit
    def kernel(position, mass, velocity, affine, valid, dt):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((position, mass, velocity, affine, valid, dt)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in range(6, 19):
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:6], (np.float32,) * 4 + (np.int32, np.float32))


def run(position, mass, velocity, affine, valid, origin, spacing, grid_shape, periodic, dt):
    """Launch the float32 simulator using the standalone array interface."""
    if valid.dtype != np.bool_ or any(field.dtype != np.float32 for field in (position, mass, velocity, affine)):
        raise TypeError('expected float32 particles and boolean valid')
    if (mass.ndim != 2 or valid.shape != mass.shape or position.shape != (*mass.shape, 3)
            or velocity.shape != position.shape or affine.shape != (*position.shape, 3)):
        raise ValueError('inconsistent particle shapes')
    nenv, particles = mass.shape
    count = max(1, particles)
    program = build(Grid(count, origin, spacing, grid_shape, periodic))
    nodes = prod(map(int, grid_shape))
    if not particles:
        position = velocity = np.zeros((nenv, 1, 3), np.float32)
        mass = np.zeros((nenv, 1), np.float32)
        affine = np.zeros((nenv, 1, 3, 3), np.float32)
        valid = np.zeros((nenv, 1), bool)
    step = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    grid = max(1, nodes)
    tails = ((count, 27), (count, 27), (count,), (count, 27), (count, 27, 3), (count, 27, 3), (count,),
             (grid,), (grid, 3), (grid, 3), (count, 3), (count, 3, 3), (count, 3))
    outputs = [np.empty((nenv, *tail), np.int32 if name == 'node_index' else
                        bool if name in ('neighbor_valid', 'updated') else np.float32)
               for name, tail in zip(BINDING.writes, tails, strict=True)]
    data = ParticleData(nenv, np.float32, position, mass, velocity, affine, valid, step, *outputs)
    result = program.simulate(data)
    return Transfer(*(getattr(result, name)[:, :nodes if name.startswith('grid_') else particles]
                      for name in BINDING.writes))
