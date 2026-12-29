"""Bidirectional, conservative transfer on aligned 2:1 MPM levels."""

from collections import namedtuple
from dataclasses import dataclass, field
from itertools import product
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('mpm_grid_transfer',
                  ('mass', 'momentum', 'source_valid', 'target_valid', 'position', 'particle_valid', 'to_fine'),
                  ('transferred', 'remaining_mass', 'remaining_momentum', 'grid_mass', 'grid_momentum',
                   'grid_velocity', 'updated', 'particle_velocity_new'))
GridTransfer = namedtuple('GridTransfer', BINDING.writes)
TransferData = make_data_class(BINDING.reads + BINDING.writes)
MASKS = ('source_valid', 'target_valid', 'particle_valid', 'to_fine', 'transferred', 'updated')


@dataclass(frozen=True)
class Model:
    coarse: tuple
    fine: tuple
    regions: int
    particles: int
    origin: tuple
    spacing: tuple
    kernels: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self.kernels:
            self.kernels[key] = factory()
        return self.kernels[key]

    @property
    def nodes(self):
        return max(1, prod(self.coarse), prod(self.fine))

    def geometry(self):
        size = self.nodes
        table = np.zeros((size + 6, size), np.float32)
        coarse, fine = (list(product(*map(range, shape))) for shape in (self.coarse, self.fine))
        for parent, center in enumerate(coarse):
            table[size:size + 3, parent] = center
        for child, point in enumerate(fine):
            table[size + 3:, child] = point
            for parent, center in enumerate(coarse):
                table[parent, child] = prod(max(0., 1 - .5 * abs(2 * low - high))
                                            for low, high in zip(center, point, strict=True))
        return table


def _view_op(cx, op, source, shape):
    result = cx.temp(*shape)
    cx.ops.append((op, result.ref(), source.ref(), None))
    cx.instructions['Vector'] += 1
    return result


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op in ('expand', 'transpose', 'sum_rows'):
            src, dst = _conv._view(slots, left), _conv._view(slots, dest)
            if op == 'expand':
                if src.shape[2] != dst.shape[2]:
                    src = src.broadcast(2, dst.shape[2])
                if src.shape[3] != dst.shape[3]:
                    src = src.broadcast(3, dst.shape[3])
            else:
                src = src.permute((0, 1, 3, 2))
            if op == 'sum_rows':
                nisa.tensor_reduce(dst=dst, data=src, axis=(3,), op=nl.add, engine=nisa.vector_engine)
            else:
                nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _positive(cx, value, floor=0.):
    zero = cx.binary('fill', value, floor)
    mask = cx.binary('greater', value, zero)
    cx.release(zero)
    return mask


def _union(cx, regions):
    count = _view_op(cx, 'sum_rows', regions, (regions.shape[1], 1))
    mask = _positive(cx, count)
    cx.release(count)
    return mask


def _direction(cx, fine, coarse):
    flag = _view_op(cx, 'expand', cx.fields['to_fine'], fine.shape)
    cx.issue('copy_if', coarse, fine, flag)
    cx.release(flag)
    return coarse


def _inverse(cx, total, mask):
    return emit_recip_or(cx, total, mask, 0., seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)


def _normalize(cx, weights, enabled):
    total = cx.temp(weights.shape[0], 1)
    cx.issue('sum_cols', total, weights)
    active = _positive(cx, total)
    cx.issue('mul', active, active, enabled)
    inverse = _inverse(cx, total, active)
    scale = _view_op(cx, 'expand', inverse, weights.shape)
    cx.issue('mul', weights, weights, scale)
    _release(cx, total, inverse, scale)
    return active


def _transfer(cx, overlap):
    mass, momentum = cx.fields['mass'], cx.fields['momentum']
    selected = _union(cx, cx.fields['source_valid'])
    positive = _positive(cx, mass)
    cx.issue('mul', selected, selected, positive)
    cx.release(positive)
    allowed = _union(cx, cx.fields['target_valid'])
    row = _view_op(cx, 'transpose', allowed, (1, mass.shape[0]))
    weights = _direction(cx, overlap, _view_op(cx, 'transpose', overlap, overlap.shape))
    cx.issue('mul_rows', weights, weights, row)
    moved = _normalize(cx, weights, selected)
    _release(cx, selected, allowed, row)
    grid_momentum = cx.temp(*momentum.shape)
    grid_mass = cx.temp(*mass.shape)
    for component in range(4):
        source = mass if not component else momentum.cols(component - 1)
        output = grid_mass if not component else grid_momentum.cols(component - 1)
        donor = cx.select(moved, source, 0.)
        terms = _view_op(cx, 'expand', donor, weights.shape)
        cx.issue('mul', terms, terms, weights)
        total = _view_op(cx, 'sum_rows', terms, mass.shape)
        cx.issue('copy', output, total)
        _release(cx, terms, donor, total)
    cx.release(weights)
    keep = cx.binary('lt', moved, 1.)
    keep_xyz = _view_op(cx, 'expand', keep, momentum.shape)
    remaining = cx.select(keep, mass, 0.)
    residual = cx.select(keep_xyz, momentum, 0.)
    _release(cx, keep, keep_xyz)
    # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    occupied = _positive(cx, grid_mass, NODE_TINY)
    inverse = _inverse(cx, grid_mass, occupied)
    velocity = _view_op(cx, 'expand', inverse, momentum.shape)
    cx.issue('mul', velocity, velocity, grid_momentum)
    cx.release(inverse)
    return moved, remaining, residual, grid_mass, grid_momentum, velocity, occupied


def _sample(cx, model, geometry, velocity, occupied):
    nodes, particles = model.nodes, model.particles
    coords = _direction(cx, geometry.rows(nodes + 3, 3), cx.binary('copy', geometry.rows(nodes, 3)))
    inside = cx.binary('copy', cx.fields['particle_valid'])
    row = _view_op(cx, 'transpose', occupied, (1, nodes))
    weights = _view_op(cx, 'expand', row, (particles, nodes))
    cx.release(row)
    for axis in range(3):
        position = cx.fields['position'].cols(axis)
        origin, spacing = model.origin[axis], model.spacing[axis]
        delta = cx.binary('offset', position, -float(origin))
        lower = cx.binary('ge', position, float(origin))
        cx.issue('mul', inside, inside, lower)
        cx.release(lower)
        levels = []
        for shape, step in ((model.coarse, 2 * spacing), (model.fine, spacing)):
            last = shape[axis] - 1
            upper = float(origin + np.float32(last) * step)
            coord = cx.binary('scale', delta, float(1 / step))
            end = cx.binary('ge', position, upper)
            limit = cx.binary('fill', position, float(last))
            cx.issue('copy_if', coord, limit, end)
            _release(cx, end, limit)
            levels.append((coord, cx.binary('le', position, upper)))
        (coarse, low_ok), (fine, high_ok) = levels
        _direction(cx, fine, coarse)
        _direction(cx, high_ok, low_ok)
        cx.issue('mul', inside, inside, low_ok)
        point = _view_op(cx, 'expand', coarse, weights.shape)
        node = _view_op(cx, 'expand', coords.rows(axis, 1), weights.shape)
        _release(cx, delta, coarse, fine, low_ok, high_ok)
        distance = cx.binary('sub', node, point)
        left = cx.binary('lt', distance, 0.)
        cx.issue('offset', distance, distance, 1.)
        cx.issue('offset', node, node, -1.)
        hat = cx.binary('sub', point, node)
        cx.issue('copy_if', hat, distance, left)
        _release(cx, point, node, distance, left)
        active = _positive(cx, hat)
        weight = cx.select(active, hat, 0.)
        cx.issue('mul', weights, weights, weight)
        _release(cx, hat, active, weight)
    updated = _normalize(cx, weights, inside)
    sampled = cx.temp(particles, 3)
    for axis in range(3):
        row = _view_op(cx, 'transpose', velocity.cols(axis), (1, nodes))
        terms = cx.binary('mul_rows', weights, row)
        cx.issue('sum_cols', sampled.cols(axis), terms)
        _release(cx, row, terms)
    _release(cx, inside, coords, weights)
    return updated, sampled


def _integer(cx, flag):
    integer = cx.temp(*flag.shape, nl.int32)
    cx.issue('copy', integer, flag)
    cx.release(flag)
    return integer


def emit(cx, model, geometry):
    masks = {name: cx.fields[name] for name in ('source_valid', 'target_valid', 'particle_valid', 'to_fine')}
    for name, mask in masks.items():
        cx.fields[name] = cx.binary('copy', mask)
    *grid, occupied = _transfer(cx, geometry.rows(0, model.nodes))
    updated, sampled = _sample(cx, model, geometry, grid[-1], occupied)
    cx.release(occupied)
    for name, mask in masks.items():
        cx.release(cx.fields[name])
        cx.fields[name] = mask
    return _integer(cx, grid[0]), *grid[1:], _integer(cx, updated), sampled


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(m, G):
    cx = _conv.Context(G)
    nodes, particles = m.nodes, m.particles
    tails = ((nodes, 1), (nodes, 3), (m.regions, nodes), (m.regions, nodes), (particles, 3), (particles, 1), (1, 1))
    for name, shape in zip(BINDING.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in MASKS else nl.float32)
    geometry = cx.temp(nodes + 6, nodes)
    results = tuple(tile.slot for tile in emit(cx, m, geometry))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(tails)
    table = np.broadcast_to(m.geometry(), shapes[inputs]).copy()
    cx.instructions['DMA'] = inputs + 1 + len(results)

    @nki.jit
    def kernel(mass, momentum, source_valid, target_valid, position, particle_valid, to_fine):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((mass, momentum, source_valid, target_valid, position, particle_valid, to_fine)):
            nisa.dma_copy(dst=slots[index], src=source)
        nisa.dma_copy(dst=slots[inputs], src=_conv.shared_constant(table))
        _execute(slots, ops)
        outputs = []
        for index in results:
            output = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    dtypes = tuple(np.int32 if name in MASKS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:inputs], dtypes)


def prepare(mass, momentum, source_valid, target_valid, source_shape, target_shape,
            position, particle_valid, origin, fine_spacing, *, to_fine):
    if not isinstance(to_fine, (bool, np.bool_)):
        raise TypeError('expected boolean direction')
    for shape in (source_shape, target_shape):
        sizes = np.asarray(shape)
        if sizes.shape != (3,) or sizes.dtype.kind not in 'iu' or any(size < 0 for size in sizes):
            raise ValueError('expected three nonnegative node counts')
    source, target = tuple(map(int, source_shape)), tuple(map(int, target_shape))
    origin, spacing = np.asarray(origin, np.float32), np.asarray(fine_spacing, np.float32)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('invalid origin')
    if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or any(step <= 0 for step in spacing.flat):
        raise ValueError('invalid fine spacing')
    if any(field.dtype != np.float32 for field in (mass, momentum, position)):
        raise TypeError('expected float32 fields')
    nenv = len(mass)
    if mass.shape != (nenv, prod(source)) or momentum.shape != (*mass.shape, 3):
        raise ValueError('inconsistent source fields')
    if (particle_valid.ndim != 2 or particle_valid.dtype != bool or len(particle_valid) != nenv
            or position.shape != (*particle_valid.shape, 3)):
        raise ValueError('inconsistent particle fields')
    masks = []
    for mask, shape in ((source_valid, source), (target_valid, target)):
        if mask.dtype != bool or mask.ndim not in (2, 3) or len(mask) != nenv or mask.shape[-1] != prod(shape):
            raise ValueError('invalid region mask')
        masks.append(mask[:, None] if mask.ndim == 2 else mask)
    levels = (source, target) if to_fine else (target, source)
    regions = max(1, *(mask.shape[1] for mask in masks))
    model = Model(*levels, regions, max(1, position.shape[1]), tuple(origin), tuple(np.broadcast_to(spacing, (3,))))
    nodes, particles = model.nodes, model.particles
    fields = {'to_fine': np.full(nenv, to_fine, bool)}
    for name, value, size in (('mass', mass, nodes), ('momentum', momentum, nodes),
                              ('position', position, particles), ('particle_valid', particle_valid, particles)):
        fields[name] = np.zeros((nenv, size, *value.shape[2:]), value.dtype)
        fields[name][:, :value.shape[1]] = value
    for name, mask in zip(('source_valid', 'target_valid'), masks, strict=True):
        fields[name] = np.zeros((nenv, regions, nodes), bool)
        fields[name][:, :mask.shape[1], :mask.shape[2]] = mask
    for name in BINDING.writes:
        size = particles if name in ('updated', 'particle_velocity_new') else nodes
        tail = (3,) if 'momentum' in name or 'velocity' in name else ()
        fields[name] = np.empty((nenv, size, *tail), bool if name in MASKS else np.float32)
    return model, TransferData(nenv, np.float32, **fields)


def unpack(data, source_shape, target_shape, particles):
    sizes = (prod(source_shape),) * 3 + (prod(target_shape),) * 3 + (particles,) * 2
    return GridTransfer(*(getattr(data, name)[:, :size] for name, size in zip(BINDING.writes, sizes, strict=True)))


def run(mass, momentum, source_valid, target_valid, source_shape, target_shape,
        position, particle_valid, origin, fine_spacing, *, to_fine):
    model, data = prepare(**locals())
    output, _ = _conv.run_segment(model, data, BINDING.segment)
    return unpack(output, source_shape, target_shape, position.shape[1])
