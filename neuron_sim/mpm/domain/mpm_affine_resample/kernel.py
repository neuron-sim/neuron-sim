"""Device-side fixed-slot APIC resampling and node-owned grid reconstruction."""

from collections import namedtuple
from dataclasses import dataclass
from functools import reduce
from itertools import product
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.mpm.core.mpm_particle_to_grid import Grid
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

PARTICLES = ('particle_position', 'particle_velocity', 'particle_mass', 'volume', 'material',
             'particle_valid', 'deformation_gradient', 'affine', 'history')
REQUEST = ('source_slot', 'target_slot', 'target_weight', 'offset')
DIAGNOSTICS = ('unhandled', 'center', 'velocity', 'source_moment', 'target_moment', 'grid_mass', 'grid_momentum')
BINDING = Binding('mpm_affine_resample', PARTICLES + REQUEST, PARTICLES + DIAGNOSTICS)
Data = make_data_class(BINDING.reads + DIAGNOSTICS)
Result = namedtuple('Result', ('particles', *DIAGNOSTICS))
AXES = range(3)


@dataclass(frozen=True)
class Spec:
    nparticle: int
    requests: int
    sources: int
    targets: int
    history_width: int
    grid_shape: tuple
    origin: tuple = (0, 0, 0)
    spacing: float | tuple = 1.


def _expand(tile, dst):
    if tile.shape[2] != dst.shape[2]:
        tile = tile.broadcast(2, dst.shape[2])
    if tile.shape[3] != dst.shape[3]:
        tile = tile.broadcast(3, dst.shape[3])
    return tile


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if op == 'where':
            mask = _conv._view(slots, right).view(nl.uint32)
            nisa.tensor_copy_predicated(dst=dst, src=_expand(src, dst), predicate=_expand(mask, dst))
        elif op == 'finite':
            nisa.activation(dst=dst, data=src, op=nl.is_finite)
        elif op == 'equal':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == 'sum_rows':
            nisa.tensor_reduce(dst=dst, data=src, axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        elif op in ('product', 'difference', 'xor'):
            func = nl.multiply if op == 'product' else nl.subtract if op == 'difference' else nl.bitwise_xor
            nisa.tensor_tensor(dst=dst, data1=_expand(src, dst), data2=_expand(_conv._view(slots, right), dst),
                               op=func, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


class _Graph:
    """Broadcast operations on request rows, particle rows or node rows."""

    def __init__(self, cx):
        self.cx = cx

    def op(self, name, dst, src, rhs=None):
        self.cx.ops.append((name, dst.ref(), src.ref(), rhs.ref() if isinstance(rhs, _conv.Tile) else rhs))
        self.cx.instructions['Scalar' if name == 'finite' else 'Vector'] += 1
        return dst

    def constant(self, shape, value, dtype=nl.float32):
        dst = self.cx.temp(*shape, dtype)
        self.cx.issue('fill', dst, dst, value)
        return dst

    def equal(self, src, value):
        return self.op('equal', self.cx.temp(*src.shape), src, value)

    def finite(self, src):
        return self.op('finite', self.cx.temp(*src.shape), src)

    def choose(self, mask, src, fallback=0., dtype=nl.float32):
        shape = (max(mask.shape[0], src.shape[0]), src.shape[1])
        if isinstance(fallback, _conv.Tile):
            dst = self.cx.temp(*fallback.shape, dtype)
            self.cx.issue('copy', dst, fallback)
        else:
            dst = self.constant(shape, fallback, dtype)
        return self.op('where', dst, src, mask)

    def mul(self, left, right):
        shape = tuple(map(max, left.shape, right.shape))
        return self.op('product', self.cx.temp(*shape), left, right)

    def sub(self, left, right):
        shape = tuple(map(max, left.shape, right.shape))
        return self.op('difference', self.cx.temp(*shape), left, right)

    def add(self, left, right):
        return self.cx.binary('add', left, right)

    def total(self, terms):
        return reduce(self.add, terms)

    def every(self, terms):
        return reduce(self.mul, terms)

    def positive(self, src):
        return self.cx.binary('greater', src, self.constant(src.shape, 0.))

    def not_(self, mask):
        return self.equal(mask, 0.)

    def require(self, mask, condition):
        return self.not_(self.mul(mask, self.not_(condition)))

    def join(self, parts):
        return _math._join(self.cx, *parts)


def _coordinates(graph, points, axes):
    cx = graph.cx
    inside, coords = [], []
    for axis, (count, start, step, upper) in enumerate(axes):
        value = points.cols(axis)
        inside.extend((cx.binary('ge', value, start), cx.binary('le', value, upper)))
        coord = cx.binary('scale', cx.binary('offset', value, -start), 1. / step)
        coords.append(graph.choose(cx.binary('ge', value, upper), graph.constant(value.shape, float(count - 1)), coord))
    return graph.every(inside), coords


def _covariance(graph, coords, axes):
    diagonal = []
    for coord, (count, _, step, _) in zip(coords, axes, strict=True):
        base = graph.total(graph.cx.binary('ge', coord, float(node)) for node in range(1, count))
        fraction = graph.sub(coord, base)
        complement = graph.sub(graph.constant(coord.shape, 1.), fraction)
        diagonal.append(graph.cx.binary('scale', graph.mul(fraction, complement), step * step))
    return diagonal


def _moment(graph, left, right, diagonal, affine=None):
    rows = []
    if affine is not None:
        support = graph.join(diagonal)
    for axis in AXES:
        row = graph.mul(left.cols(axis), right)
        if affine is None:
            graph.cx.issue('add', row.cols(axis), row.cols(axis), diagonal[axis])
        else:
            row = graph.add(row, graph.mul(affine.cols(3 * axis, 3), support))
        rows.append(row)
    return graph.join(rows)


def _fit(graph, cross, moment):
    """Cyclic symmetric Jacobi; rows of basis are the principal directions."""
    cx = graph.cx
    diagonal = [moment.cols(4 * axis) for axis in AXES]
    shape = diagonal[0].shape
    zero, one = (graph.constant(shape, value) for value in (0., 1.))
    basis = [graph.join(one if col == row else zero for col in AXES) for row in AXES]
    off = [moment.cols(index) for index in (5, 2, 1)]
    for _ in range(4):
        for first, second, other in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            coupling = off[other]
            half = cx.binary('scale', graph.sub(diagonal[second], diagonal[first]), .5)
            norm2 = graph.add(graph.mul(half, half), graph.mul(coupling, coupling))
            moving = graph.positive(graph.mul(coupling, coupling))
            root = graph.mul(norm2, emit_rsqrt(cx, graph.choose(moving, norm2, 1.)))
            signed = graph.choose(cx.binary('lt', half, 0.), cx.binary('neg', root), root)
            tangent = graph.mul(coupling, emit_recip_or(cx, graph.add(half, signed), moving, 0.))
            cosine = graph.choose(moving, emit_rsqrt(cx, graph.add(one, graph.mul(tangent, tangent))), one)
            sine = graph.mul(tangent, cosine)
            shift = graph.mul(tangent, coupling)
            diagonal[first] = graph.sub(diagonal[first], shift)
            diagonal[second] = graph.add(diagonal[second], shift)
            off[other] = zero
            for table, head, tail in ((off, second, first), (basis, first, second)):
                left, right = table[head], table[tail]
                table[head] = graph.sub(graph.mul(cosine, left), graph.mul(sine, right))
                table[tail] = graph.add(graph.mul(sine, left), graph.mul(cosine, right))
    largest = reduce(lambda left, right: graph.choose(cx.binary('greater', left, right), left, right), diagonal)
    cutoff = cx.binary('scale', largest, 3. * 2.**-23)
    visible = [cx.binary('greater', value, cutoff) for value in diagonal]
    transpose = graph.join(basis)
    axes = _math.emit_mat_t(cx, transpose)
    missing = graph.join(graph.choose(graph.not_(visible[axis]), basis[axis]) for axis in AXES)
    inverse = graph.join(graph.mul(emit_recip_or(cx, diagonal[axis], visible[axis], 0.), basis[axis]) for axis in AXES)
    projection = _math.emit_mat_mat(cx, axes, missing)
    corrected = graph.sub(cross, _math.emit_mat_mat(cx, projection, _math.emit_mat_t(cx, cross)))
    return _math.emit_mat_mat(cx, corrected, _math.emit_mat_mat(cx, axes, inverse))


def _requests(graph, spec, axes):
    cx = graph.cx
    position, speed, mass, volume, material, valid, gradient, affine, history = (cx.fields[key] for key in PARTICLES)
    source, target, weight, offset = (cx.fields[key] for key in REQUEST)
    capacity = range(spec.nparticle)
    shape = (spec.requests, 1)
    inside, coords = _coordinates(graph, position, axes)
    intrinsic = graph.join(_covariance(graph, coords, axes))
    usable = graph.every((inside, cx.binary('copy', valid), graph.positive(mass), graph.positive(volume),
                          graph.finite(mass), graph.finite(volume), cx.binary('ge', material, 0)))
    checks = []
    source_masks = []
    records = []
    for index in range(spec.sources):
        slot = source.cols(index)
        masks = [graph.equal(slot, number) for number in capacity]
        source_masks.append(masks)
        selected = [graph.mul(mask, usable.rows(number, 1)) for number, mask in enumerate(masks)]
        checks.append(graph.add(graph.equal(slot, -1), graph.total(selected)))

        def gather(field, masks=selected):
            result = graph.constant((spec.requests, field.shape[1]), 0.)
            for number, mask in enumerate(masks):
                graph.op('where', result, field.rows(number, 1), mask)
            return result

        records.append(tuple(map(gather, (position, speed, mass, volume, gradient, affine, history, intrinsic))))
    counts = [graph.total(column) for column in zip(*source_masks, strict=True)]
    owned = [graph.positive(count) for count in counts]
    phase = graph.constant(shape, 0, nl.int32)
    anchors = [graph.constant((spec.requests, 3), 0.) for _ in range(2)]
    for number in reversed(capacity):
        for dst, field in zip((phase, *anchors), (material, position, speed), strict=True):
            graph.op('where', dst, field.rows(number, 1), owned[number])
    for number in capacity:
        bits = graph.op('xor', cx.temp(*shape, nl.int32), phase, material.rows(number, 1))
        checks.append(graph.require(owned[number], graph.equal(bits, 0)))

    total = graph.total(record[2] for record in records)
    checks.append(graph.positive(total))
    inverse = emit_recip_or(cx, total, checks[-1], 0.)
    fractions = [graph.mul(record[2], inverse) for record in records]

    def average(index, anchor=None):
        terms = [graph.mul(fraction, record[index] if anchor is None else graph.sub(record[index], anchor))
                 for record, fraction in zip(records, fractions, strict=True)]
        return graph.total(terms) if anchor is None else graph.add(anchor, graph.total(terms))

    center, mean = (average(index, anchor) for index, anchor in enumerate(anchors))
    before, cross = [], []
    for record in records:
        relative = graph.sub(record[0], center)
        diagonal = [record[7].cols(axis) for axis in AXES]
        before.append(graph.mul(record[2], _moment(graph, relative, relative, diagonal)))
        momentum = _moment(graph, graph.sub(record[1], mean), relative, diagonal, record[5])
        cross.append(graph.mul(record[2], momentum))

    target_masks, offsets, weights = [], [], []
    for index in range(spec.targets):
        amount = weight.cols(index)
        finite = graph.finite(amount)
        active = graph.mul(finite, graph.positive(amount))
        shift = offset.cols(3 * index, 3)
        finite_shift = graph.every(graph.finite(shift.cols(axis)) for axis in AXES)
        checks.extend((finite, cx.binary('ge', amount, 0.), graph.require(active, finite_shift)))
        masks = [graph.mul(active, graph.equal(target.cols(index), number)) for number in capacity]
        target_masks.append(masks)
        checks.append(graph.require(active, graph.total(masks)))
        offsets.append(graph.choose(graph.mul(active, finite_shift), shift))
        weights.append(graph.choose(active, amount))
    destinations = [graph.total(column) for column in zip(*target_masks, strict=True)]
    for number in capacity:
        occupied = graph.mul(cx.binary('copy', valid.rows(number, 1)), graph.not_(owned[number]))
        checks.append(graph.require(graph.positive(destinations[number]), graph.not_(occupied)))
    normalization = graph.total(weights)
    checks.append(graph.positive(normalization))
    inverse = emit_recip_or(cx, normalization, checks[-1], 0.)
    shares = [graph.mul(amount, inverse) for amount in weights]
    shift = graph.total(graph.mul(share, delta) for share, delta in zip(shares, offsets, strict=True))
    after, children = [], []
    for share, delta, amount in zip(shares, offsets, weights, strict=True):
        point = graph.add(center, graph.sub(delta, shift))
        supported, coords = _coordinates(graph, point, axes)
        checks.append(graph.require(graph.positive(amount), supported))
        relative = graph.sub(point, center)
        new_mass = graph.mul(share, total)
        after.append(graph.mul(new_mass, _moment(graph, relative, relative, _covariance(graph, coords, axes))))
        children.append((point, relative, new_mass))
    ready = graph.every(checks)
    accepted = ready
    for count in counts + destinations:
        claims = graph.op('sum_rows', cx.temp(1, 1), graph.mul(ready, count))
        conflict = graph.mul(graph.positive(count), cx.binary('ge', claims, 2.))
        accepted = graph.mul(accepted, graph.not_(conflict))
    target_moment = graph.choose(accepted, graph.total(after))
    fitted = _fit(graph, graph.choose(accepted, graph.total(cross)), target_moment)
    migrated = average(4), fitted, average(6)
    total_volume = graph.total(record[3] for record in records)
    output = []
    for share, (point, relative, new_mass) in zip(shares, children, strict=True):
        velocity = graph.add(mean, _math.emit_mat_vec(cx, fitted, relative))
        output.append((point, velocity, new_mass, graph.mul(share, total_volume), phase,
                       graph.constant(shape, 1, nl.int32), *migrated))
    unhandled = cx.temp(*shape, nl.int32)
    cx.issue('copy', unhandled, graph.not_(accepted))
    diagnostics = (unhandled, graph.choose(accepted, center), graph.choose(accepted, mean),
                   graph.choose(accepted, graph.total(before)), target_moment)
    return accepted, owned, target_masks, output, diagnostics


def _commit(graph, accepted, owned, masks, children):
    cx = graph.cx
    fields = [cx.fields[key] for key in PARTICLES]
    zeros = [graph.constant((1, field.shape[1]), 0, cx.dtypes[field.slot]) for field in fields]
    for number, source in enumerate(owned):
        rows = [field.rows(number, 1) for field in fields]
        deposits = [(mask[number], child) for mask, child in zip(masks, children, strict=True)]
        for claims, values in [(source, zeros), *deposits]:
            winning = graph.mul(accepted, claims)
            for request in range(accepted.shape[0]):
                for row, value in zip(rows, values, strict=True):
                    record = value.rows(request if value.shape[0] > 1 else 0, 1)
                    graph.op('where', row, record, winning.rows(request, 1))


def _scatter(graph, axes, nodes):
    cx = graph.cx
    position, speed, mass, _, _, valid, _, affine, _ = (cx.fields[key] for key in PARTICLES)
    inside, coords = _coordinates(graph, position, axes)
    live = graph.every((inside, cx.binary('copy', valid), graph.positive(mass)))
    grid_mass = graph.constant((nodes.shape[0], 1), 0.)
    grid_momentum = graph.constant(nodes.shape, 0.)
    persistent = set(range(len(cx.shapes))) - cx.free
    for number in range(position.shape[0]):
        weights, delta = [], []
        for axis in AXES:
            distance = graph.sub(nodes.cols(axis), coords[axis].rows(number, 1))
            hat = graph.sub(graph.constant(distance.shape, 1.), cx.binary('abs', distance))
            weights.append(graph.choose(graph.positive(hat), hat))
            delta.append(cx.binary('scale', distance, axes[axis][2]))
        weight = graph.every(weights)
        active = graph.mul(live.rows(number, 1), graph.positive(weight))
        deposited = graph.choose(active, graph.mul(weight, mass.rows(number, 1)))
        local = graph.choose(active, speed.rows(number, 1))
        for axis in AXES:
            column = graph.join(affine.rows(number, 1).cols(3 * row + axis) for row in AXES)
            local = graph.add(local, graph.mul(delta[axis], column))
        cx.issue('add', grid_mass, grid_mass, deposited)
        cx.issue('add', grid_momentum, grid_momentum, graph.choose(active, graph.mul(deposited, local)))
        for slot in set(range(len(cx.shapes))) - persistent - cx.free:
            rows, width = cx.shapes[slot][2:]
            cx.release(_conv.Tile(slot, 0, rows, 0, width))
    return grid_mass, grid_momentum


def emit(cx, model, constants):
    axes, nodes = constants
    graph = _Graph(cx)
    accepted, owned, masks, children, diagnostics = _requests(graph, model, axes)
    _commit(graph, accepted, owned, masks, children)
    cx.fields.update(zip(DIAGNOSTICS, (*diagnostics, *_scatter(graph, axes, nodes)), strict=True))


def build(m, G=1):
    axes = Grid(m.nparticle, m.origin, m.spacing, m.grid_shape).axes()
    if min(m.nparticle, m.requests, m.sources, m.targets, m.history_width) < 1:
        raise ValueError('particle, request and record dimensions must be positive')
    cx = _conv.Context(G)
    widths = (3, 3, 1, 1, 1, 1, 9, 9, m.history_width, m.sources, m.targets, m.targets, 3 * m.targets)
    integers = ('material', 'particle_valid', 'source_slot', 'target_slot')
    for key, width in zip(BINDING.reads, widths, strict=True):
        cx.fields[key] = cx.temp(m.nparticle if key in PARTICLES else m.requests, width,
                                 nl.int32 if key in integers else nl.float32)
    nodes = cx.temp(prod(m.grid_shape), 3)
    values = np.asarray(list(product(*map(range, m.grid_shape))), dtype=np.float32)
    coordinates = np.broadcast_to(values, cx.shapes[nodes.slot]).copy()
    emit(cx, m, (axes, nodes))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[key].slot for key in BINDING.writes)
    cx.instructions['DMA'] += len(widths) + 1 + len(outputs)

    @nki.jit
    def kernel(position, speed, mass, volume, material, valid, gradient, affine, history,
               source, target, weight, offset):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (position, speed, mass, volume, material, valid, gradient, affine, history,
                  source, target, weight, offset)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        nisa.dma_copy(dst=slots[13], src=_conv.shared_constant(coordinates))
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if key in integers else np.float32 for key in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(widths)], types)


def prepare(particles, source_slot, target_slot, target_weight, offset, grid_shape, origin=(0, 0, 0), spacing=1.):
    """Describe standalone resampling arrays without resolving any requests on the host."""
    nenv, capacity = particles.particle_mass.shape
    groups = source_slot.shape[:2]
    if (source_slot.ndim != 3 or target_slot.ndim != 3 or groups[0] != nenv or target_slot.shape[:2] != groups
            or target_weight.shape != target_slot.shape or offset.shape != (*target_slot.shape, 3)):
        raise ValueError('inconsistent request axes')
    if (particles.particle_valid.dtype != np.bool_ or any(field.dtype != np.int32 for field in
            (particles.material, source_slot, target_slot))):
        raise TypeError('expected boolean validity and int32 slots and materials')
    history = particles.history.shape[2:]
    tails = ((3,), (3,), (), (), (), (), (3, 3), (3, 3), history)
    for key, field, tail in zip(PARTICLES, particles, tails, strict=True):
        if field.shape != (nenv, capacity, *tail):
            raise ValueError(f'inconsistent particle axes: {key}')
        if key not in ('particle_valid', 'material') and field.dtype != np.float32:
            raise TypeError(f'expected float32: {key}')
    if target_weight.dtype != np.float32 or offset.dtype != np.float32:
        raise TypeError('expected float32 weights and offsets')
    spec = Spec(capacity, groups[1], source_slot.shape[2], target_slot.shape[2], prod(history),
                grid_shape, origin, spacing)
    grid = (nenv, prod(grid_shape))
    diagnostics = ((groups, bool), ((*groups, 3), np.float32), ((*groups, 3), np.float32),
                   ((*groups, 3, 3), np.float32), ((*groups, 3, 3), np.float32),
                   (grid, np.float32), ((*grid, 3), np.float32))
    return spec, Data(nenv, np.float32, *particles, source_slot, target_slot, target_weight, offset,
                      *(np.empty(shape, dtype) for shape, dtype in diagnostics))


def run(particles, source_slot, target_slot, target_weight, offset, grid_shape, origin=(0, 0, 0), spacing=1.):
    spec, data = prepare(particles, source_slot, target_slot, target_weight, offset, grid_shape, origin, spacing)
    output = build(spec).simulate(data)
    records = type(particles)(*(getattr(output, key) for key in PARTICLES))
    return Result(records, *(getattr(output, key) for key in DIAGNOSTICS))
