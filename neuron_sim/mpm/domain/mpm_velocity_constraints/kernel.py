"""Joint nodal velocity projection by a three-column one-sided Jacobi SVD."""

from collections import namedtuple
from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY, held
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('mpm_velocity_constraints', (
    'mass', 'momentum', 'direction', 'wall_velocity', 'enabled', 'node_index', 'weight',
    'particle_valid', 'neighbor_valid'), (
    'momentum', 'velocity', 'impulse', 'reaction', 'rank', 'redundant', 'conflict', 'particle_velocity'))
Projection = namedtuple('Projection', BINDING.writes)
ProjectionData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
EPS = 2.**-23


@dataclass(frozen=True)
class Model:
    nnode: int
    nboundary: int
    nparticle: int
    nneighbor: int
    _cache: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


class _Work:
    """Own temporary slots until the end of a rotation or projection phase."""

    def __init__(self, cx):
        self.cx = cx
        self.tiles = []

    def own(self, tile):
        self.tiles.append(tile)
        return tile

    def release(self, *keep):
        for tile in self.tiles:
            if tile not in keep:
                self.cx.release(tile)
        self.tiles = list(keep)

    def op(self, kind, left, right=None):
        return self.own(self.cx.binary(kind, left, right))

    def choose(self, mask, yes, no):
        return self.own(self.cx.select(mask, yes, no))

    def inverse(self, value, root=False):
        primitive = emit_rsqrt if root else emit_recip
        kind = 'rsqrt_exact' if root else 'recip_exact'
        return self.own(primitive(self.cx, value, seed=lambda ctx, arg: ctx.binary(kind, arg), steps=0))

    def scale(self, matrix, column):
        result = self.own(self.cx.temp(*matrix.shape))
        self.cx.ops.append(('columns', result.ref(), matrix.ref(), column.ref()))
        self.cx.instructions['Vector'] += 1
        return result

    def masked(self, matrix, column):
        result = self.op('fill', matrix, 0.)
        self.cx.ops.append(('masked', result.ref(), matrix.ref(), column.ref()))
        self.cx.instructions['Vector'] += 1
        return result

    def dot(self, left, right):
        product = self.op('mul', left, right)
        result = self.own(self.cx.temp(left.shape[0], 1))
        self.cx.issue('sum_cols', result, product)
        return result

    def total(self, terms):
        first, *rest = terms
        for term in rest:
            first = self.op('add', first, term)
        return first


def _rotate(cx, first, second, width):
    work = _Work(cx)
    op = work.op
    left, right = first.cols(0, width), second.cols(0, width)
    norm_left, norm_right = work.dot(left, left), work.dot(right, right)
    cross = work.dot(left, right)
    rotate = op('greater', op('mul', cross, cross), op('scale', op('mul', norm_left, norm_right), EPS**2))
    gap = op('sub', norm_right, norm_left)
    twice = op('scale', cross, 2.)
    square = op('add', op('mul', gap, gap), op('mul', twice, twice))
    rotate = op('mul', rotate, op('ge', square, 2.**-126))
    safe = work.choose(rotate, square, 1.)
    radius = op('mul', safe, work.inverse(safe, root=True))
    denominator = op('add', op('abs', gap), radius)
    signed = work.choose(op('lt', gap, 0.), op('neg', twice), twice)
    tangent = work.choose(rotate, op('mul', signed, work.inverse(denominator)), 0.)
    cosine = work.inverse(op('offset', op('mul', tangent, tangent), 1.), root=True)
    sine = op('mul', cosine, tangent)
    work.release(cosine, sine)
    new_left = op('sub', work.scale(first, cosine), work.scale(second, sine))
    new_right = op('add', work.scale(first, sine), work.scale(second, cosine))
    cx.issue('copy', first, new_left)
    cx.issue('copy', second, new_right)
    work.release()


def _modes(cx, axes, count):
    """Rotate [A; I] together, returning columns of A V, V and retained 1/sigma²."""
    nodes, width = axes[0].shape
    columns = [cx.temp(nodes, width + 3) for _ in axes]
    for axis, column in enumerate(columns):
        cx.issue('copy', column.cols(0, width), axes[axis])
        cx.issue('fill', column.cols(width, 3), column.cols(width, 3), 0.)
        cx.issue('fill', column.cols(width + axis), column.cols(width + axis), 1.)
    for _ in range(5):
        for first, second in ((0, 1), (0, 2), (1, 2)):
            _rotate(cx, columns[first], columns[second], width)
    work = _Work(cx)
    op = work.op
    squares = [work.dot(col.cols(0, width), col.cols(0, width)) for col in columns]
    maximum = squares[0]
    for value in squares[1:]:
        maximum = work.choose(op('greater', maximum, value), maximum, value)
    size = work.choose(op('ge', count, 3.), count, 3.)
    cutoff = op('mul', maximum, op('scale', op('mul', size, size), EPS**2))
    keep = [op('greater', value, cutoff) for value in squares]
    rank = work.total(keep)
    inverse = [work.choose(mask, work.inverse(work.choose(mask, value, 1.)), 0.)
               for mask, value in zip(keep, squares, strict=True)]
    work.release(rank, *inverse)
    return rank, columns, inverse


def _components(cx, field, mask):
    nodes, width = mask.shape
    result = []
    for axis in range(3):
        component = cx.temp(nodes, width)
        cx.issue('fill', component, component, 0.)
        for slot in range(width):
            cx.issue('copy_if', component.cols(slot), field.cols(3 * slot + axis), mask.cols(slot))
        result.append(component)
    return result


def _reaction(cx, axes, multiplier, mass):
    nodes, width = multiplier.shape
    reaction = cx.temp(width, 3)
    work = _Work(cx)
    signed = work.scale(multiplier, work.op('neg', mass))
    for axis, direction in enumerate(axes):
        terms = cx.binary('mul', signed, direction)
        total = cx.binary('fill', terms.rows(0, 1), 0.)
        for node in range(nodes):
            cx.issue('add', total, total, terms.rows(node, 1))
        for slot in range(width):
            cx.issue('copy', reaction.rows(slot, 1).cols(axis), total.cols(slot))
        cx.release(total)
        cx.release(terms)
    work.release()
    return reaction


def emit(cx):
    fields = cx.fields
    mass, momentum, direction, wall, enabled = (fields[name] for name in BINDING.reads[:5])
    nodes, width = enabled.shape
    work = _Work(cx)
    op = work.op
    # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    occupied = op('greater', mass, op('fill', mass, NODE_TINY))
    free = work.masked(work.scale(momentum, work.inverse(work.choose(occupied, mass, 1.))), occupied)
    active = work.scale(op('copy', enabled), occupied)
    count = work.own(cx.temp(nodes, 1))
    cx.issue('sum_cols', count, active)
    raw = _components(cx, direction, active)
    walls = _components(cx, wall, active)
    square = work.total(op('mul', part, part) for part in raw)
    normalize = work.inverse(work.choose(active, square, 1.), root=True)
    axes = [op('mul', part, normalize) for part in raw]
    target = work.total(op('mul', part, speed) for part, speed in zip(axes, walls, strict=True))
    rhs = op('sub', target, work.total(work.scale(part, free.cols(axis)) for axis, part in enumerate(axes)))
    for tile in raw + walls:
        cx.release(tile)
    work.release(free, count, *axes, target, rhs)
    rank, columns, inverse = _modes(cx, axes, count)
    dependent = op('greater', count, rank)
    fitted = op('fill', target, 0.)
    scale = op('offset', op('abs', target), 1.)
    delta = op('fill', free, 0.)
    multiplier = op('fill', target, 0.)
    for column, factor in zip(columns, inverse, strict=True):
        response = column.cols(0, width)
        projected = work.scale(response, op('mul', work.dot(response, target), factor))
        cx.issue('add', fitted, fitted, projected)
        cx.issue('add', scale, scale, op('abs', projected))
        step = op('mul', work.dot(response, rhs), factor)
        cx.issue('add', delta, delta, work.scale(column.cols(width, 3), step))
        cx.issue('add', multiplier, multiplier, work.scale(response, op('mul', step, factor)))
        cx.release(column)
        cx.release(factor)
        work.release(free, count, *axes, target, rhs, dependent, fitted, scale, delta, multiplier)
    failures = op('greater', op('abs', op('sub', fitted, target)), op('scale', scale, 16 * EPS))
    failed = work.own(cx.temp(nodes, 1))
    cx.issue('sum_cols', failed, failures)
    conflict = op('mul', dependent, op('ge', failed, 1.))
    redundant = op('sub', dependent, conflict)
    accept = op('mul', op('ge', count, 1.), op('lt', conflict, 1.))
    change = work.masked(delta, accept)
    impulse = work.scale(change, mass)
    velocity = op('add', free, change)
    updated = op('add', momentum, impulse)
    reaction = _reaction(cx, axes, work.masked(multiplier, accept), mass)
    flags = []
    for source in (rank, redundant, conflict):
        dest = cx.temp(nodes, 1, nl.int32)
        cx.issue('copy', dest, source)
        flags.append(dest)
    cx.release(rank)
    work.release(updated, velocity, impulse)
    fields['grid_velocity'] = velocity
    particle = fields['particle_velocity'] = cx.temp(fields['weight'].shape[0], 3)
    mpm_grid_to_particle.emit(cx)
    return updated, velocity, impulse, reaction, *flags, particle


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'masked':
            matrix = _conv._view(slots, left)
            mask = _conv._view(slots, right).view(nl.uint32).broadcast(3, matrix.shape[3])
            nisa.tensor_copy_predicated(dst=_conv._view(slots, dest), src=matrix, predicate=mask)
        elif kind == 'columns':
            matrix = _conv._view(slots, left)
            column = _conv._view(slots, right)
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=matrix, data2=column.broadcast(3, matrix.shape[3]),
                               op=nl.multiply, engine=nisa.vector_engine)
        else:
            mpm_grid_to_particle.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nnode=None, nboundary=None, nparticle=None, nneighbor=None):
    if m is not None:
        sizes = (nnode, nboundary, nparticle, nneighbor)
        if sizes == (None,) * 4:
            sizes = (m.nnode, m.nboundary, m.nparticle, m.nneighbor)
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nnode=sizes[0], nboundary=sizes[1],
                                                           nparticle=sizes[2], nneighbor=sizes[3]))
    if any(type(size) is not int or size < 1 for size in (nnode, nboundary, nparticle, nneighbor)):
        raise ValueError('expected positive physical capacities')
    cx = _conv.Context(G)
    vectors = (nnode, 3 * nboundary)
    stencil = (nparticle, nneighbor)
    tails = ((nnode, 1), (nnode, 3), vectors, vectors, (nnode, nboundary), stencil, stencil, (nparticle, 1), stencil)
    for name, tail in zip(BINDING.reads, tails, strict=True):
        integer = name in ('enabled', 'node_index', 'particle_valid', 'neighbor_valid')
        cx.fields[name] = cx.temp(*tail, nl.int32 if integer else nl.float32)
    results = tuple(tile.slot for tile in emit(cx))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(tails) + len(results)

    @nki.jit
    def kernel(mass, momentum, direction, wall_velocity, enabled, node_index, weight, particle_valid, neighbor_valid):
        slots = [nl.ndarray(shape, types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        sources = (mass, momentum, direction, wall_velocity, enabled, node_index, weight,
                   particle_valid, neighbor_valid)
        for num, source in enumerate(sources):
            nisa.dma_copy(dst=slots[num], src=source)
        _execute(slots, ops)
        outputs = []
        for num in results:
            output = nl.ndarray(shapes[num], types[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[num])
            outputs.append(output)
        return tuple(outputs)

    dtypes = tuple(np.int32 if kind == nl.int32 else np.float32 for kind in types[:len(tails)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(tails)], dtypes)


def prepare(mass, momentum, direction, wall_velocity, enabled, node_index, weight, particle_valid, neighbor_valid):
    """Validate logical inputs, broadcast shared walls and pad empty slot axes."""
    if any(value.dtype != np.float32 for value in (mass, momentum, direction, wall_velocity, weight)):
        raise TypeError('expected float32 projection inputs')
    if any(value.dtype != np.bool_ for value in (enabled, particle_valid, neighbor_valid)):
        raise TypeError('expected boolean masks')
    if mass.ndim != 2 or momentum.shape != (*mass.shape, 3) or (mass < 0).any():
        raise ValueError('expected nonnegative mass and xyz momentum')
    if enabled.ndim != 3 or enabled.shape[:2] != mass.shape:
        raise ValueError('expected enabled on (env, node, boundary)')
    if node_index.dtype.kind not in 'iu' or node_index.ndim != 3 or node_index.shape[0] != len(mass):
        raise ValueError('expected integer indices on (env, particle, neighbor)')
    if (weight.shape != node_index.shape or neighbor_valid.shape != weight.shape
            or particle_valid.shape != weight.shape[:2]):
        raise ValueError('inconsistent PIC stencil')
    environments, nodes, boundaries = enabled.shape
    _, particles, neighbors = weight.shape
    active = particle_valid[..., None] & neighbor_valid & (weight != 0)
    if (active & ((node_index < 0) | (node_index >= nodes))).any():
        raise IndexError('active node index outside grid')

    def expand(value):
        return np.broadcast_to(value[:, None] if value.ndim == 3 else value, (*enabled.shape, 3))

    direction, wall_velocity = expand(direction), expand(wall_velocity)
    if (enabled & held(mass)[..., None] & (direction == 0).all(axis=-1)).any():
        raise ValueError('active constraints require nonzero directions')
    if not boundaries:
        enabled = np.zeros((*mass.shape, 1), bool)
        direction = wall_velocity = np.zeros((*enabled.shape, 3), np.float32)
    if not neighbors:
        node_index = np.zeros((*particle_valid.shape, 1), np.int32)
        neighbor_valid = np.zeros(node_index.shape, bool)
        weight = np.zeros(node_index.shape, np.float32)
    model = Model(nodes, max(boundaries, 1), particles, max(neighbors, 1))
    values = locals()
    fields = {name: values[name] for name in BINDING.reads}
    fields.update(velocity=np.empty_like(momentum), impulse=np.empty_like(momentum),
                  reaction=np.empty((environments, model.nboundary, 3), np.float32),
                  rank=np.empty(mass.shape, np.int32), redundant=np.empty(mass.shape, bool),
                  conflict=np.empty(mass.shape, bool),
                  particle_velocity=np.empty((*particle_valid.shape, 3), np.float32))
    return model, ProjectionData(environments, np.float32, **fields)


def run(mass, momentum, direction, wall_velocity, enabled, node_index, weight, particle_valid, neighbor_valid):
    model, state = prepare(**locals())
    result, _ = _conv.run_segment(model, state, BINDING.segment)
    return Projection(*(getattr(result, name) for name in BINDING.writes))._replace(
        reaction=result.reaction[:, :enabled.shape[-1]])
