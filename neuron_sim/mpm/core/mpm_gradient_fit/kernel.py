"""Runtime weighted MPM fit by one-sided Jacobi rotations of three columns."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as mpm_grid_to_particle
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('mpm_gradient_fit',
                  ('position', 'grid_position', 'grid_velocity', 'node_index', 'weight', 'deformation_gradient',
                   'dt', 'particle_valid', 'neighbor_valid'),
                  ('neighbor_valid', 'valid', 'rank', 'projector', 'velocity_gradient', 'velocity',
                   'deformation_gradient', 'residual'))


class _Work:
    def __init__(self, cx):
        self.cx = cx
        self.scratch = []

    def save(self, tile):
        self.scratch.append(tile)
        return tile

    def finish(self, *keep):
        for tile in self.scratch:
            if tile not in keep:
                self.cx.release(tile)
        self.scratch.clear()

    def op(self, kind, left, right=None):
        if kind != 'mul_rows' and isinstance(right, _conv.Tile) and left.shape != right.shape:
            wide = self.save(self.cx.temp(*left.shape))
            self.cx.ops.append(('expand', wide.ref(), right.ref(), None))
            self.cx.instructions['Vector'] += 1
            right = wide
        return self.save(self.cx.binary(kind, left, right))

    def select(self, mask, yes, no):
        return self.save(self.cx.select(mask, yes, no))

    def reduce(self, tile, kind='sum_cols'):
        result = self.save(self.cx.temp(tile.shape[0], 1))
        self.cx.issue(kind, result, tile)
        return result

    def maximum(self, tile):
        return self.op('neg', self.reduce(self.op('neg', tile), 'min_cols'))

    def dot(self, left, right):
        return self.reduce(self.op('mul', left, right))

    def inverse(self, tile, mask):
        return self.save(emit_recip_or(self.cx, tile, mask, 0.))

    def root(self, tile):
        safe = self.select(tile, tile, 1.)
        return self.op('mul', tile, self.save(emit_rsqrt(self.cx, safe)))

    def product3(self, left, right):
        terms = [self.op('mul', first, second) for first, second in zip(left, right, strict=True)]
        return self.op('add', self.op('add', terms[0], terms[1]), terms[2])


def _rotate(cx, columns, axes, first, second):
    work = _Work(cx)
    op = work.op
    left, right = columns[first], columns[second]
    diff = op('sub', work.dot(right, right), work.dot(left, left))
    cross = op('scale', work.dot(left, right), 2.)
    magnitude = op('add', op('abs', diff), op('abs', cross))
    factor = work.inverse(magnitude, op('ge', magnitude, 2.**-126))
    diff = op('mul', diff, factor)
    cross = op('mul', cross, factor)
    norm = work.root(op('add', op('mul', diff, diff), op('mul', cross, cross)))
    denom = op('add', op('abs', diff), norm)
    signed = work.select(op('lt', diff, 0.), op('neg', cross), cross)
    tangent = op('mul', signed, work.inverse(denom, denom))
    cosine = work.save(emit_rsqrt(cx, op('offset', op('mul', tangent, tangent), 1.)))
    sine = op('mul', tangent, cosine)
    for matrix in (columns, axes):
        left, right = matrix[first], matrix[second]
        new_left = op('sub', op('mul', left, cosine), op('mul', right, sine))
        new_right = op('add', op('mul', right, cosine), op('mul', left, sine))
        cx.issue('copy', left, new_left)
        cx.issue('copy', right, new_right)
    work.finish()


def _center(cx, field, safe, active, weights):
    work = _Work(cx)
    op = work.op
    nodes = field.shape[0]
    table = work.save(cx.temp(nodes + 1, 1))
    cx.issue('fill', table, table, 0.)
    values = work.save(cx.temp(*weights.shape))
    bases, means, centered = [], [], []
    for axis in range(3):
        if nodes:
            cx.issue('copy', table.rows(0, nodes), field.cols(axis))
        cx.ops.append(('gather', values.ref(), table.ref(), safe.ref()))
        cx.instructions['GpSimd'] += cx.G
        base = op('fill', values.cols(0), 0.)
        for slot in reversed(range(weights.shape[1])):
            cx.issue('copy_if', base, values.cols(slot), active.cols(slot))
        delta = work.select(active, op('sub', values, base), 0.)
        mean = work.dot(delta, weights)
        bases.append(base)
        means.append(mean)
        centered.append(op('sub', delta, mean))
    work.finish(*bases, *means, *centered)
    return bases, means, centered


def emit(cx):
    position, grid, speed, index, weight, old, step, particles, neighbors = (cx.fields[key] for key in BINDING.reads)
    count, width = weight.shape
    work = _Work(cx)
    op = work.op
    masked = work.select(neighbors, weight, 0.)
    enabled = op('fill', weight, 0.)
    for slot in range(width):
        cx.issue('copy_if', enabled.cols(slot), masked.cols(slot), particles)
    # a slot weight at or below the smallest normal float32 takes no part: the reciprocal of the largest is inf
    active = op('greater', enabled, op('fill', enabled, NODE_TINY))
    positive = work.select(active, enabled, 0.)
    size = work.reduce(active)
    valid = op('ge', size, 1.)
    scaled = op('mul', positive, work.inverse(work.maximum(positive), valid))
    weights = op('mul', scaled, work.inverse(work.reduce(scaled), valid))
    safe = work.save(cx.temp(count, width, nl.int32))
    cx.issue('fill', safe, safe, grid.shape[0])
    cx.issue('copy_if', safe, index, active)
    origin, offset, distance = _center(cx, grid, safe, active, weights)
    reference, drift, change = _center(cx, speed, safe, active, weights)
    scale = work.root(weights)
    # the design in units of the stencil's reach (the largest centered node distance), as the reference's
    local = _Work(cx)
    reach, *others = [local.maximum(local.op('abs', component)) for component in distance]
    for value in others:
        reach = local.select(local.op('greater', value, reach), value, reach)
    unit = work.inverse(reach, local.op('gt', reach, NODE_TINY))
    weighted = local.op('mul', scale, unit)
    columns = [op('mul', component, weighted) for component in distance]
    local.finish()
    response = [op('mul', component, scale) for component in change]
    axes = [op('fill', position, 0.) for _ in range(3)]
    for axis in range(3):
        cx.issue('fill', axes[axis].cols(axis), size, 1.)
    for _ in range(4):
        for first, second in ((0, 1), (0, 2), (1, 2)):
            _rotate(cx, columns, axes, first, second)

    squares = [work.dot(column, column) for column in columns]
    largest = squares[0]
    for value in squares[1:]:
        largest = work.select(op('greater', value, largest), value, largest)
    cutoff = op('scale', work.select(op('ge', size, 3.), size, 3.), 2.**-23)
    # a rank cutoff at or below the smallest normal float32 leaves no gradient support: gradual underflow would
    # decide it (and a squared singular value there has an inf reciprocal)
    threshold = op('mul', largest, op('mul', cutoff, cutoff))
    normal = op('gt', threshold, NODE_TINY)
    keep = [op('mul', op('greater', value, threshold), normal) for value in squares]
    rank = op('add', op('add', keep[0], keep[1]), keep[2])
    inverse = [op('mul', work.inverse(squares[axis], keep[axis]), unit) for axis in range(3)]
    projector, slope = (work.save(cx.temp(count, 9)) for _ in range(2))
    velocity = work.save(cx.temp(count, 3))
    updated = op('copy', old)
    relative = [op('sub', op('sub', work.select(valid, position.cols(axis), 0.), origin[axis]), offset[axis])
                for axis in range(3)]
    residual = op('fill', size, 0.)
    advance = work.select(rank, op('mul_rows', op('fill', size, 1.), step), 0.)
    advancing = op('abs', advance)
    for row in range(3):
        local = _Work(cx)
        coeff = [local.op('mul', local.dot(response[row], columns[axis]), inverse[axis]) for axis in range(3)]
        direction = [local.op('mul', axes[axis].cols(row), keep[axis]) for axis in range(3)]
        for col in range(3):
            basis = [axis.cols(col) for axis in axes]
            cx.issue('copy', projector.cols(3 * row + col), local.product3(direction, basis))
            cx.issue('copy', slope.cols(3 * row + col), local.product3(coeff, basis))
        gradient = [slope.cols(3 * row + col) for col in range(3)]
        mean = local.op('add', reference[row], drift[row])
        cx.issue('add', velocity.cols(row), mean, local.product3(relative, gradient))
        error = local.op('sub', change[row], local.product3(distance, gradient))
        weighted = local.op('mul', scale, error)
        cx.issue('add', residual, residual, local.dot(weighted, weighted))
        increment = [local.op('mul', component, advance) for component in gradient]
        increment[row] = local.op('offset', increment[row], 1.)
        for col in range(3):
            result = local.product3(increment, [old.cols(3 * axis + col) for axis in range(3)])
            cx.issue('copy_if', updated.cols(3 * row + col), result, advancing)
        local.finish()
    outputs = []
    for tile in (active, valid, rank):
        integer = work.save(cx.temp(*tile.shape, nl.int32))
        cx.issue('copy', integer, tile)
        outputs.append(integer)
    outputs.extend((projector, slope, velocity, updated, work.root(residual)))
    work.finish(*outputs)
    for tile in (*origin, *offset, *distance, *reference, *drift, *change):
        cx.release(tile)
    cx.fields.update(zip(BINDING.writes, outputs, strict=True))


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, source, _ = instruction
        if kind == 'expand':
            target = _conv._view(slots, dest)
            data = _conv._view(slots, source).broadcast(3, target.shape[3])
            nisa.tensor_copy(dst=target, src=data, engine=nisa.vector_engine)
        else:
            mpm_grid_to_particle.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nnode, nparticle, nneighbor):
    """Specialize capacities only; participating indices must be local and in range."""
    sizes = nnode, nparticle, nneighbor
    if any(type(size) is not int or size < 0 for size in sizes) or not nparticle:
        raise ValueError('expected nonnegative grid and stencil capacities and positive particle count')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nnode=nnode, nparticle=nparticle, nneighbor=nneighbor))
    cx = _conv.Context(G)
    stencil = nparticle, nneighbor
    tails = ((nparticle, 3), (nnode, 3), (nnode, 3), stencil, stencil, (nparticle, 9), (1, 1), (nparticle, 1), stencil)
    types = (nl.float32, nl.float32, nl.float32, nl.int32, nl.float32, nl.float32, nl.float32, nl.int32, nl.int32)
    reads, writes = BINDING.reads, BINDING.writes
    if not nnode or not nneighbor:
        reads, tails, types = ('deformation_gradient',), ((nparticle, 9),), (nl.float32,)
        if not nneighbor:
            writes = writes[1:]
    for name, tail, dtype in zip(reads, tails, types, strict=True):
        cx.fields[name] = cx.temp(*tail, dtype=dtype)
    if nnode and nneighbor:
        emit(cx)
    else:
        for name, width in zip(BINDING.writes, (nneighbor, 1, 1, 9, 9, 3, 9, 1), strict=True):
            if width and name != 'deformation_gradient':
                dtype = nl.int32 if name in ('neighbor_valid', 'valid', 'rank') else nl.float32
                field = cx.fields[name] = cx.temp(nparticle, width, dtype)
                cx.issue('fill', field, field, 0)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    results = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += len(tails) + len(results)

    def launch(inputs):
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        outputs = []
        for num in results:
            target = nl.ndarray(shapes[num], dtype=dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[num])
            outputs.append(target)
        return tuple(outputs)

    @nki.jit
    def kernel(position, grid_position, grid_velocity, node_index, weight, deformation_gradient, dt,
               particle_valid, neighbor_valid):
        return launch((position, grid_position, grid_velocity, node_index, weight, deformation_gradient, dt,
                       particle_valid, neighbor_valid))

    @nki.jit
    def empty(deformation_gradient):
        return launch((deformation_gradient,))

    physical = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in types)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel if nnode and nneighbor else empty, shapes[:len(tails)], physical,
                        input_names=reads, output_names=writes)
