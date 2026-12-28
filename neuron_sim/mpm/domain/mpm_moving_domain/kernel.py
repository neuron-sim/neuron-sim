"""Moving-frame finite-domain transfer by parallel half-space intersections."""

from itertools import product
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives import prim_recip
from neuron_sim.mpm.domain.mpm_moving_grid import kernel as moving
from neuron_sim.mpm.domain.mpm_particle_domain import kernel as domain
from neuron_sim.mpm.domain.mpm_moving_grid.kernel import Grid as Grid
from neuron_sim.mpm.domain.mpm_moving_grid.kernel import pack_frame as pack_frame
from neuron_sim.mpm.domain.mpm_moving_domain.static import BINDING as BINDING

_INT = {'particle_valid', 'neighbor_valid', 'node_index', 'updated'}
_XYZ = range(3)


def _inverse(cx, value):
    return prim_recip.emit_recip_or(cx, value, moving._positive(cx, cx.binary('abs', value)), 0.,
                                    seed=lambda ctx, data: ctx.binary('recip_exact', data), steps=0)


def _dot(cx, left, right):
    result = cx.binary('mul', left[0], right[0])
    for axis in (1, 2):
        term = cx.binary('mul', left[axis], right[axis])
        cx.issue('add', result, result, term)
        cx.release(term)
    return result


def _blocks(cells, count, rows):
    """Pack consecutive particle ranges into fixed-size cell workspaces."""
    total = len(cells) * count
    for start in range(0, total, rows):
        group = []
        cursor = start
        while cursor < min(start + rows, total):
            cell, particle = divmod(cursor, count)
            length = min(count - particle, start + rows - cursor)
            group.append((cells[cell], particle, cursor - start, length))
            cursor += length
        yield group, cursor - start


def _stencil(cx, shape, spacing, active):
    count = active.shape[0]
    fields = cx.fields
    cells = list(product(*(range(size - 1) for size in shape)))
    dense = [cx.temp(count, prod(shape)) for _ in range(4)]
    total = cx.binary('fill', active, 0.)
    for value in dense:
        cx.issue('fill', value, value, 0.)
    saved = moving._live(cx)
    rows = min(len(cells) * count, max(1, 4 // cx.G))
    for group, used in _blocks(cells, count, rows):
        center = cx.temp(rows, 3)
        matrix = cx.temp(rows, 9)
        enabled = cx.temp(rows, 1)
        if used < rows:
            for tile in (center, matrix, enabled):
                padding = tile.rows(used, rows - used)
                cx.issue('fill', padding, padding, 0.)
        for cell, particle, offset, length in group:
            cx.issue('copy', enabled.rows(offset, length), active.rows(particle, length))
            for axis in _XYZ:
                target = center.rows(offset, length).cols(axis)
                local = fields['local_position'].rows(particle, length).cols(axis)
                cx.issue('offset', target, local, -cell[axis] * spacing[axis])
            cx.issue('copy', matrix.rows(offset, length), fields['local_half_axes'].rows(particle, length))
        zero, one = (cx.binary('fill', enabled, value) for value in (0., 1.))
        normals = [[one if axis == col else zero for col in _XYZ] for axis in _XYZ]
        axes = [[matrix.cols(3 * axis + col) for col in _XYZ] for axis in _XYZ]
        offsets = [center.cols(axis) for axis in _XYZ]
        lower = [cx.binary('neg', one)] * 3 + [cx.binary('neg', value) for value in offsets]
        upper = [one] * 3 + [cx.binary('offset', lower[3 + axis], spacing[axis]) for axis in _XYZ]
        volume, points = _tetrahedra(cx, normals + axes, lower, upper, enabled)
        amount = moving._sum(cx, volume)
        integrals = _integrals(cx, volume, points, offsets, axes, spacing)
        for cell, particle, offset, length in group:
            subtotal = total.rows(particle, length)
            cx.issue('add', subtotal, subtotal, amount.rows(offset, length))
            for corner, values in integrals.items():
                node = 0
                for axis in _XYZ:
                    node = node * shape[axis] + cell[axis] + corner[axis]
                for target, value in zip(dense, values, strict=True):
                    column = target.rows(particle, length).cols(node)
                    cx.issue('add', column, column, value.rows(offset, length))
        moving._retain(cx, saved)
    factor = _inverse(cx, total)
    cx.issue('mul', factor, factor, active)
    for value in dense:
        domain._vector(cx, 'particle', value, value, factor)
    return dense


def _transfer(cx, dense, active, shape, spacing):
    fields = cx.fields
    weight = dense[0]
    indices = cx.temp(*weight.shape)
    delta = [cx.temp(*weight.shape) for _ in _XYZ]
    for node, coords in enumerate(product(*(range(size) for size in shape))):
        cx.issue('fill', indices.cols(node), indices.cols(node), float(node + 1))
        for axis in _XYZ:
            cx.issue('offset', delta[axis].cols(node), fields['local_position'].cols(axis),
                     -coords[axis] * spacing[axis])
    updated = domain._compact(cx, weight, dense[1:], indices)
    cx.issue('copy', fields['updated'], updated)
    amount = cx.temp(*weight.shape)
    domain._vector(cx, 'particle', amount, weight, cx.select(active, fields['mass'], 0.))
    domain._vector(cx, 'scatter', fields['grid_mass'], amount)
    # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    inverse = prim_recip.emit_recip_or(cx, fields['grid_mass'], moving._held(cx, fields['grid_mass']), 0.,
                                       seed=lambda ctx, data: ctx.binary('recip_exact', data), steps=0)
    scratch = cx.temp(*weight.shape)
    for component in _XYZ:
        speed = moving._expand(cx, fields['relative_velocity'].cols(component), *weight.shape)
        for axis in _XYZ:
            domain._vector(cx, 'particle', scratch, delta[axis], fields['relative_affine'].cols(3 * component + axis))
            cx.issue('sub', speed, speed, scratch)
        cx.issue('mul', speed, speed, amount)
        momentum = fields['grid_momentum'].cols(component)
        grid = fields['grid_velocity'].cols(component)
        domain._vector(cx, 'scatter', momentum, speed)
        cx.issue('mul', grid, momentum, inverse)
        for index, coefficient in enumerate(dense):
            domain._vector(cx, 'sample', scratch, coefficient, grid)
            target = (fields['relative_affine_new'].cols(component * 3 + index - 1) if index else
                      fields['relative_velocity_new'].cols(component))
            cx.issue('sum_cols', target, scratch)
    return updated


def emit(cx, shape, spacing):
    """Keep the input position separate from the world-space commit buffer."""
    fields = cx.fields
    saved = moving._live(cx)
    active = moving._local(cx)
    moving._retain(cx, saved, active)
    rotation = moving._frame(cx, 'frame')[1]
    axes = cx.select(moving._expand(cx, active, active.shape[0], 9), fields['half_axes'], 0.)
    cx.issue('copy', fields['local_half_axes'], _math.emit_mat_mat(cx, _math.emit_mat_t(cx, rotation), axes))
    moving._retain(cx, saved, active)
    dense = _stencil(cx, shape, spacing, active)
    moving._retain(cx, saved, active, *dense)
    updated = _transfer(cx, dense, active, shape, spacing)
    moving._retain(cx, saved, updated)
    moving._world(cx, updated)
    moving._retain(cx, saved)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, source, arg = instruction
        if kind == 'outer' or kind == 'inner':
            axis = 4 if kind == 'outer' else 3
            expanded = _conv._view(slots, source).expand_dim(axis).broadcast(axis, 12)
            nisa.tensor_copy(dst=slots[dest[0]].reshape(expanded.shape), src=expanded, engine=nisa.vector_engine)
        elif kind == 'reduce_edges':
            target = slots[dest[0]]
            grouped = slots[source[0]].reshape((*target.shape, 144 // target.shape[3]))
            nisa.tensor_reduce(dst=target, data=grouped, op=nl.add, axis=(4,), engine=nisa.vector_engine)
        elif kind == 'expand':
            moving.execute_ops(slots, (instruction,))
        else:
            domain.execute_ops(slots, (instruction,))


def build(m, G=1):
    """Use full half-axis matrices and one padded neighbor slot per possible node."""
    shape = np.asarray(m.grid_shape)
    spacing = np.asarray(m.spacing, np.float32)
    count = m.nparticle
    if type(count) is not int or count < 1 or shape.shape != (3,) or shape.dtype.kind not in 'iu' or min(shape) < 2:
        raise ValueError('expected positive particle capacity and at least two nodes per axis')
    if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError('expected positive scalar or xyz spacing')
    shape = tuple(map(int, shape))
    nodes = prod(shape)
    cx = _conv.Context(G)
    reads, writes = BINDING.reads, BINDING.writes
    widths = (3, 9, 1, 3, 9, 1, 13, 13, 1, 3, 9, 3, 9, nodes, nodes, nodes, 3 * nodes, 1, 1, 3, 3, 3, 9, 3, 3, 3, 9)
    for index, (name, width) in enumerate(zip(reads + writes, widths, strict=True)):
        rows = nodes if name.startswith('grid_') else (1 if name in ('frame', 'frame_out', 'dt') else count)
        key = name.removeprefix('particle_') if index < len(reads) else name
        cx.fields[key] = cx.temp(rows, width, nl.int32 if name in _INT else nl.float32)
    emit(cx, shape, tuple(map(float, np.broadcast_to(spacing, (3,)))))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(widths)

    @nki.jit
    def kernel(particle_position, half_axes, particle_mass, particle_velocity, affine, particle_valid,
               frame, frame_out, dt):
        slots = [nl.ndarray(size, dtype=types[index], buffer=nl.sbuf) for index, size in enumerate(shapes)]
        for index, source in enumerate((particle_position, half_axes, particle_mass, particle_velocity, affine,
                                        particle_valid, frame, frame_out, dt)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in range(9, 27):
            target = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            outputs.append(target)
        return tuple(outputs)

    dtypes = tuple(np.int32 if name in _INT else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, reads, writes, G, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:len(reads)], dtypes, output_names=writes)


def _cross(cx, left, right):
    return [cx.binary('sub', cx.binary('mul', left[head], right[tail]), cx.binary('mul', left[tail], right[head]))
            for head, tail in ((1, 2), (2, 0), (0, 1))]


def _group(cx, op, source, width):
    target = cx.temp(source.shape[0], width)
    moving._issue(cx, op, target, source)
    return target


def _edges(cx, normals, lower, upper, active):
    """Intersect each ordered face pair, then clip its line against the other slabs."""
    rows = active.shape[0]
    planes = [cx.temp(rows, 12) for _ in range(6)]
    for axis, normal in enumerate(normals):
        radius = cx.binary('abs', normal[0])
        for component in normal[1:]:
            cx.issue('add', radius, radius, cx.binary('abs', component))
        for side, bound in enumerate((lower[axis], upper[axis])):
            col = 2 * axis + side
            for target, source in zip(planes[:4], (*normal, bound), strict=True):
                cx.issue('copy' if side else 'neg', target.cols(col), source)
            cx.issue('fill', planes[4].cols(col), bound, float(axis))
            if axis < 3:
                cx.issue('copy', planes[5].cols(col), active)
            else:
                distance = bound if side else cx.binary('neg', bound)
                cx.issue('greater', planes[5].cols(col), radius, distance)
    saved = moving._live(cx)
    first, second = ([_group(cx, op, plane, 144) for plane in planes] for op in ('outer', 'inner'))
    direction = _cross(cx, first, second)
    square = _dot(cx, direction, direction)
    live = cx.binary('mul', first[5], second[5])
    cx.issue('mul', live, live, moving._positive(cx, square))
    inverse = _inverse(cx, square)
    dual = [_cross(cx, second, direction), _cross(cx, direction, first)]
    base = [cx.binary('mul', inverse, cx.binary('add', cx.binary('mul', first[3], dual[0][axis]),
                                               cx.binary('mul', second[3], dual[1][axis]))) for axis in _XYZ]
    retained = [*direction, *base, *dual[0], *dual[1], live, first[4], second[4]]
    moving._retain(cx, saved, *retained)
    low = cx.binary('fill', live, -1.e30)
    high = cx.binary('fill', live, 1.e30)
    for axis, normal in enumerate(normals):
        wide = [moving._expand(cx, value, rows, 144) for value in normal]
        slope = _dot(cx, wide, direction)
        origin = _dot(cx, wide, base)
        start = cx.binary('sub', moving._expand(cx, lower[axis], rows, 144), origin)
        stop = cx.binary('sub', moving._expand(cx, upper[axis], rows, 144), origin)
        for tag in (first[4], second[4]):
            same = cx.binary('le', cx.binary('abs', cx.binary('offset', tag, -float(axis))), 0.)
            for value, fill in ((slope, 0.), (start, -1.), (stop, 1.)):
                cx.issue('copy_if', value, cx.binary('fill', same, fill), same)
        parallel = cx.binary('le', cx.binary('abs', slope), 0.)
        inside = cx.binary('mul', cx.binary('le', start, 0.), cx.binary('ge', stop, 0.))
        for vector in dual:
            coefficient = _dot(cx, wide, vector)
            for distance, comparison in ((start, 'le'), (stop, 'ge')):
                tied = cx.binary('le', cx.binary('abs', distance), 0.)
                allowed = cx.binary(comparison, coefficient, 0.)
                cx.issue('mul', inside, inside, cx.select(tied, allowed, 1.))
        cx.issue('mul', live, live, cx.select(parallel, inside, 1.))
        reciprocal = _inverse(cx, slope)
        reverse = cx.binary('lt', slope, 0.)
        left = cx.binary('mul', cx.select(reverse, stop, start), reciprocal)
        right = cx.binary('mul', cx.select(reverse, start, stop), reciprocal)
        cx.issue('copy_if', left, low, parallel)
        cx.issue('copy_if', right, high, parallel)
        cx.issue('copy_if', low, left, cx.binary('greater', left, low))
        cx.issue('copy_if', high, right, cx.binary('greater', high, right))
        moving._retain(cx, saved, *retained, low, high)
    cx.issue('mul', live, live, cx.binary('greater', high, low))
    ends = [[cx.select(live, cx.binary('add', start, cx.binary('mul', delta, factor)), 0.)
             for start, delta in zip(base, direction, strict=True)] for factor in (low, high)]
    return live, ends


def _tetrahedra(cx, normals, lower, upper, active):
    """Fan each face around its edge mean and each cell around the global mean."""
    saved = moving._live(cx)
    live, ends = _edges(cx, normals, lower, upper, active)
    moving._retain(cx, saved, live, *ends[0], *ends[1])
    points = []
    for width, op in ((1, 'expand'), (12, 'outer')):
        counts = _group(cx, 'reduce_edges', live, width)
        scale = cx.binary('scale', _inverse(cx, counts), .5)
        center = []
        for axis in _XYZ:
            pair = cx.binary('add', ends[0][axis], ends[1][axis])
            mean = cx.binary('mul', _group(cx, 'reduce_edges', pair, width), scale)
            center.append(_group(cx, op, mean, 144))
        points.append(center)
    points.extend(ends)
    vectors = [[cx.binary('sub', point[axis], points[0][axis]) for axis in _XYZ] for point in points[1:]]
    volume = cx.binary('abs', _dot(cx, vectors[0], _cross(cx, vectors[1], vectors[2])))
    cx.issue('mul', volume, volume, live)
    moving._retain(cx, saved, volume, *sum(points, []))
    return volume, points


def _integrals(cx, volume, points, offsets, axes, spacing):
    """Exact barycentric moments of three linear forms and their pair products."""
    saved = moving._live(cx)
    basis = []
    for axis in _XYZ:
        normal = [_group(cx, 'expand', value, 144) for value in axes[axis]]
        offset = _group(cx, 'expand', offsets[axis], 144)
        high = [cx.binary('add', offset, _dot(cx, normal, point)) for point in points]
        for value in high:
            cx.issue('scale', value, value, 1. / spacing[axis])
            cx.issue('copy_if', value, cx.binary('fill', value, 0.), cx.binary('lt', value, 0.))
            cx.issue('copy_if', value, cx.binary('fill', value, 1.), cx.binary('ge', value, 1.))
        low = [cx.binary('sub', cx.binary('fill', value, 1.), value) for value in high]
        basis.append((low, high))
        moving._retain(cx, saved, *(value for pair in basis for side in pair for value in side))
    saved = moving._live(cx)
    result = {}
    for corner in product(range(2), repeat=3):
        factors = [basis[axis][corner[axis]] for axis in _XYZ]
        sums = [cx.binary('add', cx.binary('add', values[0], values[1]), cx.binary('add', values[2], values[3]))
                for values in factors]
        triple = cx.binary('mul', sums[0], cx.binary('mul', sums[1], sums[2]))
        gradients = []
        for axis in _XYZ:
            head, tail = (axis + 1) % 3, (axis + 2) % 3
            pair = cx.binary('fill', triple, 0.)
            for vertex in range(4):
                term = cx.binary('mul', factors[head][vertex], factors[tail][vertex])
                cx.issue('add', pair, pair, term)
                if axis == 0:
                    cx.issue('mul', term, term, factors[axis][vertex])
                    cx.issue('add', triple, triple, cx.binary('scale', term, 2.))
                cx.release(term)
            cx.issue('add', triple, triple, cx.binary('mul', pair, sums[axis]))
            cx.issue('add', pair, pair, cx.binary('mul', sums[head], sums[tail]))
            moment = moving._sum(cx, cx.binary('mul', pair, volume))
            gradients.append(cx.binary('scale', moment, (2 * corner[axis] - 1) / (20. * spacing[axis])))
            moving._retain(cx, saved, *sums, triple, *gradients)
        weight = cx.binary('scale', moving._sum(cx, cx.binary('mul', triple, volume)), 1. / 120.)
        result[corner] = (weight, *gradients)
        saved.update(tile.slot for tile in result[corner])
        moving._retain(cx, saved)
    return result
