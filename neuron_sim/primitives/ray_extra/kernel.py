"""Local rays in [128,G,3,1], distances and DDA state in [128,G,1,1].

Cylinders also accept multiple same-family columns. P indexes ray lanes and
G indexes environments. Terrain uses one static field per emit; rows are
contracted with a one-hot on Tensor, columns selected
on Vector. Larger terrains would need two-level DDA or a device-side loop.
"""

from dataclasses import dataclass

import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import layout_render
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.ray_mesh import kernel as _ray_mesh
from neuron_sim.primitives.ray_prim.kernel import _distance_only, _inputs, _roots, _Work
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.ray_extra.static import CELL_CORNERS

MISS = float(layout_render.RAY_MISS_T)


class _Math(_Work):
    def alu(self, name, left, right):
        out = self.keep(self.cx.temp(*left.shape))
        self.cx.ops.append((name, out.ref(), left.ref(), right.ref()))
        self.cx.instructions['Vector'] += 1
        return out

    def all(self, *masks):
        result = masks[0]
        for mask in masks[1:]:
            result = self.op('mul', result, mask)
        return result

    def const(self, like, value):
        return self.op('fill', like, float(value))

    def moving(self, value):
        return self.op('lt', self.op('le', self.op('abs', value), 1e-15), 1.)

    def bound(self, cell, spacing, extent):
        return self.op('offset', self.op('scale', cell, spacing), -extent)

    def cell(self, coord, spacing, extent, limit):
        """Largest lower grid line <= coord, clipped to a real cell. Compare
        reconstructed float32 lines, not a rounded fractional grid index."""
        index = self.const(coord, 0)
        for bit in reversed(range(limit.bit_length())):
            trial = self.op('offset', index, float(1 << bit))
            line = self.bound(trial, spacing, extent)
            fits = self.all(self.op('le', trial, float(limit)), self.alu('gte', coord, line))
            index = self.select(fits, trial, index)
        return index


def emit_ray_cylinder_hit(cx, pnt, vec, sizes):
    work = _Math(cx)
    point, direction, (radius, height) = _inputs(work, pnt, vec, sizes, 2)
    radius2 = work.op('mul', radius, radius)
    roots = _roots(cx, work.dot(direction[:2], direction[:2]), work.dot(point[:2], direction[:2]),
                   work.op('sub', work.dot(point[:2], point[:2]), radius2))
    best = work.empty(radius)
    for usable, root in roots:
        work.keep(root)
        work.keep(usable)
        zpos = work.at(point[2], direction[2], work.select(usable, root, 0.))
        best = work.nearest(best, (work.all(usable, work.inside(zpos, height)), root))
    axial = work.moving(direction[2])
    inverse = work.recip(work.select(axial, direction[2], 1.))
    for cap in (height, work.op('neg', height)):
        dist = work.op('mul', work.op('sub', cap, point[2]), inverse)
        pos = tuple(work.at(point[axis], direction[axis], dist) for axis in range(2))
        valid = work.all(axial, work.alu('gte', radius2, work.dot(pos, pos)))
        best = work.nearest(best, work.candidate(dist, valid))
    work.finish(*best)
    return best


@dataclass(frozen=True)
class Terrain:
    size: tuple
    shape: tuple
    corners: np.ndarray


def build(m, *, hfield_id=0):
    """Freeze one model's terrain, before adding any caller instructions."""
    if not 0 <= hfield_id < m.nhfield:
        raise IndexError('hfield_id out of range')

    def freeze():
        rows, cols = int(m.hfield_nrow[hfield_id]), int(m.hfield_ncol[hfield_id])
        limit = layout_render.HFIELD_MAX_DDA_STEPS
        if rows + cols > limit:
            raise _conv.CapacityError(f'hfield {rows}x{cols}: nrow+ncol={rows + cols} exceeds {limit}')
        start = int(m.hfield_adr[hfield_id])
        heights = m.hfield_data[start:start + rows * cols].reshape(rows, cols)
        size = tuple(float(np.float32(value)) for value in m.hfield_size[hfield_id])
        corners = np.ascontiguousarray(np.concatenate(tuple(
            heights[dy:dy + rows - 1, dx:dx + cols - 1] for dx, dy in CELL_CORNERS), axis=1), dtype=np.float32)
        corners.flags.writeable = False
        return Terrain(size, (rows, cols), corners)

    return m.cache((__name__, hfield_id), freeze)


def _tables(work, terrain):
    cx = work.cx
    rows, width = terrain.corners.shape
    table = work.keep(cx.temp(1, width))
    cx.ops.append(('table', table.slot, rows, terrain.corners.copy()))
    cx.instructions['DMA'] += 1
    axes = []
    for count in (width // 4, rows):
        axis = work.keep(cx.temp(1, count))
        cx.ops.append(('iota', axis.slot, count, None))
        cx.instructions['GpSimd'] += 1
        axes.append(axis)
    return table, tuple(axes)


def _sample(work, tables, cell):
    cx = work.cx
    table, axes = tables
    masks = []
    for axis, index in zip(axes, cell, strict=True):
        mask = work.keep(cx.temp(*axis.shape))
        cx.ops.append(('onehot', mask.slot, axis.slot, index.ref()))
        cx.instructions['Vector'] += cx.G
        masks.append(mask)
    cols, rows = (tile.shape[1] for tile in masks)
    transposed = cx.temp(1, 128)
    selected = cx.temp(4, cols)
    cx.ops.append(('heights', selected.slot, (masks[1].slot, transposed.slot, rows), table.slot))
    cx.instructions['Tensor'] += 2 * cx.G
    cx.instructions['Vector'] += 2 * cx.G
    cx.release(transposed)
    cx.issue('mul_rows', selected, selected, masks[0])
    values = work.keep(cx.temp(4, 1))
    cx.issue('sum_cols', values, selected)
    cx.release(selected)
    return tuple(values.rows(corner, 1) for corner in range(4))


def _triangle(work, point, direction, origin, span, heights, threshold, first):
    """Plane intersection plus three inclusive projected edge tests."""
    low, east, high, north = heights
    drops = ((work.op('sub', low, east), work.op('sub', east, high)) if first else
             (work.op('sub', north, high), work.op('sub', low, north)))
    normal = (work.op('mul', drops[0], span[1]), work.op('mul', drops[1], span[0]), span[2])
    anchor = (origin[2] if first else origin[0], origin[3], high if first else north)
    delta = [work.op('sub', vertex, ray) for vertex, ray in zip(anchor, point, strict=True)]
    numerator = work.dot(normal, delta)
    denom = work.dot(normal, direction)
    valid = work.alu('gte', work.op('abs', denom), threshold)
    distance = work.op('mul', numerator, work.recip(work.select(valid, denom, 1.)))
    xy = [work.at(point[axis], direction[axis], distance) for axis in range(2)]
    frac = [work.op('mul', work.op('sub', xy[axis], origin[axis]), span[1-axis]) for axis in range(2)]
    outer, inner = (0, 1) if first else (1, 0)
    valid = work.all(valid, work.alu('gte', origin[2 + outer], xy[outer]),
                     work.alu('gte', xy[inner], origin[inner]), work.alu('gte', frac[outer], frac[inner]))
    return work.candidate(distance, valid)


def emit_ray_hfield_hit(cx, pnt, vec, terrain):
    if pnt.shape != (3, 1) or vec.shape != pnt.shape:
        raise ValueError('expected one local XYZ column per ray lane')
    work = _Math(cx)
    point, direction = (tuple(tile.rows(axis, 1) for axis in range(3)) for tile in (pnt, vec))
    extent = terrain.size
    rows, cols = terrain.shape
    moving = [work.moving(value) for value in direction]
    inverse = [work.recip(work.select(mask, value, 1.)) for mask, value in zip(moving, direction, strict=True)]
    times = []
    for axis, bounds in enumerate(((-extent[0], extent[0]), (-extent[1], extent[1]), (-extent[3], 0., extent[2]))):
        times.append([work.op('mul', work.op('sub', work.const(point[axis], bound), point[axis]), inverse[axis])
                      for bound in bounds])
    best = work.empty(point[0])
    for axis in range(3):
        for distance in times[axis][:2]:
            valid = moving[axis]
            for other in range(3):
                if other != axis:
                    coord = work.at(point[other], direction[other], distance)
                    valid = work.all(valid, work.op('ge', coord, -extent[other if other < 2 else 3]),
                                     work.op('le', coord, extent[other] if other < 2 else 0.))
            best = work.nearest(best, work.candidate(distance, valid))
    if min(rows, cols) < 2:
        work.finish(*best)
        return best
    spacing = tuple(float(np.float32(2 * extent[axis] / count)) for axis, count in enumerate((cols-1, rows-1)))
    limits = (cols-2, rows-2)
    tables = _tables(work, terrain)
    for axis in range(2):
        along = 1-axis
        for side, distance in enumerate(times[axis]):
            edge = _Math(cx)
            coord = edge.at(point[along], direction[along], distance)
            zpos = edge.at(point[2], direction[2], distance)
            index = edge.cell(coord, spacing[along], extent[along], limits[along])
            cell = [edge.const(index, side * limits[axis])] * 2
            cell[along] = index
            corners = _sample(edge, tables, cell)
            lo, hi = (((0, 3), (1, 2)), ((0, 1), (3, 2)))[axis][side]
            fraction = edge.op('scale', edge.op('sub', coord, edge.bound(index, spacing[along], extent[along])),
                               1. / spacing[along])
            top = edge.op('scale', edge.at(corners[lo], edge.op('sub', corners[hi], corners[lo]), fraction), extent[2])
            valid = edge.all(moving[axis], edge.op('ge', coord, -extent[along]), edge.op('le', coord, extent[along]),
                             edge.op('ge', zpos, 0.), edge.op('greater', top, zpos))
            edge.merge(best, edge.candidate(distance, valid))
            edge.finish()
    entry = work.const(best[0], 0.)
    leave = work.const(best[0], MISS)
    active = work.const(best[0], 1.)
    for axis in range(3):
        lo, hi = times[axis][-2:]
        entry = work.alu('max', entry, work.select(moving[axis], work.alu('min', lo, hi), -MISS))
        leave = work.alu('min', leave, work.select(moving[axis], work.alu('max', lo, hi), MISS))
        inside = work.all(work.op('ge', point[axis], -extent[axis] if axis < 2 else 0.),
                          work.op('le', point[axis], extent[axis]))
        active = work.all(active, work.alu('max', moving[axis], inside))
    active = work.all(active, work.alu('gte', leave, entry), work.alu('max', moving[0], work.alu('max', *moving[1:])))
    entry = work.select(active, entry, 0.)
    cell = [work.cell(work.at(point[axis], direction[axis], entry), spacing[axis], extent[axis], limits[axis])
            for axis in range(2)]
    positive = [work.op('greater', value, work.const(value, 0)) for value in direction[:2]]
    step = [work.op('sub', positive[axis], work.op('lt', direction[axis], 0.)) for axis in range(2)]
    norm2 = work.alu('max', work.dot(direction, direction), work.const(best[0], 1.))
    threshold = work.op('scale', work.op('mul', norm2, work.keep(emit_rsqrt(cx, norm2))), 1e-15)
    carried = (active, leave, threshold, *inverse[:2], *moving[:2], *cell, *step, *positive, tables[0], *tables[1])
    work.finish(*best, *carried)
    for _ in range(rows + cols):
        loop = _Math(cx)
        heights = [loop.op('scale', value, extent[2]) for value in _sample(loop, tables, cell)]
        origin = [loop.bound(index if side == 0 else loop.op('offset', index, 1.), spacing[axis], extent[axis])
                  for side in range(2) for axis, index in enumerate(cell)]
        span = [loop.op('sub', origin[axis+2], origin[axis]) for axis in range(2)]
        span.append(loop.op('mul', *span))
        hits = [_triangle(loop, point, direction, origin, span, heights, threshold, first) for first in (True, False)]
        hit, distance = loop.nearest(*hits)
        loop.merge(best, (loop.all(active, hit), distance))
        crossing = []
        for axis in range(2):
            boundary = loop.select(positive[axis], origin[axis+2], origin[axis])
            time = loop.op('mul', loop.op('sub', boundary, point[axis]), inverse[axis])
            crossing.append(loop.select(moving[axis], time, MISS))
        next_time = loop.alu('min', *crossing)
        advance = loop.all(active, loop.op('le', hit, 0.), loop.alu('gte', leave, next_time))
        next_cell = [loop.at(index, step[axis], loop.alu('gte', next_time, crossing[axis]))
                     for axis, index in enumerate(cell)]
        for axis, index in enumerate(next_cell):
            advance = loop.all(advance, loop.op('ge', index, 0.), loop.op('le', index, float(limits[axis])))
        for old, new in zip(cell, next_cell, strict=True):
            cx.issue('copy_if', old, new, advance)
        cx.issue('copy', active, advance)
        loop.finish()
    for tile in carried:
        cx.release(tile)
    return best


emit_ray_cylinder = _distance_only(emit_ray_cylinder_hit)


def emit_ray_hfield(cx, pnt, vec, terrain):
    return _distance_only(emit_ray_hfield_hit)(cx, pnt, vec, terrain)


def execute_ops(slots, ops):
    for op, dst, left, right in ops:
        if op in ('min', 'max', 'gte'):
            func = nl.minimum if op == 'min' else (nl.maximum if op == 'max' else nl.greater_equal)
            nisa.tensor_tensor(dst=_conv._view(slots, dst), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=func, engine=nisa.vector_engine)
        elif op == 'table':
            nisa.dma_copy(dst=slots[dst][:left, 0, 0, :], src=_conv.shared_constant(right))
        elif op == 'iota':
            nisa.iota(dst=slots[dst][:, 0, 0, :], pattern=[[1, left]], offset=0, channel_multiplier=0)
        elif op == 'onehot':
            for group in range(slots[dst].shape[1]):
                nisa.tensor_scalar(dst=slots[dst][:, group, 0, :], data=slots[left][:, 0, 0, :],
                                   operand0=slots[right[0]][:, group, right[1], right[3]:right[4]], op0=nl.equal,
                                   engine=nisa.vector_engine)
        elif op == 'heights':
            mask, scratch, rows = left
            cols = slots[dst].shape[-1]
            for group in range(slots[dst].shape[1]):
                trans = nl.ndarray((rows, 128), nl.float32, buffer=nl.psum)
                nisa.nc_transpose(dst=trans, data=slots[mask][:, group, 0, :])
                nisa.tensor_copy(dst=slots[scratch][:rows, group, 0, :], src=trans)
                result = nl.ndarray((128, 4*cols), nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=result, stationary=slots[scratch][:rows, group, 0, :],
                               moving=slots[right][:rows, 0, 0, :], accumulate=False)
                nisa.tensor_copy(dst=slots[dst][:, group, :, :], src=result)
        else:
            _ray_mesh.execute_ops(slots, ((op, dst, left, right),))
