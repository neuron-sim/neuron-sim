"""Frame-parallel resident raster front end. No pixel evaluation."""

from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_render import BIN_CAPACITY, _hw
from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.render.core.raster_setup.static import drawn_primitives, make_raster_tiles, ray_pitch
from neuron_sim.render.core.render_mesh import make_render_mesh
from neuron_sim.types import Binding

_TINY = float(np.finfo(np.float32).tiny)
_HUGE = float(np.finfo(np.float32).max)

BINDING = Binding('_raster_setup', ('geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat'),
                  ('indices', 'coefficients', 'overflow', 'lengths'))


class ResidentContext(_conv.Context):
    """First-fit SBUF placement. Release ends an address lease, not just a shape lease."""

    def __init__(self, group):
        super().__init__(group)
        self.addresses = []
        self.lookup = {}
        self.occupied = {}
        self.streaming = False

    def begin_stream(self):
        """Declare subsequent temporaries at first use in the traced instruction stream."""
        self.streaming = True
        return len(self.shapes)

    def temp(self, rows, width, dtype=nl.float32):
        shape = (128, self.G, rows, width)
        size = 4 * self.G * rows * width
        address = 0
        for begin, end in sorted(self.occupied.values()):
            if address + size <= begin:
                break
            address = end
        end = address + size
        if end > _conv.CAPACITY:
            raise _conv.CapacityError(f'{end} addressed bytes/partition exceeds {_conv.CAPACITY}')
        key = (address, shape, dtype)
        slot = self.lookup.get(key)
        if slot is None:
            slot = self.lookup[key] = len(self.shapes)
            self.shapes.append(shape)
            self.dtypes.append(dtype)
            self.addresses.append((0, address))
        else:
            self.free.remove(slot)
        self.occupied[slot] = address, end
        self.live += size
        self.peak = max(self.peak, end)
        if self.streaming:
            self.ops.append(('acquire', slot, shape, (dtype, (0, address))))
        return _conv.Tile(slot, 0, rows, 0, width)

    def release(self, tile):
        super().release(tile)
        del self.occupied[tile.slot]
        if self.streaming:
            self.ops.append(('release', tile.slot, None, None))

    def trial(self):
        cx = ResidentContext(self.G)
        cx.shapes, cx.dtypes = list(self.shapes), list(self.dtypes)
        cx.addresses, cx.lookup, cx.occupied = list(self.addresses), dict(self.lookup), dict(self.occupied)
        cx.free, cx.live, cx.peak = set(self.free), self.live, self.peak
        return cx


def resident_slots(shapes, dtypes, addresses, persistent):
    return [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf, address=addresses[index])
            if index < persistent else None for index in range(len(shapes))]


def emit_coefficients(cx, vertices):
    """[128,G,T,9] camera vertices -> caller-owned float coefficients and int mask."""
    rows = vertices.shape[0]
    points = [vertices.cols(start, 3) for start in (0, 3, 6)]
    edges = [_math.emit_cross(cx, points[(row + 1) % 3], points[(row + 2) % 3]) for row in range(3)]
    determinant = _math.emit_dot3(cx, points[0], edges[0])
    # A subnormal determinant has no finite reciprocal; treat it as degenerate.
    mask = cx.binary('le', determinant, -_TINY)
    finite = cx.binary('ge', determinant, -float.fromhex('0x1.fffffep127'))
    cx.issue('mul', mask, mask, finite)
    cx.release(finite)
    safe = cx.select(mask, determinant, 1.)
    inverse = cx.binary('recip_exact', safe)
    cx.release(safe)
    cx.release(determinant)
    coef = cx.temp(rows, 12)
    for row, edge in enumerate(edges):
        for col in range(3):
            target = coef.cols(row * 3 + col)
            cx.issue('fill', target, target, 0.)
            value = cx.binary('mul', edge.cols(col), inverse)
            cx.issue('copy_if', target, value, mask)
            cx.release(value)
        cx.release(edge)
    depth = coef.cols(9, 3)
    cx.issue('add', depth, coef.cols(0, 3), coef.cols(3, 3))
    cx.issue('add', depth, depth, coef.cols(6, 3))
    valid = cx.temp(rows, 1, nl.int32)
    cx.issue('copy', valid, mask)
    cx.release(inverse)
    cx.release(mask)
    return coef, valid


def _sample(cx, row, direction):
    value = _scaled(cx, row.cols(0), direction[0])
    term = _scaled(cx, row.cols(1), direction[1])
    cx.issue('add', value, value, term)
    cx.release(term)
    cx.issue('sub', value, value, row.cols(2))
    return value


def _scaled(cx, tile, factor):
    if isinstance(factor, _conv.Tile):
        if tile.shape[1] != 1:
            out = cx.temp(*tile.shape)
            cx.ops.append(('scale_tile', out.ref(), tile.ref(), factor.ref()))
            cx.instructions['Vector'] += 1
            return out
        return cx.binary('mul_rows', tile, factor)
    return cx.binary('scale', tile, float(factor))


def emit_tile(cx, coef, valid, corners, delta):
    """Evaluate all four affine rows together, keeping the depth test strict."""
    axes = [cx.temp(coef.shape[0], 4) for _ in range(3)]
    for axis, tile in enumerate(axes):
        cx.ops.append(('axis', tile.ref(), coef.ref(), axis))
        cx.instructions['Vector'] += 1
    for index, corner in enumerate(corners):
        value = _scaled(cx, axes[0], corner[0])
        term = _scaled(cx, axes[1], corner[1])
        cx.issue('add', value, value, term)
        cx.release(term)
        cx.issue('sub', value, value, axes[2])
        if index == 0:
            key = cx.binary('copy', value.cols(3))
        cx.issue('lt', value.cols(0, 3), value.cols(0, 3), 0.)
        cx.issue('le', value.cols(3), value.cols(3), 0.)
        if index == 0:
            rejected = value
        else:
            cx.issue('mul', rejected, rejected, value)
            cx.release(value)
    for tile in axes:
        cx.release(tile)
    cx.issue('lt', rejected, rejected, 1.)
    keep = cx.temp(coef.shape[0], 1)
    cx.issue('min_cols', keep, rejected)
    cx.issue('mul', keep, keep, valid)
    cx.release(rejected)
    for axis in range(2):
        term = _scaled(cx, coef.cols(9 + axis), delta[axis])
        cx.issue('add', key, key, term)
        cx.release(term)
    # A non-finite key cannot be ranked: a NaN is never found or replaced by the 8-wide rounds.
    for op, bound in (('ge', -_HUGE), ('le', _HUGE)):
        inside = cx.binary(op, key, bound)
        cx.issue('mul', keep, keep, inside)
        cx.release(inside)
    return keep, key


def coefficient_probe(G=1, *, rows=1, tile=None):
    """Coefficient diagnostic, not the full raster front end."""
    cx = _conv.Context(G)
    source = cx.temp(rows, 9)
    coef, valid = emit_coefficients(cx, source)
    outputs = (coef.slot, valid.slot)
    if tile is not None:
        corners, center = tile
        keep, key = emit_tile(cx, coef, valid, corners, center - corners[0])
        state = _state(cx)
        _merge(cx, state, keep, key, coef, 0)
        outputs += (keep.slot, key.slot, state.ids.slot)
    sizes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += 1 + len(outputs)

    @nki.jit
    def probe(vertices):
        slots = [nl.ndarray(sizes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(sizes))]
        nisa.dma_copy(dst=slots[0], src=vertices)
        execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(sizes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    names = ('coefficients', 'valid') + (() if tile is None else ('keep', 'key', 'indices'))
    return _conv.Kernel('_raster_coefficients', ('vertices',), names, G, cx.instructions, cx.peak,
                        probe, sizes[:1])


@dataclass
class _State:
    keys: object
    ids: object
    coef: object
    total: object


def _alloc(cx, rows, width, dtype=nl.float32, fill=0):
    tile = cx.temp(rows, width, dtype)
    cx.issue('fill', tile, tile, fill)
    return tile


def _segments(first, rows):
    """``(row, primitive, count)`` runs of consecutive primitive indices in a batch of ``rows``."""
    if np.ndim(first) == 0:
        yield 0, int(first), rows
        return
    prims = np.asarray(first)
    breaks = np.flatnonzero(np.diff(prims) != 1) + 1
    for start, stop in zip((0, *breaks), (*breaks, len(prims)), strict=True):
        yield int(start), int(prims[start]), int(stop - start)


def _state(cx):
    return _State(_alloc(cx, BIN_CAPACITY, 1, fill=-np.inf), _alloc(cx, BIN_CAPACITY, 1, nl.int32, -1),
                  _alloc(cx, BIN_CAPACITY, 12), _alloc(cx, 1, 1, nl.int32))


def _merge(cx, state, keep, key, coef, first, seen=None):
    """Merge a batch into the bucket: its primitives are ``first, first + 1, ...`` or, for an array ``first``,
    those indices; ``seen`` primitives (``first`` when omitted) were merged before."""
    rows = keep.shape[0]
    used = min(BIN_CAPACITY, first if seen is None else seen)
    width = max(8, used + rows)
    scores = _alloc(cx, width, 1, fill=-np.inf)
    payload = _alloc(cx, width, 12)
    ids = _alloc(cx, width, 1, nl.int32, -1)
    if used:
        for dst, src in ((scores, state.keys), (payload, state.coef), (ids, state.ids)):
            cx.issue('copy', dst.rows(0, used), src.rows(0, used))
    cx.issue('copy_if', scores.rows(used, rows), key, keep)
    cx.issue('copy', payload.rows(used, rows), coef)
    for row, start, count in _segments(first, rows):
        cx.ops.append(('ids', ids.rows(used + row, count).ref(), start, None))
        cx.instructions['Vector'] += cx.G
    count = cx.temp(1, 1, nl.int32)
    cx.ops.append(('count', count.ref(), keep.ref(), None))
    cx.instructions['Vector'] += cx.G
    cx.ops.append(('compact_add_int32', state.total.ref(), state.total.ref(), count.ref()))
    cx.instructions['GpSimd'] += 1
    cx.release(count)
    rounds = (min(used + rows, BIN_CAPACITY) + 7) // 8
    indices = cx.temp(rounds * 8, 1, nl.uint32)
    scratch = cx.temp(width, 1)
    cx.ops.append(('rank', (indices.slot, state.keys.slot, scratch.slot), scores.slot, rounds))
    cx.instructions['Vector'] += 3 * rounds * cx.G
    cx.release(scores)
    cx.ops.append(('gather', (state.ids.slot, state.coef.slot), (ids.slot, payload.slot, scratch.slot), indices.slot))
    cx.instructions['GpSimd'] += 13 * cx.G
    cx.instructions['Vector'] += 12 * cx.G
    cx.release(scratch)
    cx.release(indices)
    cx.release(ids)
    cx.release(payload)
    missing = cx.binary('le', state.keys, -np.inf)
    padding = _alloc(cx, BIN_CAPACITY, 1, nl.int32, -1)
    cx.issue('copy_if', state.ids, padding, missing)
    cx.release(padding)
    cx.release(missing)


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for op, dest, left, right in ops:
        if op == 'acquire':
            slots[dest] = nl.ndarray(left, right[0], buffer=nl.sbuf, address=right[1])
        elif op == 'release':
            slots[dest] = None
        elif op == 'axis':
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=_conv._view(slots, left)[:, :, :, right:12:3],
                             engine=nisa.vector_engine)
        elif op == 'pixel_axis':
            column = nl.ndarray((128, 1), nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=column, data=slots[left][:, 0, right, :])
            for group in range(slots[dest].shape[1]):
                nisa.tensor_copy(dst=slots[dest][:, group, 0, :], src=column, engine=nisa.vector_engine)
        elif op == 'scale_tile':
            src = _conv._view(slots, left)
            factor = _conv._view(slots, right).broadcast(2, src.shape[2]).broadcast(3, src.shape[3])
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=src, data2=factor, op=nl.multiply,
                               engine=nisa.vector_engine)
        elif op == 'ids':
            dst = _conv._view(slots, dest)
            for group in range(dst.shape[1]):
                nisa.iota(dst=dst[:, group, :, 0], pattern=[[1, dst.shape[2]]], offset=left)
        elif op == 'count':
            src, dst = _conv._view(slots, left), _conv._view(slots, dest)
            for group in range(src.shape[1]):
                nisa.tensor_reduce(dst=dst[:, group, :, 0], data=src[:, group, :, 0], op=nl.add, axis=(1,))
        elif op == 'compact_add_int32':
            _contact_compact.execute_ops(slots, ((op, dest, left, right),))
        elif op == 'limits':
            total = _conv._view(slots, left)
            length, overflow = slots[dest[0]], slots[dest[1]]
            nisa.tensor_scalar(dst=length, data=total, op0=nl.minimum, operand0=BIN_CAPACITY, engine=nisa.vector_engine)
            nisa.tensor_scalar(dst=overflow, data=length, op0=nl.multiply, operand0=-1, engine=nisa.vector_engine)
            nisa.tensor_tensor(dst=overflow, data1=total, op=nl.add, data2=overflow, engine=nisa.gpsimd_engine)
        elif op == 'rank':
            idx, values, tmp = dest
            for group in range(slots[idx].shape[1]):
                work = slots[left][:, group, :, 0]
                other = slots[tmp][:, group, :, 0]
                for run in range(right):
                    top = slots[values][:, group, run*8:run*8+8, 0]
                    nisa.max8(dst=top, src=work)
                    nisa.nc_find_index8(dst=slots[idx][:, group, run*8:run*8+8, 0], data=work, vals=top)
                    nisa.nc_match_replace8(dst=other, data=work, vals=top, imm=-float('inf'))
                    work, other = other, work
        elif op == 'gather':
            for group in range(slots[right].shape[1]):
                indices = slots[right][:, group, :, 0]
                nisa.nc_n_gather(dst=slots[dest[0]][:, group, :indices.shape[1], 0],
                                 data=slots[left[0]][:, group, :, 0], indices=indices)
                column = slots[left[2]][:, group, :, 0]
                for col in range(12):
                    nisa.tensor_copy(dst=column, src=slots[left[1]][:, group, :, col], engine=nisa.vector_engine)
                    nisa.nc_n_gather(dst=slots[dest[1]][:, group, :indices.shape[1], col],
                                     data=column, indices=indices)
        elif op == 'vertex_table':
            fixed, moving = left
            dst = _conv._view(slots, dest)
            width = right.shape[1]
            nisa.dma_copy(dst=slots[moving][:1, 0, 0, :], src=_conv.shared_constant(right))
            expanded = nl.ndarray((128, width), nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=expanded, stationary=slots[fixed][:1, 0, 0, :],
                           moving=slots[moving][:1, 0, 0, :], accumulate=False)
            for group in range(dst.shape[1]):
                nisa.tensor_copy(dst=dst[:, group, :, :], src=expanded.reshape((128, dst.shape[2], 9)),
                                 engine=nisa.vector_engine)
        elif op == 'broadcast':
            dst, src = _conv._view(slots, dest), _conv._view(slots, left)
            nisa.tensor_copy(dst=dst, src=src.broadcast(2, dst.shape[2]), engine=nisa.vector_engine)
        else:
            lower(slots, ((op, dest, left, right),))


def _broadcast(cx, dst, src):
    cx.ops.append(('broadcast', dst.ref(), src.ref(), None))
    cx.instructions['Vector'] += 1


def _runs(geom):
    bounds = [0, *(index for index in range(1, len(geom)) if geom[index] != geom[index-1]), len(geom)]
    return zip(bounds[:-1], bounds[1:], strict=True)


def _poses(cx, field, geom):
    result = cx.temp(len(geom), field.shape[1])
    for start, stop in _runs(geom):
        _broadcast(cx, result.rows(int(start), int(stop-start)), field.rows(int(geom[start]), 1))
    return result


def _camera(cx, fields, cam, rows):
    result = []
    for name in ('cam_xpos', 'cam_xmat'):
        source = fields[name].rows(cam, 1)
        tile = cx.temp(rows, source.shape[1])
        _broadcast(cx, tile, source)
        result.append(tile)
    return result


def _vertices(cx, fields, geom, packets):
    count = len(geom)
    vertices = cx.temp(count, 9)
    fixed = _alloc(cx, 1, 128, fill=1.)
    for first, coords in packets:
        width = coords.shape[1]
        moving = cx.temp(1, width)
        cx.ops.append(('vertex_table', vertices.rows(first, width//9).ref(), (fixed.slot, moving.slot), coords))
        cx.instructions['DMA'] += 1
        cx.instructions['Tensor'] += 1
        cx.instructions['Vector'] += cx.G
        cx.release(moving)
    cx.release(fixed)
    rotation = _poses(cx, fields['geom_xmat'], geom)
    position = _poses(cx, fields['geom_xpos'], geom)
    eye, camera = _camera(cx, fields, 0, count)
    for col in (0, 3, 6):
        target = vertices.cols(col, 3)
        relative = _math.emit_mat_vec(cx, rotation, target)
        cx.issue('add', relative, relative, position)
        cx.issue('sub', relative, relative, eye)
        result = _math.emit_mat_t_vec(cx, camera, relative)
        cx.release(relative)
        cx.issue('copy', target, result)
        cx.release(result)
    for tile in (rotation, position, eye, camera):
        cx.release(tile)
    return vertices


def _planes(cx, fields, cam, geom):
    eye, camera = _camera(cx, fields, cam, len(geom))
    position = _poses(cx, fields['geom_xpos'], geom)
    rotation = _poses(cx, fields['geom_xmat'], geom)
    normal = cx.temp(len(geom), 3)
    for axis in range(3):
        cx.issue('copy', normal.cols(axis), rotation.cols(3 * axis + 2))
    cx.release(rotation)
    direction = _math.emit_mat_t_vec(cx, camera, normal)
    cx.release(normal)
    cx.issue('sub', position, position, eye)
    cx.release(eye)
    relative = _math.emit_mat_t_vec(cx, camera, position)
    cx.release(camera)
    cx.release(position)
    offset = _math.emit_dot3(cx, direction, relative)
    cx.release(relative)
    valid = cx.binary('le', offset, -_TINY)
    finite = cx.binary('ge', offset, -float(np.finfo('f').max))
    cx.issue('mul', valid, valid, finite)
    cx.release(finite)
    safe = cx.select(valid, offset, 1.)
    cx.release(offset)
    inverse = cx.binary('recip_exact', safe)
    cx.release(safe)
    coef = _alloc(cx, len(geom), 12)
    for axis in range(3):
        edge = coef.cols(3 * axis + 2)
        cx.issue('fill', edge, edge, -1.)
        term = cx.binary('mul', direction.cols(axis), inverse)
        cx.issue('copy_if', coef.cols(9 + axis), term, valid)
        cx.release(term)
    cx.release(inverse)
    cx.release(direction)
    return coef, valid


@dataclass(frozen=True)
class Segment:
    start: int
    count: int
    mask: tuple
    indices: tuple
    coefficients: tuple
    overflow: tuple
    lengths: tuple


def _deliver(cx, states, coordinates, start, width, consume, consume_camera):
    counts, lengths = [], []
    for state in states:
        length, overflow = cx.temp(1, 1, nl.int32), cx.temp(1, 1, nl.int32)
        cx.ops.append(('limits', (length.slot, overflow.slot), state.total.ref(), None))
        cx.instructions['Vector'] += 2
        cx.instructions['GpSimd'] += 1
        counts.append(overflow)
        lengths.append(length)
    segment = Segment(start, len(states), tuple(lane < len(states) for lane in range(width)),
                      tuple(s.ids for s in states), tuple(s.coef for s in states), tuple(counts), tuple(lengths))
    if consume_camera is not None:
        consume_camera(cx, segment)
    for offset, state in enumerate(states):
        tile = coordinates.rows(start + offset, 1)
        corner = tile.cols(0), tile.cols(1)
        for row in range(4):
            affine = state.coef.cols(row * 3, 3)
            base = _sample(cx, affine, corner)
            cx.issue('copy', affine.cols(2), base)
            cx.release(base)
            for axis in range(2):
                slope = affine.cols(axis)
                cx.issue('mul_rows', slope, slope, tile.cols(6 + axis))
    consume(cx, segment)
    for state, overflow, length in zip(states, counts, lengths, strict=True):
        for tile in (state.keys, state.ids, state.coef, state.total, overflow, length):
            cx.release(tile)


def _segment(cx, fields, start, size, width, batches, consume, consume_camera=None):
    coordinates = fields['coordinates']
    states = [_state(cx) for _ in range(size)]
    seen = 0
    for prims, geom, table in batches:
        if table is not None:
            vertices = _vertices(cx, fields, geom, table)
            coef, valid = emit_coefficients(cx, vertices)
            cx.release(vertices)
        else:
            coef, valid = _planes(cx, fields, 0, geom)
        for offset, state in enumerate(states):
            tile = coordinates.rows(start+offset, 1)
            left, top, right, bottom = (tile.cols(axis) for axis in range(4))
            corners = ((left, top), (right, top), (right, bottom), (left, bottom))
            keep, key = emit_tile(cx, coef, valid, corners, (tile.cols(4), tile.cols(5)))
            _merge(cx, state, keep, key, coef, prims, seen)
            cx.release(keep)
            cx.release(key)
        cx.release(coef)
        cx.release(valid)
        seen += len(geom)
    _deliver(cx, states, coordinates, start, width, consume, consume_camera)


def _batches(mesh, size, drawn=None):
    """Batches ``(prims, geoms, table)`` of at most ``size`` primitives in order, over the primitives the pixel
    stage draws (``drawn``, all when None): triangles (``table`` holds their local vertices), then planes. A
    batch may join several runs of consecutive primitives; ``prims`` holds their indices."""
    count = mesh.ntri + len(mesh.plane_geom)
    drawn = np.ones(count, bool) if drawn is None else np.asarray(drawn)
    for begin, end, triangles in ((0, mesh.ntri, True), (mesh.ntri, count, False)):
        chosen = begin + np.flatnonzero(drawn[begin:end])
        for start in range(0, len(chosen), size):
            prims = chosen[start:start+size].astype(np.int32)
            prims.setflags(write=False)
            table = None
            if triangles:
                geom = mesh.tri_geom[prims]
                local = mesh.tri_vert[prims].astype(np.float32, copy=False)
                table = []
                for first in range(0, len(geom), 512//9):
                    table.append((first, local[first:first+512//9].reshape(1, -1).copy()))
            else:
                geom = mesh.plane_geom[prims - mesh.ntri]
            yield prims, geom, table


def emit(cx, model, fields, consume, *, max_batch=512, max_segment=32, consume_camera=None):
    """Borrow per-frame poses and frame_coordinates in the caller's Context.

    Optional consume_camera(cx, segment) emits before in-place localization;
    each retained slot holds three camera-space edge triples and one inverse-depth triple.
    Both callbacks borrow read-only views valid only during their call.
    consume(cx, segment) emits immediately after localization.
    Each live slot has four triples (pixel-column slope, pixel-row slope, base).
    Pixel centers use offsets (column+.5,row+.5) from the tile's upper left.
    """
    height, width = _hw(model)
    if not (0 < height and 0 < width):
        raise ValueError('raster requires positive dimensions')
    if any(type(value) is not int or value < 1 for value in (max_batch, max_segment)):
        raise ValueError('batch and segment sizes must be positive')
    tiles = make_raster_tiles(model)
    mesh = make_render_mesh(model)
    ntiles = fields['coordinates'].shape[0]
    if not 0 < ntiles <= tiles.centers.shape[1]:
        raise ValueError('invalid coordinate window')
    drawn = drawn_primitives(model)
    batch = min(max_batch, 512, max(1, int(drawn[:mesh.ntri].sum()), len(mesh.plane_geom)))
    size = min(max_segment, ntiles)
    while True:
        batches = tuple(_batches(mesh, batch, drawn))
        if isinstance(cx, ResidentContext):
            trial = cx.trial()
        else:
            trial = _conv.Context(cx.G)
            trial.live = cx.live
            trial.shapes, trial.dtypes = list(cx.shapes), list(cx.dtypes)
        try:
            _segment(trial, fields, 0, size, size, batches, lambda *_: None)
            break
        except _conv.CapacityError:
            if batch > 1 and (batch * 48 > size * BIN_CAPACITY * 14 or size == 1):
                batch = (batch + 1) // 2
            elif size > 1:
                size = (size + 1) // 2
            else:
                raise
    for start in range(0, ntiles, size):
        _segment(cx, fields, start, min(size, ntiles-start), size, batches, consume, consume_camera)
    return batch, size


def frame_coordinates(model):
    """Static [camera,tile,8]: left/top/right/bottom, center delta, signed pitches.

    The pitches are the camera's ray steps per pixel column (x) and per pixel row (-y), which differ for a
    calibrated camera with two focal lengths (``raster_setup.static.ray_pitch``).
    """
    def prepare():
        directions = make_raster_tiles(model)
        origin = directions.corners[:, :, 0, :2]
        pitch = np.broadcast_to(ray_pitch(model)[0][:, None, :], origin.shape).astype(origin.dtype)
        coords = np.concatenate((origin, directions.corners[:, :, 2, :2], directions.centers[..., :2] - origin,
                                 pitch[..., :1], -pitch[..., 1:]), axis=-1)
        coords.setflags(write=False)
        return coords

    return model.cache((__name__, 'coordinates'), prepare)


class FrameKernel(_conv.Kernel):
    def batches(self, data):
        frames = data.nenv * self.ncam
        width = 128 * self.G
        for start in range(0, frames, width):
            active = min(width, frames-start)
            indices = start + np.arange(width) % active
            env, cam = indices // self.ncam, indices % self.ncam
            raw = (data.geom_xpos[env], data.geom_xmat[env], data.cam_xpos[env, cam],
                   data.cam_xmat[env, cam], self.coordinates[cam])
            yield tuple(np.ascontiguousarray(array, dtype=np.float32).reshape(shape)
                        for array, shape in zip(raw, self.shapes, strict=True))

    def simulate(self, data):
        if data.dtype != np.float32:
            raise TypeError('raster requires float32 Data')
        outputs = [nki.simulate(self.function)(*args) for args in self.batches(data)]
        count = data.nenv * self.ncam
        return tuple(np.concatenate([out.reshape(-1, *out.shape[2:]) for out in field])[:count].reshape(
            data.nenv, self.ncam, *field[0].shape[2:]) for field in zip(*outputs, strict=True))


def build(m=None, G=1, *, rows=1, max_batch=512, max_segment=32):
    if m is None:
        return coefficient_probe(G, rows=rows)
    cx = ResidentContext(G)
    height, width = _hw(m)
    if not (0 < height <= 64 and 0 < width <= 64):
        raise ValueError('raster requires dimensions in 1..64')
    directions = make_raster_tiles(m)
    tiles = directions.centers.shape[1]
    fields = dict(zip((*BINDING.reads, 'coordinates'), (cx.temp(count, components) for count, components in
                      ((m.ngeom, 3), (m.ngeom, 9), (1, 3), (1, 9), (tiles, 8))), strict=True))
    persistent = cx.begin_stream()
    spans = []

    def consume(context, segment):
        spans.append((segment.start, segment.count))
        for offset in range(segment.count):
            refs = tuple(items[offset].slot for items in (segment.indices, segment.coefficients,
                                                          segment.overflow, segment.lengths))
            context.ops.append(('store', refs, None, segment.start + offset))
            context.instructions['DMA'] += 4

    batch, segment = emit(cx, m, fields, consume, max_batch=max_batch, max_segment=max_segment)
    sizes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    addresses = tuple(cx.addresses)
    shape = (128, G, tiles)
    cx.instructions['DMA'] += len(fields)

    @nki.jit
    def run(geom_xpos, geom_xmat, cam_xpos, cam_xmat, coordinates):
        slots = resident_slots(sizes, dtypes, addresses, persistent)
        for index, src in enumerate((geom_xpos, geom_xmat, cam_xpos, cam_xmat, coordinates)):
            nisa.dma_copy(dst=slots[index], src=src)
        indices = nl.ndarray((*shape, BIN_CAPACITY), nl.int32, buffer=nl.shared_hbm)
        coefficients = nl.ndarray((*shape, BIN_CAPACITY, 12), nl.float32, buffer=nl.shared_hbm)
        overflow = nl.ndarray(shape, nl.int32, buffer=nl.shared_hbm)
        lengths = nl.ndarray(shape, nl.int32, buffer=nl.shared_hbm)
        with nl.no_reorder():
            for instruction in ops:
                op, refs, _, tile = instruction
                if op == 'store':
                    nisa.dma_copy(dst=indices[:, :, tile, :], src=slots[refs[0]][:, :, :, 0])
                    nisa.dma_copy(dst=coefficients[:, :, tile, :, :], src=slots[refs[1]])
                    nisa.dma_copy(dst=overflow[:, :, tile], src=slots[refs[2]][:, :, 0, 0])
                    nisa.dma_copy(dst=lengths[:, :, tile], src=slots[refs[3]][:, :, 0, 0])
                else:
                    execute_ops(slots, (instruction,))
        return indices, coefficients, overflow, lengths

    kernel = FrameKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, run, sizes[:5])
    kernel.coordinates = frame_coordinates(m)
    kernel.ncam, kernel.spans = m.ncam, tuple(spans)
    kernel.batch_size, kernel.segment_size = batch, segment
    return kernel
