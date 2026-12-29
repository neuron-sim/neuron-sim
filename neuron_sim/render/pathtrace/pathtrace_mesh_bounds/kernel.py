"""Mesh bounds of the path tracer as an NKI kernel (devices "simulator" and "trainium").

Packing: every 128-lane tile holds rays of one environment, ``G`` tiles per launch. The poses of the scene's mesh
geoms in that environment are copied into every lane of its group, so each lane holds one ray and the whole pose
table it needs. The mesh boxes and the tile boxes are compile-time constants of the kernel (one shared constant
each, copied into SBUF once per launch).

Per lane the kernel

1. rotates the ray into the frame of every mesh geom (``R^T (p - c)``, ``R^T v``) on the Vector engine;
2. forms the clipped per-axis inverse of the local direction (+MISS for zero components);
3. runs the slab test against every mesh box (level 1);
4. spreads the local ray and the level 1 result of each instance over the columns of its tiles (prefix-doubling
   copies) and runs the slab test against every tile box of the kernel's chunk (level 2).

Every lane holds a few values per tile, so one kernel covers a chunk of at most ``_CHUNK`` consecutive instance
tiles. A scene with more tiles is processed in several kernels, one per chunk; a chunk that does not fit in SBUF
even with one ray tile per launch is halved.

Minimum and maximum run through ``pathtrace_math.kernel.PathWork``; reciprocals start from the Scalar-engine table
and refine on the Vector engine. Every launch goes through ``Kernel.simulate_batch``: the NKI simulator, or a
standalone launch on a NeuronCore inside ``runtime.executor.using('trn')``. The host validates and packs the lanes;
after every launch it turns that launch's 0/1 mask columns into candidate rows (``np.nonzero``) with the launch's
local rays and entries, so no array over all rays and all tiles is formed. The rows of all launches are sorted
as in the reference. Kernels take float32 only.
"""

from dataclasses import dataclass
from itertools import batched
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.render.pathtrace.pathtrace_math.kernel import PathWork, execute_ops
from neuron_sim.render.pathtrace.pathtrace_mesh_bounds.reference import _empty, _inputs, _sorted
from neuron_sim.render.pathtrace.pathtrace_mesh_bounds.static import BINDING
from neuron_sim.render.pathtrace.pathtrace_scene.static import MISS
from neuron_sim.runtime import conv
from neuron_sim.runtime.layout_render import RAY_LANES, ray_tiles

_LARGEST_G = 16
# Most instance tiles one kernel tests; about 100 bytes per tile and lane stay far below the SBUF capacity.
_CHUNK = 512
_CONSTANTS = ('mesh_box', 'tile_box')
# Per-lane fields ``emit`` writes, which are also the launch outputs of the standalone kernel.
_WRITES = ('local_pnt', 'local_vec', 'tile_mask', 'tile_entry')


def _spread(cx, target, column):
    """Copy the ``(rows, 1)`` view ``column`` into every column of the ``(rows, n)`` view ``target``.

    One copy of the column, then copies that double the filled prefix: ``1 + ceil(log2(n))`` copies.
    """
    width = target.shape[1]
    if not width:
        return
    cx.issue('copy', target.cols(0), column)
    filled = 1
    while filled < width:
        step = min(filled, width - filled)
        cx.issue('copy', target.cols(filled, step), target.cols(0, step))
        filled += step


def _transform(cx, positions, rotations, point, direction, local_pnt, local_vec):
    """Write ``R^T (p - c)`` and ``R^T v`` of every mesh geom (column) into the ``(3, nmg)`` outputs."""
    for column in range(local_pnt.shape[1]):
        work = PathWork(cx)
        delta = work.op('sub', point, positions.rows(column, 1))
        matrix = rotations.rows(column, 1)
        for source, target in ((delta, local_pnt), (direction, local_vec)):
            for axis in range(3):
                value = work.dot([source.cols(index) for index in range(3)],
                                 [matrix.cols(3 * index + axis) for index in range(3)])
                cx.issue('copy', target.rows(axis, 1).cols(column), value)
        work.finish()


def _inverse(cx, vector):
    """Per-axis ``1 / v`` of a whole tile, +MISS where ``v == 0``, clipped to [-MISS, MISS]."""
    work = PathWork(cx)
    zero = work.op('le', work.op('abs', vector), 0.)
    moving = work.op('lt', zero, 0.5)
    inverse = work.clip(work.recip(work.select(moving, vector, 1.)), -MISS, MISS)
    result = work.select(moving, inverse, MISS)
    work.finish(result)
    return result


def _slab(cx, box, point, inverse, limit):
    """Slab test of ``(3, n)`` local rays against the ``(6, n)`` boxes (rows: low xyz, high xyz).

    ``limit`` is the ``(1, n)`` ray length. Returns whole ``(1, n)`` tiles ``(hit, entry)`` that the caller
    releases: ``hit`` is 1 where ``near <= far``, ``far >= 0`` and ``entry < limit``; ``entry = max(near, 0)``.
    """
    near = far = None
    for axis in range(3):
        work = PathWork(cx)
        origin, scale = point.rows(axis, 1), inverse.rows(axis, 1)
        t0 = work.op('mul', work.op('sub', box.rows(axis, 1), origin), scale)
        t1 = work.op('mul', work.op('sub', box.rows(3 + axis, 1), origin), scale)
        low, high = work.minimum(t0, t1), work.maximum(t0, t1)
        if near is not None:
            low, high = work.maximum(near, low), work.minimum(far, high)
            cx.release(near)
            cx.release(far)
        work.finish(low, high)
        near, far = low, high
    work = PathWork(cx)
    entry = work.maximum(near, 0.)
    hit = work.all(work.alu('gte', far, near), work.op('ge', far, 0.), work.op('greater', limit, entry))
    work.finish(hit, entry)
    cx.release(near)
    cx.release(far)
    return hit, entry


def _range(scene, tiles):
    """``(first, stop)`` of the instance tiles one kernel covers: all of them by default."""
    ninst = len(scene.tile_instance)
    if tiles is None:
        return 0, ninst
    first, stop = (int(value) for value in tiles)
    if not 0 <= first <= stop <= ninst:
        raise ValueError(f'pathtrace_mesh_bounds: tiles must be a range inside [0, {ninst}], got {tiles}')
    return first, stop


def emit(cx, scene, tiles=None):
    """Emit the mesh bounds of one ray per lane for ``scene`` and the instance tiles ``tiles`` (``(first, stop)``).

    ``cx.fields`` must hold the reads of ``BINDING`` (``geom_xpos (nmg, 3)`` and ``geom_xmat (nmg, 9)`` of the mesh
    geoms only, ``ray_pnt (1, 3)``, ``ray_vec (1, 3)``, ``t_max (1, 1)``), the per-lane outputs ``local_pnt`` and
    ``local_vec`` ``(3, nmg)``, ``tile_mask`` and ``tile_entry`` ``(1, max(n, 1))`` with ``n = stop - first``
    (dense over the chunk's tiles: a lane holds one ray), and the constant tiles ``mesh_box (6, nmg)`` and
    ``tile_box (6, max(n, 1))`` (rows: low xyz, high xyz) of those tiles. ``tiles`` defaults to every instance
    tile. The mask is written as 0/1; the entry is ``MISS`` where the mask is 0. Every temporary is released
    before returning. The host of ``mesh_bounds`` turns the mask into candidate rows; a fused kernel uses the
    mask as the lane mask of its triangle tests.
    """
    first, stop = _range(scene, tiles)
    nmg, ninst = len(scene.mesh_geoms), stop - first
    positions, rotations, point, direction, limit = (cx.fields[name] for name in BINDING.reads)
    local_pnt, local_vec, tile_mask, tile_entry = (cx.fields[name] for name in _WRITES)
    mesh_box, tile_box = (cx.fields[name] for name in _CONSTANTS)
    if local_pnt.shape != (3, nmg) or tile_mask.shape != (1, max(ninst, 1)):
        raise ValueError('pathtrace_mesh_bounds: the fields do not match the scene')
    _transform(cx, positions, rotations, point, direction, local_pnt, local_vec)
    inverse = _inverse(cx, local_vec)
    limits = cx.temp(1, max(nmg, ninst))
    _spread(cx, limits, limit)
    passed, entry = _slab(cx, mesh_box, local_pnt, inverse, limits.cols(0, nmg))
    cx.release(entry)
    cx.issue('fill', tile_entry, tile_entry, MISS)
    if not ninst:
        cx.issue('fill', tile_mask, tile_mask, 0.)
        for tile in (passed, inverse, limits):
            cx.release(tile)
        return
    points, inverses, passes = cx.temp(3, ninst), cx.temp(3, ninst), cx.temp(1, ninst)
    start = np.asarray(scene.instance_start)
    for column in range(nmg):
        low, high = max(int(start[column]), first), min(int(start[column + 1]), stop)
        if high > low:
            _spread(cx, points.cols(low - first, high - low), local_pnt.cols(column))
            _spread(cx, inverses.cols(low - first, high - low), inverse.cols(column))
            _spread(cx, passes.cols(low - first, high - low), passed.cols(column))
    for tile in (passed, inverse):
        cx.release(tile)
    hit, entry = _slab(cx, tile_box, points, inverses, limits.cols(0, ninst))
    for tile in (points, inverses, limits):
        cx.release(tile)
    cx.issue('mul', tile_mask, hit, passes)
    cx.issue('copy_if', tile_entry, entry, tile_mask)
    for tile in (hit, entry, passes):
        cx.release(tile)


def _upper(value):
    """float32 values that are >= the given float64 values (outward rounding of box maxima)."""
    rounded = np.asarray(value, np.float64).astype(np.float32)
    return np.where(rounded < value, np.nextafter(rounded, np.float32(np.inf)), rounded).astype(np.float32)


def _lower(value):
    """float32 values that are <= the given float64 values (outward rounding of box minima)."""
    rounded = np.asarray(value, np.float64).astype(np.float32)
    return np.where(rounded > value, np.nextafter(rounded, np.float32(-np.inf)), rounded).astype(np.float32)


def _boxes(aabb, width):
    """A ``(6, width)`` float32 box table (rows: low xyz, high xyz) from ``(n, 2, 3)`` boxes, rounded outward.

    Columns past ``n`` hold the empty box ``[1, -1]``.
    """
    aabb = np.asarray(aabb, np.float64)
    table = np.empty((6, width), np.float32)
    table[:3], table[3:] = 1, -1
    table[:3, :len(aabb)] = _lower(aabb[:, 0].T)
    table[3:, :len(aabb)] = _upper(aabb[:, 1].T)
    return table


@dataclass
class _MeshBoundsKernel(conv.Kernel):
    """The mesh bounds kernel of one scene; packs per-environment ray tiles and pose tables."""

    nmg: int = 0
    ninst: int = 0

    def _packed(self, d):
        """Yield ``(ray tiles, args)`` per launch; ``d`` has the mesh geom poses and the float32 rays."""
        for batch in batched(ray_tiles(d.ray_pnt, d.ray_vec), self.G):
            args = tuple(np.zeros(shape, np.float32) for shape in self.shapes)
            for group, tile in enumerate(batch):
                count = int(tile.valid.sum())
                args[0][:, group] = d.geom_xpos[tile.env]
                args[1][:, group] = d.geom_xmat[tile.env]
                args[2][:, group, 0] = tile.pnt
                args[3][:, group, 0] = tile.vec
                args[4][:count, group, 0, 0] = d.t_max[tile.env, tile.start:tile.start + count]
            yield batch, args

    def batches(self, d):
        for _, args in self._packed(d):
            yield args


def _build(scene, G, first, stop):
    nmg, ninst = len(scene.mesh_geoms), stop - first
    if not nmg:
        raise ValueError('pathtrace_mesh_bounds: the scene has no mesh geoms; there is nothing to build')
    width = max(ninst, 1)
    cx = conv.Context(G)
    try:
        for name, shape in zip((*BINDING.reads, *_WRITES, *_CONSTANTS),
                               ((nmg, 3), (nmg, 9), (1, 3), (1, 3), (1, 1),
                                (3, nmg), (3, nmg), (1, width), (1, width), (6, nmg), (6, width)), strict=True):
            cx.fields[name] = cx.temp(*shape)
        emit(cx, scene, (first, stop))
        if cx.slot_bytes > conv.CAPACITY:
            raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')
    except conv.CapacityError as error:
        raise conv.CapacityError(f'pathtrace_mesh_bounds: {ninst} mesh tiles of {nmg} mesh geoms do not fit in '
                                 f'SBUF with G={G}: {error}') from error
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    reads = tuple(cx.fields[name].slot for name in BINDING.reads)
    writes = tuple(cx.fields[name].slot for name in _WRITES)
    constants = tuple((cx.fields[name].slot,
                       np.ascontiguousarray(np.broadcast_to(table, shapes[cx.fields[name].slot]), np.float32))
                      for name, table in zip(_CONSTANTS, (_boxes(scene.mesh_aabb, nmg),
                                                          _boxes(scene.tile_aabb[first:stop], width)),
                                         strict=True))
    cx.instructions['DMA'] += len(reads) + len(constants) + len(writes)

    @nki.jit
    def mesh_bounds_kernel(geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in zip(reads, (geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max), strict=True):
            nisa.dma_copy(dst=slots[index], src=source)
        for index, value in constants:
            nisa.dma_copy(dst=slots[index], src=conv.shared_constant(value))
        execute_ops(slots, ops)
        local_pnt = nl.ndarray(shapes[writes[0]], dtype=nl.float32, buffer=nl.shared_hbm)
        local_vec = nl.ndarray(shapes[writes[1]], dtype=nl.float32, buffer=nl.shared_hbm)
        tile_mask = nl.ndarray(shapes[writes[2]], dtype=nl.float32, buffer=nl.shared_hbm)
        tile_entry = nl.ndarray(shapes[writes[3]], dtype=nl.float32, buffer=nl.shared_hbm)
        for output, index in zip((local_pnt, local_vec, tile_mask, tile_entry), writes, strict=True):
            nisa.dma_copy(dst=output, src=slots[index])
        return local_pnt, local_vec, tile_mask, tile_entry

    return _MeshBoundsKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                             mesh_bounds_kernel, tuple(shapes[index] for index in reads), output_names=_WRITES,
                             nmg=nmg, ninst=ninst)


def build(scene, G=1, tiles=None):
    """Build the mesh bounds kernel of ``scene`` for ``G`` ray tiles of 128 lanes per launch.

    ``tiles`` is the ``(first, stop)`` range of instance tiles the kernel tests (default: all of them).
    Cached on ``scene.model`` per scene key, ``G`` and range. Raises ValueError for a scene without mesh geoms,
    a bad ``G`` or a bad range and ``runtime.conv.CapacityError``, naming the tile count, when the tables do
    not fit in SBUF.
    """
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    first, stop = _range(scene, tiles)
    return scene.model.cache((__name__, scene.key, G, first, stop), lambda: _build(scene, G, first, stop))


def _group(tiles):
    """The smallest power of two ``G`` with ``G >= tiles``, at most ``_LARGEST_G``."""
    G = 1
    while G < tiles and G < _LARGEST_G:
        G *= 2
    return G


def _fitting(scene, G, tiles):
    """The kernel of the tile range ``tiles`` for the largest ``G`` up to the given one that fits in SBUF."""
    while True:
        try:
            return build(scene, G, tiles)
        except conv.CapacityError:
            if G == 1:
                raise
            G //= 2


def _kernels(scene, G):
    """Yield ``(first, stop, kernel)`` for consecutive chunks of instance tiles that cover every tile.

    Chunks hold at most ``_CHUNK`` tiles; a chunk that does not fit with ``G = 1`` is halved. A scene without
    instance tiles gives one kernel for the empty range.
    """
    ninst = len(scene.tile_instance)
    width, first = max(min(_CHUNK, ninst), 1), 0
    while True:
        stop = min(first + width, ninst)
        try:
            kernel = _fitting(scene, G, (first, stop))
        except conv.CapacityError:
            if width == 1:
                raise
            width //= 2
            continue
        yield first, stop, kernel
        first = stop
        if first >= ninst:
            return


def _rows(batch, outputs, kernel, first, stop, instance, valid, nmg):
    """Yield the candidate row blocks of one launch: ``(env, ray, tile, entry, local_pnt, local_vec)``.

    ``outputs`` are the launch's four outputs, ``instance`` the mesh geom column of each tile of the chunk
    ``first .. stop`` and ``valid`` the ``(nenv, nray)`` lane mask (padding and invalid lanes give no rows).
    """
    width = max(stop - first, 1)
    if not isinstance(outputs, tuple):
        outputs = (outputs,)
    points, vectors, masks, entries = (np.asarray(output, np.float32).reshape(RAY_LANES, kernel.G, *shape)
                                       for output, shape in zip(outputs, ((3, nmg), (3, nmg), (width,), (width,)),
                                                                strict=True))
    for group, tile in enumerate(batch):
        count = int(tile.valid.sum())
        hit = (masks[:count, group, :stop - first] > 0.5) & valid[tile.env, tile.start:tile.start + count, None]
        lane, col = np.nonzero(hit)
        column = instance[col]
        yield (np.full(lane.size, tile.env, np.int32), (tile.start + lane).astype(np.int32),
               (first + col).astype(np.int32), entries[lane, group, col],
               points[:, group][lane, :, column], vectors[:, group][lane, :, column])


def mesh_bounds(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid):
    """Return the candidate mesh tiles of every ray as float32 ``MeshBounds`` rows, computed by the NKI kernel.

    Same arguments, checks and result as the reference ``mesh_bounds`` (rows sorted by ``(env, ray, entry,
    tile)``), but every float input must be float32 (TypeError otherwise) and the result is float32. Rays are
    packed per environment, 128 lanes per tile and up to 16 tiles per launch; every launch goes through
    ``Kernel.simulate_batch`` (simulator, or a NeuronCore inside ``runtime.executor.using('trn')``). The host turns
    each launch's mask into rows right away, so it never holds an array over all rays and all tiles. A scene
    without mesh tiles, or a batch without valid lanes, launches nothing. The instance tiles are tested in
    chunks of at most ``_CHUNK`` tiles, one kernel per chunk, so the tile count of the scene is not limited by
    SBUF. Raises ``runtime.conv.CapacityError`` only when the mesh geom tables alone do not fit with one ray
    tile and one instance tile per launch.
    """
    geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid, _ = _inputs(
        scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid)
    for name, array in (('geom_xpos', geom_xpos), ('geom_xmat', geom_xmat), ('ray_pnt', ray_pnt),
                        ('ray_vec', ray_vec), ('t_max', t_max)):
        if array.dtype != np.float32:
            raise TypeError(f'pathtrace_mesh_bounds: the kernel takes float32 only, got {name} {array.dtype}')
    nenv, nray = valid.shape
    geoms = np.asarray(scene.mesh_geoms)
    nmg, ninst = len(geoms), len(scene.tile_instance)
    if not nmg or not ninst or not valid.any():
        return _empty(np.float32)
    lane = valid[..., None]
    data = SimpleNamespace(
        geom_xpos=np.ascontiguousarray(geom_xpos[:, geoms]),
        geom_xmat=np.ascontiguousarray(geom_xmat[:, geoms].reshape(nenv, nmg, 9)),
        ray_pnt=np.where(lane, ray_pnt, np.float32(0)),
        ray_vec=np.where(lane, ray_vec, np.float32(0)),
        t_max=np.where(valid, t_max, np.float32(0)),
    )
    tile_instance = np.asarray(scene.tile_instance)
    parts = []
    for first, stop, kernel in _kernels(scene, _group(nenv * -(-nray // RAY_LANES))):
        instance = tile_instance[first:stop]
        for batch, args in kernel._packed(data):
            parts.extend(_rows(batch, kernel.simulate_batch(*args), kernel, first, stop, instance, valid, nmg))
    return _sorted(parts, np.float32)
