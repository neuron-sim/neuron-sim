# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/ray.py, src/engine/engine_ray.c (MuJoCo 4.1.0).
# Changes: NKI form over 128-lane groups of (ray, mesh tile) rows; the ray/triangle test in the coefficient-table
#   form of primitives/ray_mesh on the tensor engine, with a per-group table input; nearest face with its edge
#   values for barycentric weights; a compile-time constant table form for fused kernels.
"""Nearest triangle hit of candidate (ray, mesh tile) rows as an NKI kernel (devices "simulator" and "trainium").

What runs where:

- Host: checks the rows, sorts the valid rows by tile table (stable), fills 128-lane groups with rows of one
  table, packs ``G`` groups per launch with each group's table, and after the launches finishes the result: the
  global face (``tile_face[table, slot]``) and the barycentric weights from the three edge values.
- Kernel (launched through ``Kernel.simulate_batch``: the NKI simulator, or one standalone launch on a NeuronCore
  inside ``runtime.executor.using('trn')``): per lane the features ``[v, cross(p, v), p, 1]`` are built on the
  Vector engine, transposed on the tensor engine and multiplied with the group's ``(10, 5 * TILE)`` table, which
  is copied from the table input into SBUF per group. Every face gets its edge, denominator and distance tests on
  the Vector engine; a pairwise reduction over the faces keeps the nearest one (equal distances: the smaller slot)
  and carries its slot, distance and three edge values. One launch returns ``(128, G, 1, 5)`` values
  ``[t, slot, e01, e12, e20]`` (``t = MISS`` on a miss).

Fused kernels. ``emit_table`` puts one tile table into SBUF as a compile-time constant (the ``'tile_table'`` op,
the same table in every group) and ``emit(..., source=<its slot>)`` tests every lane against it, so a kernel can
sweep the constant tiles of a scene without a table input. A kernel that emits either must run its ops through
this module's ``execute_ops``.

Float32 only. Within about 1e-4 of a triangle edge float32 rounding of the dot products can change the sign of an
edge value compared to the float64 reference, so a ray on a shared edge may report the neighbouring face.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.ray_extra import kernel as _ray_extra
from neuron_sim.primitives.ray_mesh.kernel import BLOCK
from neuron_sim.render.pathtrace.pathtrace_scene.static import MISS, TILE
from neuron_sim.render.pathtrace.pathtrace_triangle_hit.reference import _finish, _rows
from neuron_sim.render.pathtrace.pathtrace_triangle_hit.static import BINDING
from neuron_sim.runtime import conv

_BUILT = {}
_LANES = 128
_LARGEST_G = 16
_FIELDS = 5
_DENOMINATOR = 1e-15


def _custom(work, name, like, left, right):
    """Append an operation of this module's ``execute_ops`` that writes a new tile shaped like ``like``."""
    out = work.keep(work.cx.temp(*like.shape))
    work.cx.ops.append((name, out.ref(), left.ref(), right.ref()))
    work.cx.instructions['Vector'] += work.cx.G
    return out


def _reduce(cx, fields):
    """Reduce ``fields = (t, slot, e01, e12, e20)``, tiles of one row, to their column 0, in place.

    Column 0 ends up holding the entry with the smallest ``t``; equal ``t`` goes to the smaller ``slot``. The
    comparison is a total order on ``(t, slot)``, so the pairwise tree gives the same entry in any pairing.
    """
    t, slot = fields[:2]
    width = t.shape[1]
    while width > 1:
        half = width // 2
        keep = width - half
        first = tuple(field.cols(0, half) for field in fields)
        second = tuple(field.cols(keep, half) for field in fields)
        work = _ray_extra._Math(cx)
        closer = work.op('greater', first[0], second[0])
        farther = work.op('greater', second[0], first[0])
        tied = work.op('le', work.op('add', closer, farther), 0.)
        lower = work.op('greater', first[1], second[1])
        choose = work.op('add', closer, work.op('mul', tied, lower))
        for dst, src in zip(first, second, strict=True):
            cx.issue('copy_if', dst, src, choose)
        work.finish()
        width = keep


def _check_tile(tile):
    if isinstance(tile, bool) or not isinstance(tile, int) or not 1 <= tile <= BLOCK:
        raise ValueError(f'pathtrace: tile must be an integer in [1, {BLOCK}], got {tile!r}')


def _table_slot(cx, source, tile):
    """True when ``source`` is a slot of ``cx`` that holds a table from ``emit_table``, False for a kernel input.

    A kernel input is a negative index, counted from the end of the slot list the kernel passes to
    ``execute_ops`` (its inputs come after the slots of ``cx``). A non-negative index must be a live
    ``(1, 5 * tile)`` slot of ``cx``; anything else raises ValueError.
    """
    if isinstance(source, bool) or not isinstance(source, (int, np.integer)):
        raise ValueError(f'pathtrace: source must be a slot index, got {source!r}')
    if source < 0:
        return False
    if source >= len(cx.shapes) or cx.shapes[source] != (_LANES, cx.G, 1, _FIELDS * tile) or source in cx.free:
        raise ValueError(f'pathtrace: slot {source} is not a live tile table of {tile} faces from emit_table')
    return True


def emit(cx, local_pnt, local_vec, t_max, tile=TILE, source=-1):
    """Emit the nearest-face search of one tile table per 128-lane group and return its ``(1, 5)`` result tile.

    ``local_pnt``, ``local_vec`` are ``(1, 3)`` tiles (one ray per lane, in the mesh frame), ``t_max`` a ``(1, 1)``
    tile (exclusive distance limit; 0 disables a lane). ``source`` names the table, as an index into the ``slots``
    list given to ``execute_ops``: either a negative index of a ``(10, G, 1, 5 * tile)`` kernel input appended after
    the slots of ``cx`` (the kernel of this unit appends it last, hence the default -1; each group reads its own
    table), or
    the slot of a table tile from ``emit_table`` (``table.slot``; every group reads the same constant table, which
    the tensor engine reads in place). The result columns are ``[t, slot, e01, e12, e20]`` of the nearest face,
    ``t = MISS`` when no face is hit. The caller's tiles are left alive; every temporary is released.
    """
    if local_pnt.shape != (1, 3) or local_vec.shape != (1, 3) or t_max.shape != (1, 1):
        raise ValueError('expected (1, 3) ray tiles and a (1, 1) limit tile per lane')
    _check_tile(tile)
    constant = _table_slot(cx, source, tile)
    features = cx.temp(1, 10)
    cx.issue('copy', features.cols(0, 3), local_vec)
    cx.issue('copy', features.cols(6, 3), local_pnt)
    cx.issue('fill', features.cols(9), features.cols(9), 1.)
    for axis in range(3):
        first, second = (axis + 1) % 3, (axis + 2) % 3
        moment = features.cols(3 + axis)
        cx.issue('mul', moment, local_pnt.cols(first), local_vec.cols(second))
        other = cx.binary('mul', local_pnt.cols(second), local_vec.cols(first))
        cx.issue('sub', moment, moment, other)
        cx.release(other)
    stationary = cx.temp(1, _LANES)
    cx.ops.append(('transpose', stationary.slot, features.slot, None))
    cx.instructions['Tensor'] += cx.G
    cx.instructions['Vector'] += cx.G
    cx.release(features)
    moving = None if constant else cx.temp(1, _FIELDS * tile)
    values = [cx.temp(1, tile) for _ in range(_FIELDS)]
    if constant:
        cx.ops.append(('tile_intersect', tuple(value.slot for value in values), (stationary.slot, int(source)), None))
    else:
        cx.ops.append(('tile_intersect', tuple(value.slot for value in values), (stationary.slot, moving.slot),
                       int(source)))
        cx.instructions['DMA'] += cx.G
        cx.release(moving)
    cx.instructions['Tensor'] += cx.G
    cx.instructions['Vector'] += _FIELDS * cx.G
    cx.release(stationary)
    e01, e12, e20, numerator, denominator = values
    slot = cx.temp(1, tile)
    cx.ops.append(('iota', slot.slot, tile, None))
    cx.instructions['GpSimd'] += 1
    if cx.G > 1:
        cx.ops.append(('repeat_group', slot.slot, None, None))
        cx.instructions['Vector'] += cx.G - 1
    work = _ray_extra._Math(cx)
    low = work.alu('min', work.alu('min', e01, e12), e20)
    high = work.alu('max', work.alu('max', e01, e12), e20)
    inside = work.alu('max', work.op('ge', low, 0.), work.op('le', high, 0.))
    steady = work.op('ge', work.op('abs', denominator), _DENOMINATOR)
    distance = work.op('mul', numerator, work.recip(work.select(steady, denominator, 1.)))
    ahead = work.op('ge', distance, 0.)
    short = _custom(work, 'below', distance, distance, t_max)
    valid = work.all(inside, steady, ahead, short)
    cx.issue('fill', numerator, numerator, MISS)
    cx.issue('copy_if', numerator, distance, valid)
    work.finish()
    cx.release(denominator)
    fields = (numerator, slot, e01, e12, e20)
    _reduce(cx, fields)
    out = cx.temp(1, _FIELDS)
    for column, field in enumerate(fields):
        cx.issue('copy', out.cols(column), field.cols(0))
        cx.release(field)
    return out


def emit_table(cx, coef):
    """Emit a constant tile table and return its ``(1, 5 * tile)`` tile, for ``emit(..., source=table.slot)``.

    ``coef`` is one ``(10, 5 * tile)`` table of ray/triangle coefficient columns (one entry of
    ``Scene.tile_coef``, whose padding slots already hold zero columns), ``1 <= tile <= BLOCK``; it is stored as
    float32. The ``'tile_table'`` op copies the table from one shared constant into partitions 0 .. 9 of the tile in
    every group, once per launch, so it is compiled into the kernel. The caller releases the tile when its last
    ``emit`` is done.
    """
    table = np.array(coef, dtype=np.float32)
    if table.ndim != 2 or table.shape[0] != 10 or table.shape[1] % _FIELDS:
        raise ValueError(f'pathtrace: coef must have shape (10, 5 * tile), got {table.shape}')
    _check_tile(table.shape[1] // _FIELDS)
    if not np.all(np.isfinite(table)):
        raise ValueError('pathtrace: coef must be finite')
    table.flags.writeable = False
    tile = cx.temp(1, table.shape[1])
    cx.ops.append(('tile_table', tile.slot, None, table))
    cx.instructions['DMA'] += cx.G
    return tile


def execute_ops(slots, ops):
    """Run the operations emitted by ``emit`` and ``emit_table`` on SBUF slots.

    Adds ``'tile_table'`` (copy a ``(10, 5 * tile)`` shared constant into partitions 0 .. 9 of every group of a
    tile), ``'tile_intersect'`` (per group: copy the group's table from the input ``slots[source]`` into the moving
    tile, or read a constant table tile in place when there is no source, multiply it with the transposed features
    on the tensor engine and split the five interleaved fields), ``'below'`` (per lane ``value < limit`` against the
    lane's own limit) and ``'repeat_group'`` (copy group 0 of a tile to every other group). Everything else,
    ``'transpose'``, ``'iota'``, ``'min'``, ``'max'`` and the plain tile operations included, goes to
    ``primitives.ray_extra.kernel.execute_ops``.
    """
    for operation in ops:
        name, dest, left, right = operation
        if name == 'tile_table':
            constant = conv.shared_constant(np.array(right, dtype=np.float32))
            for group in range(slots[dest].shape[1]):
                nisa.dma_copy(dst=slots[dest][:10, group, 0, :], src=constant)
        elif name == 'tile_intersect':
            fixed, moving = left
            width = slots[moving].shape[-1]
            for group in range(slots[fixed].shape[1]):
                if right is not None:
                    nisa.dma_copy(dst=slots[moving][:10, group, 0, :], src=slots[right][:10, group, 0, :])
                result = nl.ndarray((_LANES, width), nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=result, stationary=slots[fixed][:10, group, 0, :],
                               moving=slots[moving][:10, group, 0, :], accumulate=False)
                for field in range(_FIELDS):
                    nisa.tensor_copy(dst=slots[dest[field]][:, group, 0, :], src=result[:, field:width:_FIELDS])
        elif name == 'below':
            index, row, _, col, stop = dest
            for group in range(slots[index].shape[1]):
                nisa.tensor_scalar(dst=slots[index][:, group, row, col:stop],
                                   data=slots[left[0]][:, group, left[1], left[3]:left[4]],
                                   op0=nl.less, operand0=slots[right[0]][:, group, right[1], right[3]:right[4]],
                                   engine=nisa.vector_engine)
        elif name == 'repeat_group':
            for group in range(1, slots[dest].shape[1]):
                nisa.tensor_copy(dst=slots[dest][:, group, :, :], src=slots[dest][:, 0, :, :],
                                 engine=nisa.vector_engine)
        else:
            _ray_extra.execute_ops(slots, (operation,))


def _groups(table, valid):
    """Lane groups of the valid rows: ``(table index, row indices)`` with at most 128 rows of one table each.

    Rows are sorted by table with a stable sort, so rows of one table keep their order.
    """
    rows = np.flatnonzero(valid)
    rows = rows[np.argsort(table[rows], kind='stable')]
    keys = table[rows]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]]) if rows.size else np.zeros(0, dtype=np.int64)
    groups = []
    for first, stop in zip(starts, (*starts[1:], rows.size), strict=False):
        for start in range(first, stop, _LANES):
            groups.append((int(keys[first]), rows[start:min(start + _LANES, stop)]))
    return groups


@dataclass
class _TriangleKernel(conv.Kernel):
    """The built kernel with its own packing: 128-lane groups of rows of one tile table, ``G`` groups a launch."""

    tile: int = TILE

    def _packed(self, d):
        """Yield ``(lanes, args)`` per launch; ``lanes (G, 128)`` holds the row of every lane, -1 for empty lanes.

        ``d`` has ``table``, ``local_pnt``, ``local_vec``, ``t_max``, ``valid`` (rows) and ``tile_coef`` (float32
        tables). Empty lanes and unused groups keep ``t_max = 0`` and a zero table, so they never hit.
        """
        groups = _groups(d.table, d.valid)
        for start in range(0, len(groups), self.G):
            args = tuple(np.zeros(shape, dtype=np.float32) for shape in self.shapes)
            lanes = np.full((self.G, _LANES), -1, dtype=np.int64)
            for group, (index, rows) in enumerate(groups[start:start + self.G]):
                count = len(rows)
                args[0][:, group, 0] = d.tile_coef[index]
                args[1][:count, group, 0] = d.local_pnt[rows]
                args[2][:count, group, 0] = d.local_vec[rows]
                args[3][:count, group, 0, 0] = d.t_max[rows]
                lanes[group, :count] = rows
            yield lanes, args

    def batches(self, d):
        for _, args in self._packed(d):
            yield args

    def simulate(self, d):
        raise NotImplementedError('pathtrace_triangle_hit runs through kernel.triangle_hit, not on simulation data')


def _build(G, tile):
    cx = conv.Context(G)
    pnt, vec, limit = cx.temp(1, 3), cx.temp(1, 3), cx.temp(1, 1)
    try:
        out = emit(cx, pnt, vec, limit, tile)
    except conv.CapacityError as error:
        raise conv.CapacityError(f'pathtrace_triangle_hit: tile={tile}, G={G}: {error}') from error
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    inputs, output = (pnt.slot, vec.slot, limit.slot), out.slot
    cx.instructions['DMA'] += len(inputs) + 1

    @nki.jit
    def triangle_kernel(table, local_pnt, local_vec, t_max):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in zip(inputs, (local_pnt, local_vec, t_max), strict=True):
            nisa.dma_copy(dst=slots[index], src=field)
        slots.append(table)
        execute_ops(slots, ops)
        nearest = nl.ndarray(shapes[output], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=nearest, src=slots[output])
        return nearest

    table_shape = (10, G, 1, _FIELDS * tile)
    return _TriangleKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                           triangle_kernel, (table_shape, *(shapes[index] for index in inputs)),
                           output_names=('nearest',), tile=tile)


def build(G=1, tile=TILE):
    """Build the kernel for ``G`` groups of 128 rows per launch and tiles of ``tile`` faces.

    The tile table is a launch input, so one build serves every mesh. Built once per ``(G, tile)`` and kept for the
    process. Raises ``conv.CapacityError`` when the emission does not fit in SBUF.
    """
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    _check_tile(tile)
    if (G, tile) not in _BUILT:
        _BUILT[G, tile] = _build(G, tile)
    return _BUILT[G, tile]


def _build_table(coef, G=1):
    """A kernel whose tile table is the compile-time constant ``coef`` (``emit_table``), for tests of that form.

    Inputs ``local_pnt (128, G, 1, 3)``, ``local_vec (128, G, 1, 3)``, ``t_max (128, G, 1, 1)``; one output
    ``nearest (128, G, 1, 5)`` as in ``build``. Not cached.
    """
    cx = conv.Context(G)
    pnt, vec, limit = cx.temp(1, 3), cx.temp(1, 3), cx.temp(1, 1)
    table = emit_table(cx, coef)
    out = emit(cx, pnt, vec, limit, table.shape[1] // _FIELDS, source=table.slot)
    cx.release(table)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    inputs, output = (pnt.slot, vec.slot, limit.slot), out.slot
    cx.instructions['DMA'] += len(inputs) + 1

    @nki.jit
    def constant_table_kernel(local_pnt, local_vec, t_max):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in zip(inputs, (local_pnt, local_vec, t_max), strict=True):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        nearest = nl.ndarray(shapes[output], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=nearest, src=slots[output])
        return nearest

    return _TriangleKernel(BINDING.segment, BINDING.reads[1:], BINDING.writes, G, cx.instructions, cx.peak,
                           constant_table_kernel, tuple(shapes[index] for index in inputs),
                           output_names=('nearest',), tile=table.shape[1] // _FIELDS)


def _launcher(ngroups, tile):
    """The kernel with the smallest power of two ``G >= ngroups`` (at most ``_LARGEST_G``) that fits in SBUF."""
    G = 1
    while G < ngroups and G < _LARGEST_G:
        G *= 2
    while True:
        try:
            return build(G, tile)
        except conv.CapacityError:
            if G == 1:
                raise
            G //= 2


def triangle_hit(scene, table, local_pnt, local_vec, t_max, valid):
    """Return the nearest triangle hit of every candidate row as a float32 ``TriangleHit``.

    Same arguments, checks and result as the reference: ``scene`` (its ``tile_coef`` and ``tile_face``),
    ``table (n,)``, ``local_pnt``, ``local_vec (n, 3)``, ``t_max (n,)``, ``valid (n,)``. Rays and limits must be
    float32 (``TypeError`` otherwise); the tables are cast to float32. The host groups the valid rows by table and
    finishes faces and barycentric weights; the face search runs in the kernel, one launch per ``G`` groups.
    """
    for name, array in (('local_pnt', local_pnt), ('local_vec', local_vec), ('t_max', t_max)):
        if np.asarray(array).dtype != np.float32:
            raise TypeError(f'pathtrace: kernel {name} must be float32, got {np.asarray(array).dtype}')
    coef, faces, table, pnt, vec, t_max, valid, _ = _rows(scene, table, local_pnt, local_vec, t_max, valid)
    n = len(table)
    found = np.zeros(n, dtype=bool)
    best = np.zeros(n, dtype=np.float32)
    slot = np.zeros(n, dtype=np.int64)
    edges = np.zeros((n, 3), dtype=np.float32)
    ngroups = len(_groups(table, valid))
    if ngroups:
        kernel = _launcher(ngroups, faces.shape[1])
        # Padding slots get zero columns (zero denominator, never a hit), whatever the table holds there, so a
        # padding slot can never hide a real face in the reduction.
        real = np.repeat(faces >= 0, _FIELDS, axis=1)[:, None, :]
        tile_coef = np.where(real, coef, 0).astype(np.float32)
        data = SimpleNamespace(table=table, local_pnt=pnt, local_vec=vec, t_max=t_max, valid=valid,
                               tile_coef=tile_coef)
        for lanes, args in kernel._packed(data):
            outputs = kernel.simulate_batch(*args)
            nearest = outputs[0] if isinstance(outputs, tuple) else outputs
            values = np.asarray(nearest, dtype=np.float32).reshape(_LANES, kernel.G, _FIELDS).transpose(1, 0, 2)
            used = lanes >= 0
            rows, picked = lanes[used], values[used]
            index = np.where(np.isfinite(picked[:, 1]), np.rint(picked[:, 1]), -1).astype(np.int64)
            found[rows] = picked[:, 0] < MISS
            best[rows] = picked[:, 0]
            slot[rows] = index
            edges[rows] = picked[:, 2:]
    return _finish(faces, table, found, best, slot, edges, np.float32)
