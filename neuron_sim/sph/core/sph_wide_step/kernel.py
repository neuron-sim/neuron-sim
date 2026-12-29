"""Wide SPH kernels: the cell-sorted step of ``sph_sorted_step`` with one environment over the 128 partitions.

``build(dims, stage, viscosity, sources)`` returns one ``conv.Kernel`` per stage, in the order a step runs them
(``STAGES``). Every kernel spans ``P = 128`` partitions per environment (``runtime.layout.Placement``): per-slot
fields are ``"wide"``, sorted position ``i`` in partition ``i % 128``, row ``i // 128``, so row ``b`` is target
block ``b``; per-environment scalars and wall fields are ``"replicated"``; the scratch tables of ``static`` are
``"compact"``. A launch covers one environment. The particles live in HBM: the sort holds a few per-slot columns
in SBUF, every other stage streams one target block at a time through SBUF in a runtime loop
(``nl.fori_loop``) and gathers what it needs from the HBM tables. Every loop over the rows of a stage (target
blocks, the rows of a radix pass, the rows of 128 cells) is a runtime loop, so the instruction stream of a kernel
does not grow with the scene; only the loop over the ``ceil(R / 128)`` rows of target blocks in ``ranges``, the
radix passes and the per-list-slot and per-wall work inside a loop body are unrolled.

Stages (``STAGES``, segments ``SEGMENTS``):

``sort``
    Cell key, the skin rule and the stable radix sort over the 128 partitions. The entry decides ``rebuild``
    (``sph_sorted_step.reference.rebuild_mask``: an active slot moved more than half the skin since the build,
    the active set, support or skin changed). With ``rebuild`` the keys are the cells of the current positions
    (``sph_sorted_step.static.keys``); without, the stored keys. The sort orders the slots by ``(key, order)``,
    so a rebuild gives the contract's stable order by slot and a kept build the identity. Radix passes of
    ``static.DIGIT_BITS`` bits, least significant first, the original slot (``order``) before the key: per pass a
    one-hot of each row's digits against the 128 digit values (Vector), the digit totals and offsets by ones and
    triangular matmuls (matrix engine, exact below 2**24), each slot's rank as offset plus the earlier slots of
    its digit (a strictly-lower-triangular matmul inside its row plus a running total over the rows), and the
    permutation of ``(key, order, slot)`` by indirect DMA writes into HBM scratch at the ranks, read back in
    slot order. The state fields are then gathered in the new order (indirect DMA reads) and written with the
    sorted keys, the cache (``cache_pos``, ``cache_active``, ``cache_support``, ``cache_skin``, taken from the
    entry on a rebuild) and the tables ``slot_table``, ``key_blocks`` and ``cache_blocks``.
``ranges``
    Cell ranges and block lists. ``start`` (the first sorted position of every cell, ``sph_sorted_step.static
    .starts``) by a two-level search: the blocks whose last key lies below the cell (a compare against the block
    key rows, broadcast to every partition by a selector matmul), then the keys below the cell in the first
    other block (one row of ``key_blocks`` per partition by indirect DMA). ``blocks``: the candidate blocks of
    each target block (``static.block_lists``), with ``block_overflow``.
``lists``
    The padded neighbour lists of the build (``sph_sorted_step.reference.build``): per target block, each
    candidate block's positions and active flags at the build are read from ``cache_blocks`` into every
    partition; a candidate is listed when it is active, not the particle itself, and closer than
    ``support + skin`` to an active fluid particle. The hits are encoded ``BIG - sorted position`` and taken eight
    at a time with ``max8``, so the list holds the first ``neighbors`` in ascending sorted position. ``count`` is
    untruncated; ``overflow`` is any count above ``neighbors`` or ``block_overflow``. The lists depend only on the
    cache, so a step without rebuild recomputes the same lists (no device branch is needed for the skin rule).
``density``
    Per target block, each list slot's neighbour row of ``slot_table`` is gathered by indirect DMA and the
    Poly6 terms of ``sph_sorted_step.reference.density_terms`` are formed over the list slots at once; the
    fluid density folds the particle's own term, then the list slots left to right; the boundary increment
    folds the list from zero. Pressures by the linear EOS. Writes the per-slot outputs and ``fluid_table``.
``forces``
    The pair forces of ``sph_sorted_step.reference.forces`` per list slot (fluid pressure and viscosity, boundary
    pressure and viscosity with the wall point velocity), the four force sums folded over the list slots left to
    right, then ``evaluate``'s semi-implicit Euler step (boundary particles and non-finite positions stay put).
    Reaction and torque per wall are summed per partition over the list, then over the partitions by a ones
    matmul.

Numbers against the reference model (``sph_sorted_step.reference``):

- Exact: keys, the sort (``order``, ``key``), ``start``, the lists (``neighbor``, ``count``, ``overflow``),
  ``rebuild``, ``degree`` and ``bad_mass``. They are integer arithmetic on floats below 2**24, the cells are
  computed as ``static.cells`` computes them, and the list test is ``sum((x_i - x_j)**2) < (support + skin)**2``
  in float32 in the reference's order. The skin test compares ``4 * |dx|**2`` with ``skin**2``: a slot within a
  rounding error of half the skin can decide the other way than the reference's norm.
- The same arithmetic in the same order, except that every quotient is a product with the Vector reciprocal
  (the engine has no float divide), so density, boundary increment, pressures and every force sum agree to a few
  float32 ulps, folded in the reference's order. ``sqrt`` (GpSimd engine) and
  ``radius ** 6`` (here ``(h2 * h2) * h2``) may differ in the last bit, so the viscous terms, and everything after
  them, agree to float32 rounding. Tests compare floats to a tolerance.
- Reaction and torque sum per partition, then over partitions: another order than the reference, to rounding.

Not supported: ``dims.pair_outputs`` (the per-list-slot pair forces), ``G > 1``, ``P < 128``. A target block whose
candidate blocks exceed ``sources`` loses the neighbours beyond them and sets ``overflow``. The reaction and
torque sum takes one matmul per PSUM bank (``exchange_ops.PSUM_BANK_FLOATS`` columns), so any number of walls.

Padding: no stage relies on the padding of a wide field (``runtime.layout``): the sort and the ranges kernel mask
the positions past ``nslot`` with ``layout.wide_valid``, the list kernel by the sorted position, and the density
and force kernels read their particles from ``slot_table``, whose padding rows the sort writes as zeros.

Chip and simulator questions (none of this has run): indirect DMA writes with a per-partition ``vector_offset``
destination into HBM scratch followed by reads of that scratch in the same kernel (ordering through HBM),
``nl.ds`` row windows of SBUF tiles and of wide ports inside ``nl.fori_loop`` (DMA between a ``(128, 1, 1, w)``
window and a ``(128, w)`` tile, as ``range_scan`` does), ``scalar_offset`` windows of the compact tables as DMA
destinations inside the loop, the strided DMA patterns of ``key_blocks`` and ``cache_blocks``, ``max8`` over
``sources * 128`` columns (at most 16384 with ``static.MAX_SOURCES``), the Vector reciprocal, and descriptor throughput
of the per-neighbour gathers (``neighbors`` indirect DMAs of one row per partition per target block).
"""

from dataclasses import dataclass
from math import pi, prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime import layout as _layout
from neuron_sim.runtime.exchange_ops import kernel as _exchange
from neuron_sim.sph.core.sph_wide_step import static

STAGES = ('sort', 'ranges', 'lists', 'density', 'forces')
SEGMENTS = tuple(f'sph_wide_{stage}' for stage in STAGES)

_B = static.BLOCK
_ENGINES = ('Tensor', 'Vector', 'Scalar', 'GpSimd', 'DMA')
_POLY6 = float(np.float32(315 / (64 * pi)))
_LAPLACIAN = float(np.float32(45 / pi))
_ARGS = 24
_STATE = ('pos', 'vel', 'mass', 'material_params', 'valid', 'boundary', 'wall', 'order')


# Emission: the same stage body counts at build time and issues NKI instructions inside the kernel.


class _Fake:
    """A tile or HBM tensor while counting: every view of it is itself."""

    def __init__(self, shape=(), dtype=None):
        self.shape, self.dtype = tuple(shape), dtype

    def __getitem__(self, key):
        return self

    def broadcast(self, *args):
        return self

    def view(self, *args):
        return self

    def ap(self, *args, **kwargs):
        return self

    def reshape(self, *args):
        return self


class _Emit:
    """Issue (``device``) or count the instructions of a stage body, and track its SBUF bytes per partition.

    ``tile`` and ``free`` keep the declared live bytes, as ``conv.Context`` does for its slots; the peak is the
    kernel's ``sbuf_estimate`` and a body above ``conv.CAPACITY`` raises ``CapacityError`` at build. Instruction
    counts are per launch; the body of a runtime loop counts once per iteration.
    """

    def __init__(self, device):
        self.device = device
        self.instructions = dict.fromkeys(_ENGINES, 0)
        self.live = self.peak = 0
        self._scale = 1

    def _count(self, engine, number=1):
        self.instructions[engine] += number * self._scale

    def tile(self, shape, dtype=nl.float32):
        shape = tuple(int(size) for size in shape)
        self.live += 4 * prod(shape[1:])
        if self.live > _conv.CAPACITY:
            raise _conv.CapacityError(f'{self.live} bytes/partition exceeds {_conv.CAPACITY}')
        self.peak = max(self.peak, self.live)
        return nl.ndarray(shape, dtype, buffer=nl.sbuf) if self.device else _Fake(shape, dtype)

    def free(self, *tiles):
        for tile in tiles:
            self.live -= 4 * prod(tile.shape[1:])

    def psum(self, shape):
        return nl.ndarray(tuple(shape), nl.float32, buffer=nl.psum) if self.device else _Fake(shape)

    def hbm(self, shape):
        return nl.ndarray(tuple(shape), nl.float32, buffer=nl.shared_hbm) if self.device else _Fake(shape)

    def tt(self, dst, left, right, op):
        self._count('Vector')
        if self.device:
            nisa.tensor_tensor(dst=dst, data1=left, data2=right, op=op, engine=nisa.vector_engine)

    def ts(self, dst, data, op0, operand0, op1=None, operand1=None):
        """``dst = (data op0 operand0) op1 operand1``; an operand is an immediate or a per-partition ``(128, 1)``
        tile, broadcast over the free axes."""
        self._count('Vector')
        if not self.device:
            return
        if op1 is None:
            nisa.tensor_scalar(dst=dst, data=data, op0=op0, operand0=operand0, engine=nisa.vector_engine)
        else:
            nisa.tensor_scalar(dst=dst, data=data, op0=op0, operand0=operand0, op1=op1, operand1=operand1,
                               engine=nisa.vector_engine)

    def div(self, dst, data, divisor):
        """``dst = data * (1 / divisor)``: the Vector engine has no float divide, so the quotient is the product
        with the Vector reciprocal (float32), within an ulp or two of the reference's exact division. ``divisor``
        is a tile of ``data``'s shape or a per-partition ``(128, 1)`` tile, broadcast over the free axes."""
        inverse = self.tile(divisor.shape)
        self._count('Vector')
        if self.device:
            nisa.reciprocal(dst=inverse, data=divisor)
        if tuple(divisor.shape) == tuple(data.shape):
            self.tt(dst, data, inverse, nl.multiply)
        else:
            self.ts(dst, data, nl.multiply, inverse)
        self.free(inverse)

    def reduce(self, dst, data, op, axis):
        self._count('Vector')
        if self.device:
            nisa.tensor_reduce(dst=dst, data=data, op=op, axis=axis, engine=nisa.vector_engine)

    def copy(self, dst, src):
        self._count('Vector')
        if self.device:
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)

    def select(self, dst, src, predicate):
        """``dst = src`` where the float 0/1 ``predicate`` is set; ``dst`` is kept elsewhere."""
        self._count('Vector')
        if self.device:
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=predicate.view(nl.uint32))

    def fill(self, dst, value):
        self._count('Vector')
        if self.device:
            nisa.memset(dst=dst, value=value, engine=nisa.vector_engine)

    def finite(self, dst, data):
        """1.0 where ``data`` is finite, else 0.0."""
        self._count('Scalar')
        if self.device:
            nisa.activation(dst=dst, data=data, op=nl.is_finite)

    def sqrt(self, dst, data):
        self._count('GpSimd')
        if self.device:
            nisa.activation(dst=dst, data=data, op=nl.sqrt, engine=nisa.engine.gpsimd)

    def matmul(self, dst, stationary, moving, accumulate=False):
        self._count('Tensor')
        if self.device:
            nisa.nc_matmul(dst=dst, stationary=stationary, moving=moving, accumulate=accumulate)

    def max8(self, dst, src):
        self._count('Vector')
        if self.device:
            nisa.max8(dst=dst, src=src)

    def dma(self, dst, src):
        self._count('DMA')
        if self.device:
            nisa.dma_copy(dst=dst, src=src)

    def const(self, dst, array):
        """DMA a host float32 array of ``dst``'s shape into ``dst``."""
        self._count('DMA')
        if self.device:
            nisa.dma_copy(dst=dst, src=_conv.shared_constant(np.ascontiguousarray(array, np.float32)))

    def loop(self, count, body):
        """``body(index)`` for ``index`` in ``0 .. count - 1`` as a runtime loop; counted ``count`` times."""
        if count <= 0:
            return
        if self.device:
            nl.fori_loop(0, count, body, unroll=False)
            return
        self._scale *= count
        try:
            body(None)
        finally:
            self._scale //= count


# Host constants


def _ones():
    return np.ones((_B, _B), np.float32)


def _lower():
    """``L[k, i] = 1`` for ``k < i``: ``L^T M`` is the exclusive prefix of ``M`` over partitions."""
    lanes = np.arange(_B)
    return (lanes[:, None] < lanes[None, :]).astype(np.float32)


def _pick(lane):
    """``E[k, i] = 1`` for ``k == lane``: ``E^T M`` is partition ``lane`` of ``M`` in every partition."""
    matrix = np.zeros((_B, _B), np.float32)
    matrix[lane] = 1
    return matrix


def _columns(width):
    return np.broadcast_to(np.arange(width, dtype=np.float32), (_B, width)).copy()


def _lanes(rows=1, step=_B):
    """``(128, rows)``: ``p + step * r`` for partition ``p``, row ``r``."""
    return (np.arange(_B, dtype=np.float32)[:, None] + step * np.arange(rows, dtype=np.float32)[None, :])


# Shared pieces of the stage bodies


def _load(e, port, shape, integer=False):
    """A whole port, or a view of it, as a new float tile of ``shape``."""
    if not integer:
        tile = e.tile(shape)
        e.dma(tile, port)
        return tile
    raw = e.tile(shape, nl.int32)
    e.dma(raw, port)
    tile = e.tile(shape)
    e.copy(tile, raw)
    e.free(raw)
    return tile


def _store(e, port, tile, shape, integer=False):
    """Store float ``tile`` of ``shape`` into ``port`` (a view), as int32 when ``integer``."""
    if not integer:
        e.dma(port, tile)
        return
    raw = e.tile(shape, nl.int32)
    e.copy(raw, tile)
    e.dma(port, raw)
    e.free(raw)


def _cast(e, tile, shape, dtype=nl.uint32):
    """``tile`` (exact non-negative integers) as a new tile of ``dtype``, for DMA offsets."""
    raw = e.tile(shape, dtype)
    e.copy(raw, tile)
    return raw


def _at(e, index, size=1):
    """The runtime window ``nl.ds(index, size)`` inside the kernel (``index`` a runtime loop index or an
    expression of it); a plain slice while counting, where every view is the tensor itself."""
    return nl.ds(index, size) if e.device else slice(0, size)


def _row(e, port, index):
    """Row ``index`` (a runtime loop index) of a wide port ``(128, 1, rows, width)``: the ``(128, 1, 1, width)``
    window that a DMA copies to or from a ``(128, width)`` tile (the ``nl.ds`` row windows of ``ray`` and
    ``range_scan``)."""
    return port[:, :, _at(e, index), :]


def _table_row(e, table, shape, pattern, index, scale=1):
    """Row ``scale * index`` (``index`` a runtime loop index) of a compact table seen as the 2-D ``shape``, read
    or written through the access ``pattern``: a runtime ``scalar_offset`` on the first axis, as the windows of
    ``raster_device`` and ``batch_camera``."""
    offset = index * scale if e.device else 0
    return table.reshape(shape).ap(pattern, scalar_offset=offset, indirect_dim=0)


def _gather(table, count, width, offsets):
    """Row ``offsets[p]`` of a ``(count, width)`` table into partition ``p``: ``(128, width)``."""
    return table.reshape((count, width)).ap([[width, _B], [1, width]], vector_offset=offsets, indirect_dim=0)


def _scalar(e, port):
    """A replicated scalar port ``(128, 1, 1, 1)`` as a ``(128, 1)`` float tile."""
    return _load(e, port[:, 0, 0, :], (_B, 1))


def _any(e, flag, ones):
    """``(128, 1)``: 1.0 in every partition when any partition's ``(128, 1)`` flag is set."""
    total = e.psum((_B, 1))
    e.matmul(total, ones, flag)
    out = e.tile((_B, 1))
    e.ts(out, total, nl.greater_equal, .5)
    return out


def _counter(e, value=0.):
    tile = e.tile((_B, 1))
    e.fill(tile, value)
    return tile


def _active(e, pos, mass, valid, boundary, shape):
    """``sph_sorted_step.reference.active`` on tiles: valid, finite position, finite mass, positive for fluid.

    ``pos`` has a trailing axis of 3 after ``shape``'s axes; the others have ``shape``. Returns a new tile.
    """
    flags = e.tile((*shape[:-1], 3))
    e.finite(flags, pos)
    ok = e.tile(shape)
    e.reduce(ok, flags, nl.minimum, axis=(len(shape) - 1,))
    e.free(flags)
    finite_mass = e.tile(shape)
    e.finite(finite_mass, mass)
    positive = e.tile(shape)
    e.ts(positive, mass, nl.greater, 0.)
    e.tt(positive, positive, boundary, nl.maximum)
    e.tt(ok, ok, finite_mass, nl.multiply)
    e.tt(ok, ok, positive, nl.multiply)
    e.tt(ok, ok, valid, nl.multiply)
    e.free(finite_mass, positive)
    return ok


def _floor(e, dst, src, shape):
    """``dst = floor(src)`` for values that fit int32: convert, convert back, step down where above."""
    whole = e.tile(shape, nl.int32)
    e.copy(whole, src)
    e.copy(dst, whole)
    e.free(whole)
    above = e.tile(shape)
    e.tt(above, dst, src, nl.greater)
    e.tt(dst, dst, above, nl.subtract)
    e.free(above)


# Stage bodies. ``ins`` and ``outs`` map port names to HBM tensors of the shapes ``_ports`` gives.


def _cells(e, lay, pos, active, rows):
    """Keys ``(128, rows, 1)`` of ``static.keys``: ``floor((pos - origin) * inverse)`` clamped to the grid, the
    flat cell ``(x * ny + y) * nz + z``, and ``ncell`` where not active."""
    dims = lay.dims
    inverse = float(np.float32(1) / np.float32(dims.cell_size))
    scaled = e.tile((_B, rows, 3))
    e.fill(scaled, 0.)
    raw = e.tile((_B, rows, 3))
    for axis in range(3):
        origin = float(np.float32(dims.origin[axis]))
        e.ts(raw[:, :, axis:axis + 1], pos[:, :, axis:axis + 1], nl.subtract, origin, nl.multiply, inverse)
    finite = e.tile((_B, rows, 3))
    e.finite(finite, raw)
    e.select(scaled, raw, finite)
    e.free(raw, finite)
    for axis, size in enumerate(dims.grid_shape):
        part = scaled[:, :, axis:axis + 1]
        e.ts(part, part, nl.maximum, 0., nl.minimum, float(size - 1))
    cells = e.tile((_B, rows, 3))
    _floor(e, cells, scaled, (_B, rows, 3))
    e.free(scaled)
    _, ny, nz = dims.grid_shape
    key = e.tile((_B, rows, 1))
    e.ts(key, cells[:, :, 0:1], nl.multiply, float(ny))
    e.tt(key, key, cells[:, :, 1:2], nl.add)
    e.ts(key, key, nl.multiply, float(nz))
    e.tt(key, key, cells[:, :, 2:3], nl.add)
    e.free(cells)
    out = e.tile((_B, rows, 1))
    e.fill(out, float(dims.ncell))
    e.select(out, key, active)
    e.free(key)
    return out


def _radix_pass(e, lay, values, column, shift, constants, scratch):
    """One stable counting-sort pass of the ``(128, R, 3)`` tile ``values`` on digit ``shift`` of ``column``.

    Rank of slot ``(p, r)`` with digit ``j``: the slots of smaller digits (``offset[j]``), plus the slots of digit
    ``j`` in earlier rows (a running total), plus those in earlier partitions of row ``r`` (``L^T`` one-hot).
    ``values`` is rewritten in rank order through the HBM ``scratch``.
    """
    rows = lay.rows
    ones, lower, columns, ones_column = constants
    digit = e.tile((_B, rows, 1))
    scaled = e.tile((_B, rows, 1))
    e.ts(scaled, values[:, :, column:column + 1], nl.multiply, float(2.0 ** (-static.DIGIT_BITS * shift)))
    _floor(e, digit, scaled, (_B, rows, 1))
    e.ts(scaled, digit, nl.multiply, float(2.0 ** -static.DIGIT_BITS))
    high = e.tile((_B, rows, 1))
    _floor(e, high, scaled, (_B, rows, 1))
    e.ts(high, high, nl.multiply, float(-_B))
    e.tt(digit, digit, high, nl.add)
    e.free(high, scaled)

    # Every per-row loop is a runtime loop over the rows (``nl.ds`` windows of the whole tiles, copied into
    # one-row scratch tiles), so the instruction stream does not grow with R.
    hot = e.tile((_B, _B))
    counts = e.tile((_B, _B))
    e.fill(counts, 0.)
    cell = e.tile((_B, 1, 1))

    def tally(index):
        e.copy(cell, digit[:, _at(e, index), :])
        e.ts(hot, columns, nl.equal, cell[:, 0, :])
        e.tt(counts, counts, hot, nl.add)

    e.loop(rows, tally)
    totals = e.psum((_B, 1))
    e.matmul(totals, counts, ones_column)
    column_totals = e.tile((_B, 1))
    e.copy(column_totals, totals)
    below = e.tile((_B, _B))
    e.ts(below, lower, nl.multiply, column_totals)
    e.free(column_totals)
    offsets = e.psum((_B, _B))
    e.matmul(offsets, ones, below)
    running = e.tile((_B, _B))
    e.copy(running, offsets)
    e.free(below, counts)

    rank = e.tile((_B, rows, 1))
    spread = e.tile((_B, _B))
    before = e.psum((_B, _B))
    totals_row = e.psum((_B, _B))

    def ranks(index):
        e.copy(cell, digit[:, _at(e, index), :])
        e.ts(hot, columns, nl.equal, cell[:, 0, :])
        e.matmul(before, lower, hot)
        e.matmul(totals_row, ones, hot)
        e.tt(spread, before, running, nl.add)
        e.tt(spread, spread, hot, nl.multiply)
        e.reduce(cell[:, 0, :], spread, nl.add, axis=(1,))
        e.copy(rank[:, _at(e, index), :], cell)
        e.tt(running, running, totals_row, nl.add)

    e.loop(rows, ranks)
    e.free(spread, running, hot, cell, digit)

    target = e.tile((_B, 1, 1), nl.uint32)
    moving = e.tile((_B, 1, 3))

    def scatter(index):
        e.copy(target, rank[:, _at(e, index), :])
        e.copy(moving, values[:, _at(e, index), :])
        e.dma(_gather(scratch, lay.slots, 3, target[:, 0, :]), moving[:, 0, :])

    e.loop(rows, scatter)
    e.free(moving, target, rank)
    e.dma(values, scratch.ap([[3, _B], [3 * _B, rows], [1, 3]]))


def _sort(e, lay, ins, outs):
    dims, rows = lay.dims, lay.rows
    shape = (_B, rows, 1)
    ones = e.tile((_B, _B))
    e.const(ones, _ones())

    pos = _load(e, ins['pos'][:, 0], (_B, rows, 3))
    mass = _load(e, ins['mass'][:, 0], shape)
    valid = _load(e, ins['valid'][:, 0], shape, integer=True)
    boundary = _load(e, ins['boundary'][:, 0], shape, integer=True)
    active = _active(e, pos, mass, valid, boundary, shape)
    e.free(valid, boundary, mass)
    # The padding positions (past nslot) are never active, whatever the padding of the fields holds.
    real = e.tile(shape)
    e.const(real[:, :, 0], _layout.wide_valid(lay.nslot, _B))
    e.tt(active, active, real, nl.multiply)
    support, skin = _scalar(e, ins['support']), _scalar(e, ins['skin'])
    cache_support, cache_skin = _scalar(e, ins['cache_support']), _scalar(e, ins['cache_skin'])

    # The skin rule: an active slot moved more than half the skin, or the active set, support or skin changed.
    cached = _load(e, ins['cache_pos'][:, 0], (_B, rows, 3))
    e.tt(cached, pos, cached, nl.subtract)
    e.tt(cached, cached, cached, nl.multiply)
    moved = e.tile(shape)
    e.reduce(moved, cached, nl.add, axis=(2,))
    e.free(cached)
    limit = e.tile((_B, 1))
    e.tt(limit, skin, skin, nl.multiply)
    e.ts(moved, moved, nl.multiply, 4., nl.greater, limit)
    e.tt(moved, moved, active, nl.multiply)
    was = _load(e, ins['cache_active'][:, 0], shape, integer=True)
    e.tt(was, was, real, nl.multiply)
    e.tt(was, was, active, nl.not_equal)
    e.tt(moved, moved, was, nl.maximum)
    e.free(was)
    flag = e.tile((_B, 1))
    e.reduce(flag, moved, nl.maximum, axis=(1, 2))
    e.free(moved)
    rebuild = _any(e, flag, ones)
    for now, then in ((support, cache_support), (skin, cache_skin)):
        e.tt(flag, now, then, nl.not_equal)
        e.tt(rebuild, rebuild, flag, nl.maximum)
    e.free(flag, limit)
    every = e.tile(shape)
    e.fill(every, 0.)
    e.ts(every, every, nl.add, rebuild)

    # Sort values (key, order, slot): the key of this step, the original slot, the current physical slot.
    values = e.tile((_B, rows, 3))
    fresh = _cells(e, lay, pos, active, rows)
    e.free(pos)
    stored = _load(e, ins['key'][:, 0], shape, integer=True)
    e.select(stored, fresh, every)
    e.free(fresh)
    slot = e.tile(shape)
    e.const(slot[:, :, 0], _lanes(rows))
    e.fill(values[:, :, 0:1], float(dims.ncell))
    e.select(values[:, :, 0:1], stored, real)
    e.free(stored)
    order = _load(e, ins['order'][:, 0], shape, integer=True)
    e.copy(values[:, :, 1:2], slot)
    e.select(values[:, :, 1:2], order, real)
    e.copy(values[:, :, 2:3], slot)
    e.free(order, slot)

    lower = e.tile((_B, _B))
    e.const(lower, _lower())
    columns = e.tile((_B, _B))
    e.const(columns, _columns(_B))
    ones_column = e.tile((_B, 1))
    e.fill(ones_column, 1.)
    constants = (ones, lower, columns, ones_column)
    scratch = e.hbm((lay.slots, 3))
    for shift in range(lay.order_passes):
        _radix_pass(e, lay, values, 1, shift, constants, scratch)
    for shift in range(lay.key_passes):
        _radix_pass(e, lay, values, 0, shift, constants, scratch)
    e.free(lower, columns, ones_column, active)

    # Gather the state in the new order and write it with the tables: a runtime loop over the rows.
    widths = dict(pos=3, vel=3, mass=1, material_params=dims.nparam, valid=1, boundary=1, wall=1, order=1,
                  cache_pos=3, cache_active=1)
    integers = ('valid', 'boundary', 'wall', 'order', 'cache_active')
    entries = len(static.TABLE)
    keep3 = e.tile((_B, 3))
    e.fill(keep3, 0.)
    e.ts(keep3, keep3, nl.add, rebuild)
    lanes = e.tile((_B, 1))
    e.const(lanes, _lanes())
    block = _counter(e)

    def body(index):
        current = e.tile((_B, 1, 3))
        e.copy(current, values[:, _at(e, index), :])
        key, moved_from = current[:, 0, 0:1], current[:, 0, 2:3]
        # Flat input row of the source slot q of each sorted position: (q % 128) * R + q // 128.
        high = e.tile((_B, 1))
        e.ts(high, moved_from, nl.multiply, 1. / _B)
        flat = e.tile((_B, 1))
        _floor(e, flat, high, (_B, 1))
        e.ts(high, flat, nl.multiply, float(-_B))
        e.tt(high, high, moved_from, nl.add)
        e.ts(high, high, nl.multiply, float(rows))
        e.tt(flat, flat, high, nl.add)
        source = _cast(e, flat, (_B, 1))
        e.free(high, flat)
        # The real positions of this row (below nslot): the tables hold zeros at the padding positions.
        mine = e.tile((_B, 1))
        e.ts(mine, block, nl.multiply, float(_B))
        e.tt(mine, mine, lanes, nl.add)
        e.ts(mine, mine, nl.less, float(lay.nslot))
        here = e.tile((_B, entries))
        e.fill(here, 0.)
        e.ts(here, here, nl.add, mine)

        got = {}
        for name, width in widths.items():
            got[name] = e.tile((_B, width), nl.int32 if name in integers else nl.float32)
            e.dma(got[name], _gather(ins[name], _B * rows, width, source))
        e.free(source)
        for name in _STATE:
            e.dma(_row(e, outs[name], index), got[name])
        _store(e, _row(e, outs['key'], index), key, (_B, 1), integer=True)
        flags = {}
        for name in ('valid', 'boundary', 'wall', 'cache_active'):
            flags[name] = e.tile((_B, 1))
            e.copy(flags[name], got[name])
        now = _active(e, got['pos'], got['mass'], flags['valid'], flags['boundary'], (_B, 1))
        e.tt(now, now, mine, nl.multiply)
        e.select(got['cache_pos'], got['pos'], keep3)
        e.dma(_row(e, outs['cache_pos'], index), got['cache_pos'])
        e.select(flags['cache_active'], now, keep3[:, 0:1])
        e.tt(flags['cache_active'], flags['cache_active'], mine, nl.multiply)
        _store(e, _row(e, outs['cache_active'], index), flags['cache_active'], (_B, 1), integer=True)

        table = e.tile((_B, entries))
        e.copy(table[:, 0:3], got['pos'])
        e.copy(table[:, 3:6], got['vel'])
        e.copy(table[:, 6:7], got['mass'])
        e.copy(table[:, 7:8], now)
        e.copy(table[:, 8:9], flags['boundary'])
        e.copy(table[:, 9:10], flags['wall'])
        e.copy(table[:, 10:11], flags['valid'])
        e.copy(table[:, 11:13], got['material_params'][:, 0:2])
        block_row = e.tile((_B, len(static.CACHE)))
        e.copy(block_row[:, 0:3], got['cache_pos'])
        e.copy(block_row[:, 3:4], flags['cache_active'])
        # The padding positions read copies of other slots: the tables hold zeros there.
        clean = e.tile((_B, entries))
        e.fill(clean, 0.)
        e.select(clean, table, here)
        e.dma(_table_row(e, outs['slot_table'], (lay.slots + 1, entries), [[entries, _B], [1, entries]], index,
                         _B), clean)
        e.fill(clean, 0.)
        e.select(clean[:, 0:len(static.CACHE)], block_row, here[:, 0:len(static.CACHE)])
        e.dma(_table_row(e, outs['cache_blocks'], (rows + 1, len(static.CACHE) * _B),
                         [[1, _B], [_B, len(static.CACHE)]], index), clean[:, 0:len(static.CACHE)])
        e.dma(_table_row(e, outs['key_blocks'], (rows + 1, _B), [[1, _B], [1, 1]], index), key)
        e.free(clean, block_row, table, now, *flags.values(), *got.values(), here, mine, current)
        e.ts(block, block, nl.add, 1.)

    e.loop(rows, body)
    e.free(block, lanes, keep3, values, real)

    zero = e.tile((_B, len(static.TABLE)))
    e.fill(zero, 0.)
    e.dma(outs['slot_table'][0, lay.slots:lay.slots + 1, :], zero[0:1, :])
    e.dma(outs['cache_blocks'].ap([[1, _B], [_B, len(static.CACHE)]], offset=rows * _B * len(static.CACHE)),
          zero[:, 0:len(static.CACHE)])
    e.fill(zero[:, 0:1], float(dims.ncell + 1))
    e.dma(outs['key_blocks'].ap([[1, _B], [1, 1]], offset=rows * _B), zero[:, 0:1])
    e.free(zero)
    for name, now, then in (('cache_support', support, cache_support), ('cache_skin', skin, cache_skin)):
        e.select(then, now, rebuild)
        e.dma(outs[name][:, 0, 0, :], then)
    _store(e, outs['rebuild'][:, 0, 0, :], rebuild, (_B, 1), integer=True)
    e.free(every, rebuild, support, skin, cache_support, cache_skin, ones)


def _block_rows(e, lay, keys, pick):
    """``(128, R)``: partition ``pick`` of the ``(128, R, 1)`` key tile in every partition (selector matmul)."""
    rows = lay.rows
    selector = e.tile((_B, _B))
    e.const(selector, _pick(pick))
    out = e.tile((_B, rows))
    for first in range(0, rows, _exchange.PSUM_BANK_FLOATS):
        width = min(_exchange.PSUM_BANK_FLOATS, rows - first)
        result = e.psum((_B, width))
        e.matmul(result, selector, keys[:, first:first + width, 0])
        e.copy(out[:, first:first + width], result)
    e.free(selector)
    return out


def _count_below(e, lay, row, bound, op):
    """``(128, 1)``: the entries of the ``(128, R)`` row ``row`` for which ``entry op bound`` holds."""
    hits = e.tile((_B, lay.rows))
    e.ts(hits, row, op, bound)
    out = e.tile((_B, 1))
    e.reduce(out, hits, nl.add, axis=(1,))
    e.free(hits)
    return out


def _ranges(e, lay, ins, outs):
    dims, rows = lay.dims, lay.rows
    # The padding positions of ``key`` (past nslot) hold whatever was uploaded or written there (copies of the
    # first key after a host round trip): they count as ``ncell``, as in ``static.physical_keys``.
    loaded = _load(e, ins['key'][:, 0], (_B, rows, 1), integer=True)
    real = e.tile((_B, rows, 1))
    e.const(real[:, :, 0], _layout.wide_valid(lay.nslot, _B))
    keys = e.tile((_B, rows, 1))
    e.fill(keys, float(dims.ncell))
    e.select(keys, loaded, real)
    e.free(loaded, real)
    first = _block_rows(e, lay, keys, 0)
    last = _block_rows(e, lay, keys, _B - 1)
    e.free(keys)

    # Cell starts: blocks wholly below the cell, then the keys below it in the next block; a runtime loop over
    # the rows of 128 cells.
    lanes = e.tile((_B, 1))
    e.const(lanes, _lanes())
    cell_row = _counter(e)
    row_keys = e.tile((_B, _B))

    def starts(index):
        cell = e.tile((_B, 1))
        e.ts(cell, cell_row, nl.multiply, float(_B))
        e.tt(cell, cell, lanes, nl.add)
        whole = _count_below(e, lay, last, cell, nl.less)
        offsets = _cast(e, whole, (_B, 1))
        e.dma(row_keys, _gather(ins['key_blocks'], rows + 1, _B, offsets))
        e.free(offsets)
        inside = e.tile((_B, _B))
        e.ts(inside, row_keys, nl.less, cell)
        part = e.tile((_B, 1))
        e.reduce(part, inside, nl.add, axis=(1,))
        e.ts(whole, whole, nl.multiply, float(_B))
        e.tt(whole, whole, part, nl.add)
        _store(e, _row(e, outs['start'], index), whole, (_B, 1), integer=True)
        e.free(part, inside, whole, cell)
        e.ts(cell_row, cell_row, nl.add, 1.)

    e.loop(lay.cell_rows, starts)
    e.free(cell_row)

    # Candidate blocks of each target block b = 128 * block_row + p (static.block_lists).
    entries = e.tile((_B, lay.sources))
    e.const(entries, _columns(lay.sources))
    overflow = _counter(e)
    for block_row in range(lay.block_rows):
        index = e.tile((_B, 1))
        e.ts(index, lanes, nl.add, float(_B * block_row), nl.minimum, float(rows))
        offsets = _cast(e, index, (_B, 1))
        e.free(index)
        e.dma(row_keys, _gather(ins['key_blocks'], rows + 1, _B, offsets))
        e.free(offsets)
        low = e.tile((_B, 1))
        e.copy(low, row_keys[:, 0:1])
        masked = e.tile((_B, _B))
        e.fill(masked, -1.)
        inside = e.tile((_B, _B))
        e.ts(inside, row_keys, nl.less, float(dims.ncell))
        e.select(masked, row_keys, inside)
        high = e.tile((_B, 1))
        e.reduce(high, masked, nl.maximum, axis=(1,))
        e.free(inside, masked)
        live = e.tile((_B, 1))
        e.ts(live, low, nl.less, float(dims.ncell))
        taken, total = _counter(e, -1.), _counter(e)
        block = e.tile((_B, lay.sources))
        e.fill(block, float(rows))
        bound, begin, end, count = (e.tile((_B, 1)) for _ in range(4))
        relative, hit, other = (e.tile((_B, lay.sources)) for _ in range(3))
        for offset in lay.offsets:
            e.ts(bound, low, nl.add, float(offset - 1))
            below = _count_below(e, lay, last, bound, nl.less)
            e.ts(bound, high, nl.add, float(offset + 1))
            reach = _count_below(e, lay, first, bound, nl.less_equal)
            e.ts(end, reach, nl.add, -1.)
            e.ts(begin, taken, nl.add, 1.)
            e.tt(begin, begin, below, nl.maximum)
            e.free(below, reach)
            e.tt(count, end, begin, nl.subtract)
            e.ts(count, count, nl.add, 1., nl.maximum, 0.)
            e.tt(count, count, live, nl.multiply)
            e.tt(taken, taken, end, nl.maximum)
            e.ts(relative, entries, nl.subtract, total)
            e.ts(hit, relative, nl.greater_equal, 0.)
            e.ts(other, relative, nl.less, count)
            e.tt(hit, hit, other, nl.multiply)
            e.ts(other, relative, nl.add, begin)
            e.select(block, other, hit)
            e.tt(total, total, count, nl.add)
        e.dma(outs['blocks'][0, _B * block_row:_B * (block_row + 1), :], block)
        e.ts(count, total, nl.greater, float(lay.sources))
        e.tt(overflow, overflow, count, nl.maximum)
        e.free(relative, hit, other, bound, begin, end, count, block, taken, total, live, high, low)
    e.free(row_keys, lanes, entries, first, last)
    ones = e.tile((_B, _B))
    e.const(ones, _ones())
    flag = _any(e, overflow, ones)
    _store(e, outs['block_overflow'][:, 0, 0, :], flag, (_B, 1), integer=True)
    e.free(flag, ones, overflow)


def _lists(e, lay, ins, outs):
    rows, width, sources = lay.rows, lay.neighbors, lay.sources
    support, skin = _scalar(e, ins['support']), _scalar(e, ins['skin'])
    reach = e.tile((_B, 1))
    e.tt(reach, support, skin, nl.add)
    e.tt(reach, reach, reach, nl.multiply)
    e.free(support, skin)
    lanes = e.tile((_B, 1))
    e.const(lanes, _lanes())
    columns = e.tile((_B, _B))
    e.const(columns, _columns(_B))
    block = _counter(e)
    overflow = _counter(e)
    cache_rows = rows + 1
    stride = len(static.CACHE) * _B

    def body(index):
        here = _cast(e, block, (_B, 1))
        own = e.tile((_B, 1))
        e.ts(own, block, nl.multiply, float(_B))
        e.tt(own, own, lanes, nl.add)
        target = _load(e, _row(e, ins['cache_pos'], index), (_B, 3))
        owner = _load(e, _row(e, ins['cache_active'], index), (_B, 1), integer=True)
        wall = _load(e, _row(e, ins['boundary'], index), (_B, 1), integer=True)
        e.ts(wall, wall, nl.multiply, -1., nl.add, 1.)
        e.tt(owner, owner, wall, nl.multiply)
        # A padding position (past nslot) lists nothing, whatever the padding of the fields holds.
        e.ts(wall, own, nl.less, float(lay.nslot))
        e.tt(owner, owner, wall, nl.multiply)
        e.free(wall)
        listed = e.tile((_B, sources))
        e.dma(listed, _gather(ins['blocks'], _B * lay.block_rows, sources, here))
        e.free(here)

        encoded = e.tile((_B, sources * _B))
        e.fill(encoded, 0.)
        count = _counter(e)
        candidate = e.tile((_B, stride))
        base, part = e.tile((_B, 1)), e.tile((_B, 1))
        delta, squared, hit, slot = (e.tile((_B, _B)) for _ in range(4))
        for entry in range(sources):
            offsets = _cast(e, listed[:, entry:entry + 1], (_B, 1))
            e.dma(candidate, _gather(ins['cache_blocks'], cache_rows, stride, offsets))
            e.free(offsets)
            e.ts(base, listed[:, entry:entry + 1], nl.multiply, float(_B))
            e.ts(slot, columns, nl.add, base)
            for axis in range(3):
                e.ts(delta, candidate[:, axis * _B:(axis + 1) * _B], nl.multiply, -1., nl.add,
                     target[:, axis:axis + 1])
                if axis == 0:
                    e.tt(squared, delta, delta, nl.multiply)
                else:
                    e.tt(delta, delta, delta, nl.multiply)
                    e.tt(squared, squared, delta, nl.add)
            e.ts(hit, squared, nl.less, reach)
            e.tt(hit, hit, candidate[:, 3 * _B:4 * _B], nl.multiply)
            e.ts(delta, slot, nl.not_equal, own)
            e.tt(hit, hit, delta, nl.multiply)
            e.ts(hit, hit, nl.multiply, owner)
            e.reduce(part, hit, nl.add, axis=(1,))
            e.tt(count, count, part, nl.add)
            e.ts(slot, slot, nl.multiply, -1., nl.add, static.BIG)
            e.tt(encoded[:, entry * _B:(entry + 1) * _B], slot, hit, nl.multiply)
        e.free(delta, squared, hit, slot, base, part, candidate, listed, target, own)

        found = e.tile((_B, width))
        e.fill(found, float(static.NONE))
        top, value, present = e.tile((_B, 8)), e.tile((_B, 8)), e.tile((_B, 8))
        keep = e.tile((_B, sources * _B))
        for round_ in range(lay.extract_rounds):
            e.max8(top, encoded)
            e.ts(value, top, nl.multiply, -1., nl.add, static.BIG)
            e.ts(present, top, nl.greater, .5)
            first = 8 * round_
            size = min(8, width - first)
            e.select(found[:, first:first + size], value[:, 0:size], present[:, 0:size])
            if round_ + 1 < lay.extract_rounds:
                e.ts(keep, encoded, nl.less, top[:, 7:8])
                e.tt(encoded, encoded, keep, nl.multiply)
        e.free(keep, top, value, present, encoded, owner)
        _store(e, _row(e, outs['neighbor'], index), found, (_B, width), integer=True)
        _store(e, _row(e, outs['count'], index), count, (_B, 1), integer=True)
        e.ts(count, count, nl.greater, float(width))
        e.tt(overflow, overflow, count, nl.maximum)
        e.free(found, count)
        e.ts(block, block, nl.add, 1.)

    e.loop(rows, body)
    e.free(block, columns, lanes, reach)
    ones = e.tile((_B, _B))
    e.const(ones, _ones())
    flag = _any(e, overflow, ones)
    blocked = _load(e, ins['block_overflow'][:, 0, 0, :], (_B, 1), integer=True)
    e.tt(flag, flag, blocked, nl.maximum)
    _store(e, outs['overflow'][:, 0, 0, :], flag, (_B, 1), integer=True)
    e.free(blocked, flag, ones, overflow)


def _kernel_constants(e, support):
    """``(h, h2, scale)``: the support, its square and the Poly6 factor ``315 / (64 pi) / (h2 * h)`` per
    partition, in the reference's arithmetic."""
    square = e.tile((_B, 1))
    e.tt(square, support, support, nl.multiply)
    scale = e.tile((_B, 1))
    e.tt(scale, square, support, nl.multiply)
    factor = e.tile((_B, 1))
    e.fill(factor, _POLY6)
    e.div(scale, factor, scale)
    e.free(factor)
    return support, square, scale


def _neighbors(e, lay, ins, index, tables):
    """The list row ``index`` and each list slot's row of every ``(name, table width)`` table.

    Returns ``(present, gathered)``: ``(128, K)`` 1.0 for an entry that is not ``NONE``, and per table a
    ``(128, K, width)`` tile (a ``NONE`` entry reads the zero row).
    """
    width = lay.neighbors
    entries = _load(e, _row(e, ins['neighbor'], index), (_B, width), integer=True)
    present = e.tile((_B, width))
    e.ts(present, entries, nl.greater_equal, 0.)
    safe = e.tile((_B, width))
    e.fill(safe, float(lay.slots))
    e.select(safe, entries, present)
    e.free(entries)
    offsets = _cast(e, safe, (_B, width))
    e.free(safe)
    gathered = []
    for name, columns in tables:
        tile = e.tile((_B, width, columns))
        for entry in range(width):
            e.dma(tile[:, entry, :], _gather(ins[name], lay.slots + 1, columns, offsets[:, entry:entry + 1]))
        gathered.append(tile)
    e.free(offsets)
    return present, gathered


def _geometry(e, lay, target, other, present, square):
    """Per list slot: ``delta = x_i - x_j`` (three ``(128, K)`` tiles), the squared distance, the listed mask
    (an active fluid particle and an active neighbour), and the masks of fluid and boundary neighbours closer
    than the support. ``target`` is the particle's ``slot_table`` row, ``other`` the gathered rows."""
    width = lay.neighbors
    deltas = []
    squared = e.tile((_B, width))
    term = e.tile((_B, width))
    for axis in range(3):
        delta = e.tile((_B, width))
        e.ts(delta, other[:, :, axis], nl.multiply, -1., nl.add, target[:, axis:axis + 1])
        if axis == 0:
            e.tt(squared, delta, delta, nl.multiply)
        else:
            e.tt(term, delta, delta, nl.multiply)
            e.tt(squared, squared, term, nl.add)
        deltas.append(delta)
    owner = e.tile((_B, 1))
    e.ts(owner, target[:, static.column('boundary'):static.column('boundary') + 1], nl.multiply, -1., nl.add, 1.)
    e.tt(owner, owner, target[:, static.column('active'):static.column('active') + 1], nl.multiply)
    listed = e.tile((_B, width))
    e.ts(listed, present, nl.multiply, owner)
    e.tt(listed, listed, other[:, :, static.column('active')], nl.multiply)
    e.ts(term, squared, nl.less, square)
    e.tt(listed, listed, term, nl.multiply)
    boundary = e.tile((_B, width))
    e.tt(boundary, listed, other[:, :, static.column('boundary')], nl.multiply)
    fluid = e.tile((_B, width))
    e.tt(fluid, listed, boundary, nl.subtract)
    e.free(term, listed)
    return deltas, squared, owner, fluid, boundary


def _base(e, squared, square, width):
    """``1 - squared / h2``."""
    base = e.tile((_B, width))
    e.div(base, squared, square)
    e.ts(base, base, nl.multiply, -1., nl.add, 1.)
    return base


def _eos(e, dst, density, target, mask):
    """``dst = (density - rest) * stiffness`` where ``mask``, else 0 (``sph_pressure``)."""
    value = e.tile((_B, 1))
    e.tt(value, density, target[:, static.column('rest'):static.column('rest') + 1], nl.subtract)
    e.tt(value, value, target[:, static.column('stiffness'):static.column('stiffness') + 1], nl.multiply)
    e.fill(dst, 0.)
    e.select(dst, value, mask)
    e.free(value)


def _density(e, lay, ins, outs):
    rows, width, columns = lay.rows, lay.neighbors, len(static.TABLE)
    support = _scalar(e, ins['support'])
    _, square, scale = _kernel_constants(e, support)
    lanes = e.tile((_B, 1))
    e.const(lanes, _lanes())
    block = _counter(e)
    zero = e.tile((_B, len(static.FLUID)))
    e.fill(zero, 0.)
    e.dma(outs['fluid_table'][0, lay.slots:lay.slots + 1, :], zero[0:1, :])
    e.free(zero)

    def body(index):
        own = e.tile((_B, 1))
        e.ts(own, block, nl.multiply, float(_B))
        e.tt(own, own, lanes, nl.add)
        here = _cast(e, own, (_B, 1))
        e.free(own)
        target = e.tile((_B, columns))
        e.dma(target, _gather(ins['slot_table'], lay.slots + 1, columns, here))
        present, (other,) = _neighbors(e, lay, ins, index, (('slot_table', columns),))
        deltas, squared, owner, fluid, boundary = _geometry(e, lay, target, other, present, square)
        e.free(*deltas, present)
        base = _base(e, squared, square, width)
        weight = e.tile((_B, width))
        e.tt(weight, base, base, nl.multiply)
        e.tt(weight, weight, base, nl.multiply)
        e.ts(weight, weight, nl.multiply, scale)
        e.tt(weight, weight, other[:, :, static.column('mass')], nl.multiply)
        terms = e.tile((_B, width, 2))
        e.fill(terms, 0.)
        e.select(terms[:, :, 0], weight, fluid)
        e.select(terms[:, :, 1], weight, boundary)
        e.free(weight, base, squared)
        sums = e.tile((_B, 2))
        e.fill(sums, 0.)
        mass = target[:, static.column('mass'):static.column('mass') + 1]
        self_term = e.tile((_B, 1))
        e.tt(self_term, scale, mass, nl.multiply)
        e.select(sums[:, 0:1], self_term, owner)
        e.free(self_term)
        for entry in range(width):
            e.tt(sums, sums, terms[:, entry, :], nl.add)
        e.free(terms)

        row = e.tile((_B, len(static.FLUID)))
        density = row[:, 0:1]
        e.copy(density, sums[:, 0:1])
        _eos(e, row[:, 1:2], density, target, owner)
        increment = e.tile((_B, 1))
        if lay.dims.nboundary:
            e.copy(increment, sums[:, 1:2])
            e.fill(row[:, 2:3], 0.)
            e.select(row[:, 2:3], density, owner)
            e.tt(row[:, 2:3], row[:, 2:3], increment, nl.add)
            _eos(e, row[:, 3:4], row[:, 2:3], target, owner)
        else:
            e.fill(increment, 0.)
            e.fill(row[:, 2:4], 0.)
        degree = e.tile((_B, 1))
        e.reduce(degree, fluid, nl.add, axis=(1,))
        for name, tile in (('density', row[:, 0:1]), ('pressure', row[:, 1:2]), ('density_increment', increment),
                           ('boundary_density', row[:, 2:3]), ('boundary_pressure', row[:, 3:4])):
            e.dma(_row(e, outs[name], index), tile)
        _store(e, _row(e, outs['degree'], index), degree, (_B, 1), integer=True)
        e.dma(_gather(outs['fluid_table'], lay.slots + 1, len(static.FLUID), here), row)
        e.free(degree, increment, row, sums, owner, fluid, boundary, other, target, here)
        e.ts(block, block, nl.add, 1.)

    e.loop(rows, body)
    e.free(block, lanes, scale, square, support)


def _wall_mask(e, dst, wall_index, wall):
    """1.0 where the neighbour's wall is ``wall``; the reference clips negative wall ids to wall 0."""
    if wall == 0:
        e.ts(dst, wall_index, nl.less_equal, 0.)
    else:
        e.ts(dst, wall_index, nl.equal, float(wall))


def _cross(e, left, right, width):
    """``left x right`` for three-tile vectors, as ``np.cross``: three new ``(128, width)`` tiles."""
    out = []
    for first, second in ((1, 2), (2, 0), (0, 1)):
        value = e.tile((_B, width))
        term = e.tile((_B, width))
        e.tt(value, left[first], right[second], nl.multiply)
        e.tt(term, left[second], right[first], nl.multiply)
        e.tt(value, value, term, nl.subtract)
        e.free(term)
        out.append(value)
    return out


def _forces(e, lay, ins, outs, viscosity):
    dims = lay.dims
    rows, width, columns, fluids = lay.rows, lay.neighbors, len(static.TABLE), len(static.FLUID)
    walls = dims.nwall if dims.nboundary else 0
    support = _scalar(e, ins['support'])
    _, square, scale = _kernel_constants(e, support)
    slope = e.tile((_B, 1))
    e.ts(slope, scale, nl.multiply, -6.)
    e.div(slope, slope, square)
    sixth = e.tile((_B, 1))
    e.tt(sixth, square, square, nl.multiply)
    e.tt(sixth, sixth, square, nl.multiply)
    laplacian = e.tile((_B, 1))
    e.fill(laplacian, _LAPLACIAN)
    e.div(laplacian, laplacian, sixth)
    e.free(sixth)
    dt = _scalar(e, ins['dt'])
    stepping = e.tile((_B, 1))
    e.ts(stepping, dt, nl.not_equal, 0.)
    if walls:
        wall_fields = [_load(e, ins[name][:, 0, 0, :], (_B, 3 * walls))
                       for name in ('wall_center', 'wall_vel', 'wall_omega')]
        reactions = e.tile((_B, 6 * walls))
        e.fill(reactions, 0.)
    lanes = e.tile((_B, 1))
    e.const(lanes, _lanes())
    block = _counter(e)
    mu = float(np.float32(viscosity))

    def column(table, name):
        index = static.column(name)
        return table[:, index:index + 1]

    def body(index):
        own = e.tile((_B, 1))
        e.ts(own, block, nl.multiply, float(_B))
        e.tt(own, own, lanes, nl.add)
        here = _cast(e, own, (_B, 1))
        e.free(own)
        target = e.tile((_B, columns))
        e.dma(target, _gather(ins['slot_table'], lay.slots + 1, columns, here))
        mine = e.tile((_B, fluids))
        e.dma(mine, _gather(ins['fluid_table'], lay.slots + 1, fluids, here))
        e.free(here)
        present, (other, theirs) = _neighbors(e, lay, ins, index, (('slot_table', columns),
                                                                   ('fluid_table', fluids)))
        deltas, squared, owner, fluid, boundary = _geometry(e, lay, target, other, present, square)
        e.free(present)
        base = _base(e, squared, square, width)
        distance = e.tile((_B, width))
        e.sqrt(distance, squared)
        scratch, flag = e.tile((_B, width)), e.tile((_B, width))
        mass_i, mass_j = column(target, 'mass'), other[:, :, static.column('mass')]
        rho_i, press_i = mine[:, 0:1], mine[:, 1:2]
        rho_j, press_j = theirs[:, :, 0], theirs[:, :, 1]
        terms = e.tile((_B, width, 12))
        e.fill(terms, 0.)

        # Per particle: the density checks of sph_viscosity (``dense``) and sph_pair_pressure_force (``ok``, which
        # also needs a positive finite square), the pressure term p / rho**2 and the volume m / rho.
        target_dense, target_ok = e.tile((_B, 1)), e.tile((_B, 1))
        target_term, target_volume = e.tile((_B, 1)), e.tile((_B, 1))
        other_dense, other_ok = e.tile((_B, width)), e.tile((_B, width))
        other_term, other_volume = e.tile((_B, width)), e.tile((_B, width))
        for dense, ok, term, volume, rho, press, mass, size in (
                (target_dense, target_ok, target_term, target_volume, rho_i, press_i, mass_i, 1),
                (other_dense, other_ok, other_term, other_volume, rho_j, press_j, mass_j, width)):
            check = e.tile((_B, size))
            e.ts(dense, rho, nl.greater, 0.)
            e.finite(check, rho)
            e.tt(dense, dense, check, nl.multiply)
            squared_rho = e.tile((_B, size))
            e.tt(squared_rho, rho, rho, nl.multiply)
            e.ts(check, squared_rho, nl.greater, 0.)
            e.tt(ok, dense, check, nl.multiply)
            e.finite(check, squared_rho)
            e.tt(ok, ok, check, nl.multiply)
            safe = e.tile((_B, size))
            e.fill(safe, 1.)
            e.select(safe, squared_rho, ok)
            e.div(term, press, safe)
            e.fill(safe, 1.)
            e.select(safe, rho, dense)
            e.div(volume, mass, safe)
            e.free(safe, squared_rho, check)

        # Fluid pressure (sph_pair_pressure_force): -m_i m_j (p_i/rho_i**2 + p_j/rho_j**2) grad W.
        pull = e.tile((_B, 1))
        e.ts(pull, mass_i, nl.multiply, -1.)
        strength = e.tile((_B, width))
        e.ts(strength, mass_j, nl.multiply, pull)
        good = e.tile((_B, width))
        e.ts(good, other_ok, nl.multiply, target_ok)
        e.tt(good, good, fluid, nl.multiply)
        e.tt(scratch, base, base, nl.multiply)
        e.ts(scratch, scratch, nl.multiply, slope)
        gradient = []
        steep = e.tile((_B, width))
        e.fill(steep, 0.)
        for axis in range(3):
            value = e.tile((_B, width))
            e.tt(value, scratch, deltas[axis], nl.multiply)
            e.ts(flag, value, nl.not_equal, 0.)
            e.tt(steep, steep, flag, nl.maximum)
            gradient.append(value)
        e.tt(good, good, steep, nl.multiply)
        e.free(steep)
        e.ts(flag, other_term, nl.add, target_term)
        e.tt(flag, strength, flag, nl.multiply)
        for axis in range(3):
            e.tt(scratch, flag, gradient[axis], nl.multiply)
            e.select(terms[:, :, axis], scratch, good)
        e.free(good, *gradient)

        # Fluid viscosity (sph_viscosity): mu V_i V_j 45/(pi h**6) (h - r) (v_j - v_i).
        usable_i = e.tile((_B, 1))
        e.copy(usable_i, target_dense)
        usable_j = e.tile((_B, width))
        e.copy(usable_j, other_dense)
        speed_i = e.tile((_B, 3))
        e.finite(speed_i, target[:, 3:6])
        check = e.tile((_B, 1))
        e.reduce(check, speed_i, nl.minimum, axis=(1,))
        e.tt(usable_i, usable_i, check, nl.multiply)
        e.free(check, speed_i)
        for axis in range(3):
            e.finite(flag, other[:, :, 3 + axis])
            e.tt(usable_j, usable_j, flag, nl.multiply)
        e.ts(flag, distance, nl.less, support)
        e.tt(usable_j, usable_j, flag, nl.multiply)
        e.tt(usable_j, usable_j, fluid, nl.multiply)
        e.ts(usable_j, usable_j, nl.multiply, usable_i)
        reach = e.tile((_B, width))
        e.ts(reach, distance, nl.multiply, -1., nl.add, support)
        e.ts(reach, reach, nl.multiply, laplacian)
        e.ts(scratch, other_volume, nl.multiply, target_volume)
        e.ts(scratch, scratch, nl.multiply, mu)
        e.tt(scratch, scratch, reach, nl.multiply)
        for axis in range(3):
            e.ts(flag, other[:, :, 3 + axis], nl.subtract, target[:, 3 + axis:4 + axis])
            e.tt(flag, scratch, flag, nl.multiply)
            e.select(terms[:, :, 3 + axis], flag, usable_j)
        e.free(usable_i, usable_j)

        if dims.nboundary:
            # Boundary pairs (sph_boundary) with the total density and its pressure.
            rho_b, press_b = mine[:, 2:3], mine[:, 3:4]
            bound_ok = e.tile((_B, 1))
            e.ts(bound_ok, rho_b, nl.greater, 0.)
            check = e.tile((_B, 1))
            e.finite(check, rho_b)
            e.tt(bound_ok, bound_ok, check, nl.multiply)
            safe = e.tile((_B, 1))
            e.fill(safe, 1.)
            e.select(safe, rho_b, bound_ok)
            push = e.tile((_B, 1))
            e.ts(push, press_b, nl.multiply, 2.)
            e.tt(check, safe, safe, nl.multiply)
            e.div(push, push, check)
            volume_b = e.tile((_B, 1))
            e.div(volume_b, mass_i, safe)
            mask = e.tile((_B, width))
            e.ts(mask, boundary, nl.multiply, bound_ok)
            e.ts(scratch, base, nl.multiply, slope)
            e.tt(scratch, scratch, base, nl.multiply)
            e.ts(flag, strength, nl.multiply, push)
            normal = []
            for axis in range(3):
                value = e.tile((_B, width))
                e.tt(value, scratch, deltas[axis], nl.multiply)
                e.tt(value, flag, value, nl.multiply)
                term = e.tile((_B, width))
                e.fill(term, 0.)
                e.select(term, value, mask)
                e.free(value)
                normal.append(term)
            arms = [e.tile((_B, width)) for _ in range(3)]
            point = [e.tile((_B, width)) for _ in range(3)]
            for tile in arms + point:
                e.fill(tile, 0.)
            wall_index = other[:, :, static.column('wall')]
            for wall in range(walls):
                _wall_mask(e, flag, wall_index, wall)
                arm = []
                for axis in range(3):
                    value = e.tile((_B, width))
                    center = wall_fields[0][:, 3 * wall + axis:3 * wall + axis + 1]
                    e.ts(value, other[:, :, axis], nl.subtract, center)
                    arm.append(value)
                omega = [e.tile((_B, width)) for _ in range(3)]
                for axis in range(3):
                    e.fill(omega[axis], 0.)
                    e.ts(omega[axis], omega[axis], nl.add, wall_fields[2][:, 3 * wall + axis:3 * wall + axis + 1])
                spin = _cross(e, omega, arm, width)
                for axis in range(3):
                    e.ts(spin[axis], spin[axis], nl.add, wall_fields[1][:, 3 * wall + axis:3 * wall + axis + 1])
                    e.select(point[axis], spin[axis], flag)
                    e.select(arms[axis], arm[axis], flag)
                e.free(*spin, *omega, *arm)
            e.div(flag, mass_j, safe)
            e.ts(flag, flag, nl.multiply, volume_b)
            e.ts(flag, flag, nl.multiply, mu)
            e.tt(flag, flag, reach, nl.multiply)
            viscous = []
            for axis in range(3):
                value = e.tile((_B, width))
                e.ts(value, point[axis], nl.subtract, target[:, 3 + axis:4 + axis])
                e.tt(value, flag, value, nl.multiply)
                term = e.tile((_B, width))
                e.fill(term, 0.)
                e.select(term, value, mask)
                e.free(value)
                viscous.append(term)
            for axis in range(3):
                e.copy(terms[:, :, 6 + axis], normal[axis])
                e.copy(terms[:, :, 9 + axis], viscous[axis])
            if walls:
                opposite = []
                for axis in range(3):
                    value = e.tile((_B, width))
                    e.tt(value, normal[axis], viscous[axis], nl.add)
                    e.ts(value, value, nl.multiply, -1.)
                    opposite.append(value)
                twist = _cross(e, arms, opposite, width)
                part = e.tile((_B, 1))
                for wall in range(walls):
                    _wall_mask(e, flag, wall_index, wall)
                    e.tt(flag, flag, mask, nl.multiply)
                    for axis, value in enumerate(opposite + twist):
                        e.tt(scratch, value, flag, nl.multiply)
                        e.reduce(part, scratch, nl.add, axis=(1,))
                        slot = (axis // 3) * 3 * walls + 3 * wall + axis % 3
                        e.tt(reactions[:, slot:slot + 1], reactions[:, slot:slot + 1], part, nl.add)
                e.free(part, *twist, *opposite)
            e.free(*viscous, *normal, *point, *arms, mask, volume_b, push, safe, check, bound_ok)
        e.free(reach, pull, strength, target_dense, target_ok, target_term, target_volume, other_dense, other_ok,
               other_term, other_volume)

        sums = e.tile((_B, 12))
        e.fill(sums, 0.)
        for entry in range(width):
            e.tt(sums, sums, terms[:, entry, :], nl.add)
        e.free(terms, scratch, flag, distance, base, squared, *deltas, fluid, boundary, other, theirs, mine)

        # evaluate: totals and the semi-implicit Euler step of sph_particle_step.
        force = e.tile((_B, 3))
        e.tt(force, sums[:, 0:3], sums[:, 3:6], nl.add)
        applied = _load(e, _row(e, ins['external_force'], index), (_B, 3))
        if dims.nboundary:
            e.tt(applied, applied, sums[:, 6:9], nl.add)
            e.tt(applied, applied, sums[:, 9:12], nl.add)
        total = e.tile((_B, 3))
        e.fill(total, 0.)
        owner3 = e.tile((_B, 3))
        e.fill(owner3, 0.)
        e.ts(owner3, owner3, nl.add, owner)
        e.select(total, applied, owner3)
        e.tt(total, force, total, nl.add)
        e.free(applied)
        valid = column(target, 'valid')
        still = e.tile((_B, 1))
        e.ts(still, column(target, 'boundary'), nl.multiply, -1., nl.add, 1.)
        e.tt(still, still, valid, nl.multiply)
        finite = e.tile((_B, 3))
        e.finite(finite, target[:, 0:3])
        moving = e.tile((_B, 1))
        e.reduce(moving, finite, nl.minimum, axis=(1,))
        e.tt(moving, moving, still, nl.multiply)
        bad = e.tile((_B, 1))
        e.finite(bad, mass_i)
        positive = e.tile((_B, 1))
        e.ts(positive, mass_i, nl.greater, 0.)
        e.tt(bad, bad, positive, nl.multiply)
        e.ts(bad, bad, nl.multiply, -1., nl.add, 1.)
        e.tt(positive, moving, bad, nl.multiply)
        e.tt(bad, still, bad, nl.multiply)
        e.tt(moving, moving, positive, nl.subtract)
        e.tt(moving, moving, stepping, nl.multiply)
        e.ts(owner3, owner3, nl.multiply, 0., nl.add, moving)
        speed = e.tile((_B, 3))
        e.div(speed, total, mass_i)
        e.ts(speed, speed, nl.add, 0.)
        e.ts(speed, speed, nl.multiply, dt)
        e.tt(speed, target[:, 3:6], speed, nl.add)
        place = e.tile((_B, 3))
        e.ts(place, speed, nl.multiply, dt)
        e.tt(place, target[:, 0:3], place, nl.add)
        new_pos, new_vel = e.tile((_B, 3)), e.tile((_B, 3))
        e.copy(new_pos, target[:, 0:3])
        e.copy(new_vel, target[:, 3:6])
        e.select(new_pos, place, owner3)
        e.select(new_vel, speed, owner3)
        for name, tile in (('pos', new_pos), ('vel', new_vel), ('pressure_force', sums[:, 0:3]),
                           ('viscous_force', sums[:, 3:6]), ('force', force), ('total_force', total),
                           ('boundary_pressure_force', sums[:, 6:9]), ('boundary_viscous_force', sums[:, 9:12])):
            e.dma(_row(e, outs[name], index), tile)
        _store(e, _row(e, outs['bad_mass'], index), bad, (_B, 1), integer=True)
        e.free(new_pos, new_vel, place, speed, positive, bad, moving, finite, still, owner3, total, force, sums,
               owner, target)
        e.ts(block, block, nl.add, 1.)

    e.loop(rows, body)
    e.free(block, lanes, stepping, dt, laplacian, slope, scale, square, support)
    if walls:
        ones = e.tile((_B, _B))
        e.const(ones, _ones())
        result = e.tile((_B, 6 * walls))
        # One matmul per PSUM bank: its moving tile and result are at most PSUM_BANK_FLOATS wide.
        for first in range(0, 6 * walls, _exchange.PSUM_BANK_FLOATS):
            size = min(_exchange.PSUM_BANK_FLOATS, 6 * walls - first)
            summed = e.psum((_B, size))
            e.matmul(summed, ones, reactions[:, first:first + size])
            e.copy(result[:, first:first + size], summed)
        e.dma(outs['reaction'][:, 0, 0, :], result[:, 0:3 * walls])
        e.dma(outs['torque'][:, 0, 0, :], result[:, 3 * walls:6 * walls])
        e.free(result, ones, reactions, *wall_fields)


# Ports and kernels


@dataclass(frozen=True)
class _Port:
    name: str
    tile: str
    shape: tuple
    integer: bool = False
    fill: float | None = None


def _ports(lay, stage):
    """``(inputs, outputs)``: the ports of ``stage``, each a ``_Port`` with its physical shape of one launch."""
    dims, rows = lay.dims, lay.rows
    walls = dims.nwall if dims.nboundary else 0

    def wide(name, width=1, integer=False, fill=None):
        return _Port(name, 'wide', (_B, 1, rows, width), integer, fill)

    def replicated(name, width=1, integer=False):
        return _Port(name, 'replicated', (_B, 1, 1, width), integer)

    def compact(name):
        tail, dtype = static.scratch_shapes(lay)[name]
        return _Port(name, 'compact', (1, *tail), dtype != np.float32)

    state = (wide('pos', 3), wide('vel', 3), wide('mass'), wide('material_params', dims.nparam),
             wide('valid', integer=True, fill=0.), wide('boundary', integer=True, fill=0.),
             wide('wall', integer=True, fill=-1.), wide('order', integer=True, fill=-1.))
    cache = (wide('cache_pos', 3), wide('cache_active', integer=True, fill=0.))
    walls_in = tuple(replicated(name, 3 * walls) for name in ('wall_center', 'wall_vel', 'wall_omega')) if walls else ()
    if stage == 'sort':
        inputs = state + (wide('key', integer=True),) + cache + tuple(
            replicated(name) for name in ('support', 'skin', 'cache_support', 'cache_skin'))
        outputs = state + (wide('key', integer=True),) + cache + (
            replicated('cache_support'), replicated('cache_skin'), replicated('rebuild', integer=True),
            compact('slot_table'), compact('key_blocks'), compact('cache_blocks'))
    elif stage == 'ranges':
        inputs = (wide('key', integer=True), compact('key_blocks'))
        outputs = (_Port('start', 'wide', (_B, 1, lay.cell_rows, 1), True), compact('blocks'),
                   replicated('block_overflow', integer=True))
    elif stage == 'lists':
        inputs = (compact('blocks'), compact('cache_blocks'), cache[0], cache[1],
                  wide('boundary', integer=True, fill=0.), replicated('support'), replicated('skin'),
                  replicated('block_overflow', integer=True))
        outputs = (wide('neighbor', dims.neighbors, True, float(static.NONE)), wide('count', integer=True),
                   replicated('overflow', integer=True))
    elif stage == 'density':
        inputs = (wide('neighbor', dims.neighbors, True, float(static.NONE)), compact('slot_table'),
                  replicated('support'))
        outputs = tuple(wide(name) for name in ('density', 'pressure', 'density_increment', 'boundary_density',
                                                'boundary_pressure')) + (wide('degree', integer=True),
                                                                         compact('fluid_table'))
    elif stage == 'forces':
        inputs = (wide('neighbor', dims.neighbors, True, float(static.NONE)), compact('slot_table'),
                  compact('fluid_table'), wide('external_force', 3), replicated('dt'), replicated('support'))
        inputs += walls_in
        outputs = tuple(wide(name, 3) for name in ('pos', 'vel', 'pressure_force', 'viscous_force', 'force',
                                                   'total_force', 'boundary_pressure_force',
                                                   'boundary_viscous_force'))
        outputs += (wide('bad_mass', integer=True),)
        outputs += tuple(replicated(name, 3 * walls) for name in ('reaction', 'torque')) if walls else ()
    else:
        raise ValueError(f'unknown wide SPH stage {stage!r}; the stages are {STAGES}')
    if len(inputs) > _ARGS:
        raise ValueError(f'{stage}: {len(inputs)} ports, above {_ARGS}')
    return inputs, outputs


def _body(stage, viscosity):
    if stage == 'forces':
        return lambda e, lay, ins, outs: _forces(e, lay, ins, outs, viscosity)
    return {'sort': _sort, 'ranges': _ranges, 'lists': _lists, 'density': _density}[stage]


def build(dims, stage, viscosity=0., sources=None):
    """The wide kernel of ``stage`` (one of ``STAGES``) for a ``SortedDimensions`` ``dims``.

    ``viscosity`` (Pa s) is the model constant of the force stage; ``sources`` the candidate blocks per target
    block (``static.layout``). The kernel has ``partitions=128``, ``port_tiles`` for every port and ``port_fills``
    for the validity and index ports; ``sbuf_estimate`` and ``live_peak`` are the declared live bytes of the
    stage body and ``instructions`` its counts per launch. Raises ``CapacityError`` when the body does not fit one
    partition, ValueError for an unknown stage, ``pair_outputs`` or a negative viscosity.
    """
    if dims.pair_outputs:
        raise ValueError('the wide SPH kernels do not write the per-list-slot pair outputs (pair_outputs)')
    if not np.isfinite(viscosity) or viscosity < 0:
        raise ValueError(f'viscosity must be finite and non-negative, got {viscosity!r}')
    lay = static.layout(dims, sources)
    inputs, outputs = _ports(lay, stage)
    body = _body(stage, viscosity)
    counting = _Emit(False)
    body(counting, lay, {port.name: _Fake(port.shape) for port in inputs},
         {port.name: _Fake(port.shape) for port in outputs})
    out_specs = tuple((port.shape, nl.int32 if port.integer else nl.float32) for port in outputs)
    in_names = tuple(port.name for port in inputs)
    out_names = tuple(port.name for port in outputs)

    @nki.jit
    def kernel(arg0=None, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None,
               arg8=None, arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None,
               arg16=None, arg17=None, arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None):
        sources_ = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13,
                    arg14, arg15, arg16, arg17, arg18, arg19, arg20, arg21, arg22, arg23)
        results = [nl.ndarray(shape, dtype, buffer=nl.shared_hbm) for shape, dtype in out_specs]
        with nl.no_reorder():
            body(_Emit(True), lay, dict(zip(in_names, sources_, strict=False)),
                 dict(zip(out_names, results, strict=True)))
        return tuple(results)

    result = _conv.Kernel(SEGMENTS[STAGES.index(stage)], in_names, out_names, 1, counting.instructions,
                          counting.peak, kernel, tuple(port.shape for port in inputs),
                          tuple(np.int32 if port.integer else np.float32 for port in inputs), in_names, out_names,
                          partitions=_B, port_tiles={port.name: port.tile for port in inputs + outputs},
                          port_fills={port.name: port.fill for port in inputs + outputs if port.fill is not None})
    result.live_peak = counting.peak
    result.layout = lay
    return result
