"""Matrix-engine exchange ops: gather and scatter between item sets that lie across partitions.

When one environment spreads over ``P`` partitions (``P = 128``: one environment per core), its element corners
and mesh nodes, or its particles and grid nodes, sit on different partitions, and no Vector instruction can move
a value from one partition to another. The matrix engine can: ``nc_matmul`` contracts over partitions. These ops
turn each gather and scatter into 0/1 one-hot matrices built on the device from an index tile, multiplied on the
matrix engine with PSUM accumulation, as ``hessian_matrix_engine`` and the face gather of ``pathtrace_wavefront``
do for their own layouts.

Layout, slots and schedules are those of ``static``: a tile ``(128, G, rows, width)`` is ``rows`` blocks of 128
partitions, and the item with slot ``s`` sits at partition ``s % 128``, row ``s // 128``: the ``"wide"`` layout of
``layout.Placement`` with ``P`` partitions per environment. Index tiles are float32 ``(rows, 1)`` tiles (or one
column of a wider tile) holding local target slots (``static.index_table``), ``NONE`` for none; the ops add the
item's environment base ``e*P`` on the device, so an index field is the same in every launch position and the
padding copies of environment 0 stay in their own partitions. ``partitions`` of each op defaults to the context's
(``conv.Context(G, partitions=P)``); ``P = 128`` adds nothing and costs nothing. Groups are independent: the ops run
the same schedule in every group.

Emitters (each appends one op to ``cx.ops`` and counts its instructions; lower the context with
``execute_ops``, which hands every other op to ``lower``):

- ``emit_onehot(cx, index, block, partitions)``: ``(rows, 128)``, 1.0 where an item's slot is ``128 * block + j``.
- ``emit_gather(cx, dst, nodes, index, schedule, partitions)``: ``dst[item] = nodes[index[item]]``. Per item
  block ``t`` and source block ``s`` of ``schedule[t]``: one-hot ``B[c, n]`` (items on partitions) by one Vector
  instruction from an iota row, ``nc_transpose`` to ``A[n, c]`` in PSUM, a PSUM copy to SBUF, and ``nc_matmul`` with
  stationary ``A`` and moving ``nodes`` block ``s``, accumulating over ``schedule[t]``. Then one PSUM copy to
  ``dst`` row ``t``, or a memset to 0 when ``schedule[t]`` is empty.
- ``emit_scatter(cx, dst, terms, schedule, add, partitions)``: ``dst[node] (+)= sum of the items whose slot is
  node``. Per node block ``t``, term and item block ``s`` of ``schedule[t]``: one-hot ``B[c, n]`` against block
  ``t`` and ``nc_matmul`` with stationary ``B`` and moving items block ``s``; no transpose. Then one PSUM copy (or
  add) into ``dst`` row ``t``.
- ``emit_clean(cx, values)``: ``(clean, bad)``, non-finite entries set to 0 and a per-item flag of them.
- ``emit_partition_or(cx, flag, partitions)``: ``(1, 1)``, the OR of the flags over the rows and over the
  ``partitions`` partitions of each environment, on every partition of that environment: one ``nc_matmul``
  against a block-diagonal 0/1 matrix per group.

Why ``emit_clean`` exists: a 0/1 matmul multiplies every source value by 0 or 1, and ``0 * inf`` and
``0 * NaN`` are NaN, so one non-finite value poisons every output of its block. A block holds ``128 / P``
environments, so with ``P < 128`` one diverged environment would poison the others of its block. Whenever more
than one environment shares a block (``P < 128``), or the source can hold a non-finite value at all, run
``emit_clean`` on the source of every exchange (``nodes`` of a gather, the term ``items`` of a scatter) and carry
``bad`` beside the values; combine it with ``emit_partition_or`` (or a scatter of the flag) where the step decides
what a bad environment does. Only ``P = 128`` with a source known finite may skip it.

Limits:

- ``width`` of a gather or scatter is at most ``PSUM_BANK_FLOATS`` (512, one PSUM bank); split wider tiles by
  columns (``Tile.cols``), which changes no number.
- At most two PSUM tiles are live at once (the transposed one-hot and the result of the gather); each is read
  before the next of its kind is made.
- ``dst`` must not share a slot with the tiles it reads.
- Index values must be exact integers (slots below 2**24). An index outside the source or target tile, or in a
  block the schedule leaves out, contributes nothing.
- Padding items of an index tile must hold ``NONE``. A wide port pads with copies of the environment's first
  element unless its fill is set, and a scatter would then add the padding items into that element's target: give
  every wide index field ``FieldSpec.tile_fill=NONE`` and the kernel ``port_fills`` ``NONE`` for its port
  (launches refuse a port fill that differs from the field's). ``check_index_ports`` refuses a kernel that does
  not. No kernel may write an index field, since a written field's padding is whatever the kernel left there.
- ``nc_transpose`` needs the shared fp32 identity, ``IDENTITY_BYTES`` per partition, which is not a ``Context``
  tile; ``sbuf_bound`` adds it.

Precision: the one-hot transpose is bit-accurate from NeuronCore-v3 on (trn2). A gather has one non-zero product
per output and is exact. A scatter sums in the matrix engine's order inside one matmul and in schedule order
across matmuls; ``reference`` models the same accumulation and is exact up to two products per output per
matmul. Whether fp32 matmuls with 0/1 operands are bit-exact on the chip is a chip question (see the design
note, section 5.2).
"""

import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.exchange_ops import static

OPS = ('xo_onehot', 'xo_gather', 'xo_scatter', 'xo_clean', 'xo_or')
# The ops that issue nc_transpose, which lowers to a matmul against a shared fp32 identity.
TRANSPOSE_OPS = ('xo_gather',)
PSUM_BANK_FLOATS = static.PSUM_BANK_FLOATS
# The fp32 identity that nc_transpose lowers to, per partition.
IDENTITY_BYTES = static.BLOCK * 4

_BLOCK = static.BLOCK


def _float(cx, tile, name):
    if not isinstance(tile, _conv.Tile):
        raise TypeError(f'{name} must be a conv.Tile')
    if cx.dtypes[tile.slot] != nl.float32:
        raise ValueError(f'{name} must be a float32 tile')
    return tile


def _index(cx, index, rows=None, name='index'):
    _float(cx, index, name)
    if index.shape[1] != 1:
        raise ValueError(f'{name} must be one column, got shape {index.shape}')
    if rows is not None and index.shape[0] != rows:
        raise ValueError(f'{name} has {index.shape[0]} rows, expected {rows}')
    return index


def _width(tile, name):
    if tile.shape[1] > PSUM_BANK_FLOATS:
        raise ValueError(f'{name} has width {tile.shape[1]}, above {PSUM_BANK_FLOATS}: split it by columns')
    return tile.shape[1]


def _iota(cx):
    """A scratch ``(1, 128)`` row holding ``0 .. 127`` in every partition and group, filled by the op itself."""
    return cx.temp(1, _BLOCK)


def _partitions(cx, partitions):
    """``partitions``, or the context's (1 when it has none); it must divide 128."""
    if partitions is None:
        partitions = getattr(cx, 'partitions', 1)
    return static.check_partitions(partitions)


def _shift(cx, partitions):
    """``None`` with P = 128 (every base is 0); else a scratch ``(1, 1)`` tile for the base column and P.

    The caller releases the tile (``_release_shift``) once the op is recorded. Cost: one DMA of the base column.
    """
    if partitions == _BLOCK:
        return None
    cx.instructions['DMA'] += 1
    return cx.temp(1, 1), partitions


def _shift_ref(shift):
    return None if shift is None else (shift[0].slot, shift[1])


def _release_shift(cx, shift):
    if shift is not None:
        cx.release(shift[0])


def check_index_ports(kernel, ports):
    """Refuse ``kernel`` unless every index port of ``ports`` pads with ``NONE`` when it is a wide port.

    With P > 1 an index port (a field of local slots that a gather or scatter reads) must be ``"wide"`` with the
    fill ``static.NONE``, so that padding items have no target; a ``"replicated"`` or ``"compact"`` index port is
    refused too, since its rows are not items. With P = 1 there is no padding and nothing is checked. Returns
    ``kernel``.
    """
    for port in ports:
        item = kernel.placement(port)
        if item.partitions > 1 and (item.tile != 'wide' or item.fill != static.NONE):
            raise ValueError(f'{kernel.segment}: index port {port} must be a "wide" port with fill {static.NONE}, '
                             f'got {item.tile!r} with fill {item.fill}')
    return kernel


def emit_onehot(cx, index, block, partitions=None) -> _conv.Tile:
    """Return a new ``(rows, 128)`` tile: 1.0 where the slot ``index`` row ``r`` reaches is ``128 * block + j``.

    ``index`` is a float32 ``(rows, 1)`` tile of local slots (borrowed); the slot reached adds the item's
    environment base. ``block`` is the target block (an int >= 0). ``partitions``: see the module doc.
    One GpSimd iota and one Vector compare; with P < 128 also one DMA and one Vector subtract per row and group.
    The caller owns and releases the result.
    """
    _index(cx, index)
    if type(block) is not int or block < 0:
        raise ValueError(f'block must be a non-negative int, got {block!r}')
    partitions = _partitions(cx, partitions)
    out = cx.temp(index.shape[0], _BLOCK)
    shift = _shift(cx, partitions)
    cx.ops.append(('xo_onehot', out.ref(), index.ref(), (block, _shift_ref(shift))))
    cx.instructions['GpSimd'] += 1
    cx.instructions['Vector'] += 1 + (0 if shift is None else cx.G * index.shape[0])
    _release_shift(cx, shift)
    return out


def emit_gather(cx, dst, nodes, index, schedule=None, partitions=None) -> _conv.Tile:
    """Write ``dst[item] = nodes[index[item]]`` for every item, borrowing all three tiles; return ``dst``.

    dst       writable float32 ``(rows, width)``: the item side (corners, particles), one row per item block.
    nodes     float32 ``(source_rows, width)``: the source side (nodes, grid), not sharing ``dst``'s slot.
    index     float32 ``(rows, 1)``: the local source slot each item reads, ``NONE`` for none (reads 0).
    schedule  per item block, the source blocks to visit in order (``static.gather_schedule``); default all.
    partitions  partitions per environment, default the context's (see the module doc).

    Every row of ``dst`` is written. Instructions per group: per (item block, source block) pair one Vector
    one-hot, one transpose, one Vector PSUM copy and one matmul; per item block one Vector copy or memset; plus
    one GpSimd iota for the op. With P < 128 also one DMA for the op and one Vector subtract per group.
    """
    _float(cx, dst, 'dst')
    _float(cx, nodes, 'nodes')
    rows, width = dst.shape
    _index(cx, index, rows)
    _width(dst, 'dst')
    if nodes.shape[1] != width:
        raise ValueError(f'nodes has width {nodes.shape[1]}, dst {width}')
    if dst.slot in (nodes.slot, index.slot):
        raise ValueError('dst must not share a slot with nodes or index')
    schedule = static.check_schedule(schedule, rows, nodes.shape[0])
    partitions = _partitions(cx, partitions)
    pairs = sum(len(entry) for entry in schedule)
    iota = _iota(cx)
    hot = cx.temp(1, _BLOCK)
    stationary = cx.temp(1, _BLOCK)
    shift = _shift(cx, partitions)
    cx.ops.append(('xo_gather', dst.ref(), (nodes.ref(), index.ref(), iota.slot, hot.slot, stationary.slot,
                                            _shift_ref(shift)), schedule))
    cx.instructions['GpSimd'] += 1
    cx.instructions['Tensor'] += cx.G * 2 * pairs
    cx.instructions['Vector'] += cx.G * (2 * pairs + rows + (shift is not None))
    _release_shift(cx, shift)
    for tile in (stationary, hot, iota):
        cx.release(tile)
    return dst


def emit_scatter(cx, dst, terms, schedule=None, add=False, partitions=None) -> _conv.Tile:
    """Write (or add) into ``dst[node]`` the sum of the items whose slot is ``node``; return ``dst``.

    dst       writable float32 ``(rows, width)``: the target side (nodes, grid), one row per target block.
    terms     sequence of ``(items, index)``: float32 ``(item_rows, width)`` values (not sharing ``dst``'s slot)
              and the float32 ``(item_rows, 1)`` local target slot of each item (``NONE`` for none); every term has
              the same ``item_rows``. FEM passes one term per corner, MPM one per stencil node.
    schedule  per target block, the item blocks to visit in order (``static.scatter_schedule``); default all.
              Each term visits the same blocks; terms accumulate one after the other.
    add       False: ``dst`` row ``t`` = the total (0 when ``schedule[t]`` is empty). True: ``dst`` row ``t`` +=
              the total (unchanged when empty).
    partitions  partitions per environment, default the context's (see the module doc).

    Instructions per group: per (target block, term, item block) one Vector one-hot and one matmul; per target
    block one Vector copy, add or memset (none for an empty block with ``add``); plus one GpSimd iota. With
    P < 128 also one DMA for the op and one Vector subtract per group.
    """
    _float(cx, dst, 'dst')
    rows, width = dst.shape
    _width(dst, 'dst')
    terms = tuple(terms)
    if not terms:
        raise ValueError('scatter needs at least one term')
    item_rows = _float(cx, terms[0][0], 'items').shape[0]
    for items, index in terms:
        _float(cx, items, 'items')
        _index(cx, index, item_rows)
        if items.shape != (item_rows, width):
            raise ValueError(f'items has shape {items.shape}, expected {(item_rows, width)}')
        if dst.slot in (items.slot, index.slot):
            raise ValueError('dst must not share a slot with the items or index of a term')
    schedule = static.check_schedule(schedule, rows, item_rows)
    partitions = _partitions(cx, partitions)
    pairs = sum(len(entry) for entry in schedule)
    filled = sum(1 for entry in schedule if entry or not add)
    iota = _iota(cx)
    hot = cx.temp(1, _BLOCK)
    shift = _shift(cx, partitions)
    cx.ops.append(('xo_scatter', dst.ref(), (tuple((items.ref(), index.ref()) for items, index in terms), iota.slot,
                                             hot.slot, _shift_ref(shift)), (schedule, bool(add))))
    cx.instructions['GpSimd'] += 1
    cx.instructions['Tensor'] += cx.G * len(terms) * pairs
    cx.instructions['Vector'] += cx.G * (len(terms) * pairs + filled + (shift is not None))
    _release_shift(cx, shift)
    for tile in (hot, iota):
        cx.release(tile)
    return dst


def emit_clean(cx, values) -> tuple:
    """Return new tiles ``(clean, bad)``: ``values`` (borrowed) with every NaN and infinity set to 0, and a
    ``(rows, 1)`` flag, 1.0 for an item with any non-finite entry. Finite entries are copied bit for bit.

    One Scalar ``is_finite``, four Vector instructions. The caller owns and releases both results.
    """
    _float(cx, values, 'values')
    clean = cx.temp(*values.shape)
    bad = cx.temp(values.shape[0], 1)
    finite = cx.temp(*values.shape)
    cx.ops.append(('xo_clean', clean.ref(), (values.ref(), finite.slot), bad.ref()))
    cx.instructions['Scalar'] += 1
    cx.instructions['Vector'] += 4
    cx.release(finite)
    return clean, bad


def emit_partition_or(cx, flag, partitions=None) -> _conv.Tile:
    """Return a new ``(1, 1)`` tile: 1.0 on every partition of an environment when any flag of it is set.

    ``flag`` is a borrowed float32 ``(rows, 1)`` tile of 0.0 / 1.0 (from ``emit_clean`` or a compare).
    ``partitions`` (divides 128) is the partition count ``P`` of one environment: partitions ``e*P .. e*P + P - 1``
    of each group are environment ``e``. None takes the context's ``partitions`` (1 when it has none). Per group
    one ``nc_matmul`` of the per-partition flag with the block-diagonal 0/1 matrix (loaded once by DMA), and one
    Vector compare that reads PSUM; plus one Vector reduction over the rows. ``partitions=1`` gives the
    per-partition OR over the rows.
    """
    _index(cx, flag, name='flag')
    if partitions is None:
        partitions = getattr(cx, 'partitions', 1)
    static.check_partitions(partitions)
    out = cx.temp(1, 1)
    rows_any = cx.temp(1, 1)
    mask = cx.temp(1, _BLOCK)
    cx.ops.append(('xo_or', out.ref(), (flag.ref(), rows_any.slot, mask.slot), partitions))
    cx.instructions['DMA'] += 1
    cx.instructions['Tensor'] += cx.G
    cx.instructions['Vector'] += 1 + cx.G
    cx.release(mask)
    cx.release(rows_any)
    return out


def sbuf_bound(cx) -> int:
    """SBUF bytes per partition of a kernel lowered from ``cx``: its live peak, plus the shared identity when the
    stream has an op of ``TRANSPOSE_OPS``. Raises ``CapacityError`` above ``CAPACITY``."""
    bound = cx.peak + (IDENTITY_BYTES if any(item[0] in TRANSPOSE_OPS for item in cx.ops) else 0)
    if bound > _conv.CAPACITY:
        raise _conv.CapacityError(f'{bound} bytes/partition, the nc_transpose identity included, exceeds '
                                  f'{_conv.CAPACITY}')
    return bound


def block_mask(partitions):
    """The ``(128, 128)`` float32 0/1 matrix of ``emit_partition_or``: 1.0 where two partitions share an
    environment of ``partitions`` partitions."""
    size = static.check_partitions(partitions)
    owner = np.arange(_BLOCK) // size
    return (owner[:, None] == owner[None, :]).astype(np.float32)


# Lowering


def _row(slots, ref, group, row):
    """The 2-D ``(128, width)`` slice of one block of a tile reference."""
    index, first, _, col, stop = ref
    return slots[index][:, group, first + row, col:stop]


def _fill_iota(slots, slot):
    tile = slots[slot]
    nisa.iota(dst=tile, pattern=[[0, tile.shape[1]], [0, 1], [1, _BLOCK]])


def _load_base(slots, shift):
    """DMA the environment base column of ``shift`` into its scratch tile (group 0); return the ``(128, 1)`` view."""
    slot, partitions = shift
    base = slots[slot][:, 0, 0, :]
    nisa.dma_copy(dst=base, src=_conv.shared_constant(static.env_base(partitions).reshape(_BLOCK, 1)))
    return base


def _lanes(slots, slot, shift):
    """Fill the iota row; with a shift subtract each partition's base, so a local slot meets ``128 * b + j``."""
    _fill_iota(slots, slot)
    if shift is None:
        return
    base = _load_base(slots, shift)
    for group in range(slots[slot].shape[1]):
        row = slots[slot][:, group, 0, :]
        nisa.tensor_scalar(dst=row, data=row, op0=nl.subtract, operand0=base, engine=nisa.vector_engine)


def _onehot(slots, hot, iota, group, index_ref, item_block, target_block):
    """``hot[c, j] = (index[c] == 128 * target_block + j)`` for the 128 items ``c`` of ``item_block``."""
    nisa.tensor_scalar(dst=slots[hot][:, group, 0, :], data=slots[iota][:, group, 0, :], op0=nl.add,
                       operand0=float(_BLOCK * target_block), op1=nl.equal,
                       operand1=_row(slots, index_ref, group, item_block), engine=nisa.vector_engine)


def _lower_onehot(slots, dest, index_ref, right):
    block, shift = right
    dst = _conv._view(slots, dest)
    index = _conv._view(slots, index_ref)
    nisa.iota(dst=dst, pattern=[[0, dst.shape[1]], [0, dst.shape[2]], [1, _BLOCK]], offset=_BLOCK * block)
    if shift is not None:
        base = _load_base(slots, shift)
        for group in range(slots[dest[0]].shape[1]):
            for row in range(dest[2] - dest[1]):
                lanes = _row(slots, dest, group, row)
                nisa.tensor_scalar(dst=lanes, data=lanes, op0=nl.subtract, operand0=base, engine=nisa.vector_engine)
    nisa.tensor_tensor(dst=dst, data1=dst, data2=index.broadcast(3, _BLOCK), op=nl.equal,
                       engine=nisa.vector_engine)


def _lower_gather(slots, dest, left, schedule):
    nodes_ref, index_ref, iota, hot, stationary, shift = left
    width = dest[4] - dest[3]
    _lanes(slots, iota, shift)
    for group in range(slots[dest[0]].shape[1]):
        for target, sources in enumerate(schedule):
            out = _row(slots, dest, group, target)
            if not sources:
                nisa.memset(dst=out, value=0., engine=nisa.vector_engine)
                continue
            result = nl.ndarray((_BLOCK, width), nl.float32, buffer=nl.psum)
            for step, source in enumerate(sources):
                _onehot(slots, hot, iota, group, index_ref, target, source)
                flipped = nl.ndarray((_BLOCK, _BLOCK), nl.float32, buffer=nl.psum)
                nisa.nc_transpose(dst=flipped, data=slots[hot][:, group, 0, :])
                nisa.tensor_copy(dst=slots[stationary][:, group, 0, :], src=flipped, engine=nisa.vector_engine)
                nisa.nc_matmul(dst=result, stationary=slots[stationary][:, group, 0, :],
                               moving=_row(slots, nodes_ref, group, source), accumulate=step > 0)
            nisa.tensor_copy(dst=out, src=result, engine=nisa.vector_engine)


def _lower_scatter(slots, dest, left, right):
    terms, iota, hot, shift = left
    schedule, add = right
    width = dest[4] - dest[3]
    _lanes(slots, iota, shift)
    for group in range(slots[dest[0]].shape[1]):
        for target, sources in enumerate(schedule):
            out = _row(slots, dest, group, target)
            if not sources:
                if not add:
                    nisa.memset(dst=out, value=0., engine=nisa.vector_engine)
                continue
            result = nl.ndarray((_BLOCK, width), nl.float32, buffer=nl.psum)
            step = 0
            for items_ref, index_ref in terms:
                for source in sources:
                    _onehot(slots, hot, iota, group, index_ref, source, target)
                    nisa.nc_matmul(dst=result, stationary=slots[hot][:, group, 0, :],
                                   moving=_row(slots, items_ref, group, source), accumulate=step > 0)
                    step += 1
            if add:
                nisa.tensor_tensor(dst=out, data1=out, data2=result, op=nl.add, engine=nisa.vector_engine)
            else:
                nisa.tensor_copy(dst=out, src=result, engine=nisa.vector_engine)


def _lower_clean(slots, dest, left, bad_ref):
    values_ref, finite_slot = left
    values = _conv._view(slots, values_ref)
    clean = _conv._view(slots, dest)
    bad = _conv._view(slots, bad_ref)
    finite = slots[finite_slot]
    nisa.activation(dst=finite, data=values, op=nl.is_finite)
    nisa.memset(dst=clean, value=0., engine=nisa.vector_engine)
    nisa.tensor_copy_predicated(dst=clean, src=values, predicate=finite.view(nl.uint32))
    nisa.tensor_reduce(dst=bad, data=finite, op=nl.min, axis=(3,), engine=nisa.vector_engine)
    nisa.tensor_scalar(dst=bad, data=bad, op0=nl.less, operand0=0.5, engine=nisa.vector_engine)


def _lower_or(slots, dest, left, partitions):
    flag_ref, rows_any, mask = left
    nisa.dma_copy(dst=slots[mask][:, 0, 0, :], src=_conv.shared_constant(block_mask(partitions)))
    nisa.tensor_reduce(dst=slots[rows_any], data=_conv._view(slots, flag_ref), op=nl.max, axis=(2, 3),
                       engine=nisa.vector_engine)
    for group in range(slots[dest[0]].shape[1]):
        counts = nl.ndarray((_BLOCK, 1), nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=counts, stationary=slots[mask][:, 0, 0, :], moving=slots[rows_any][:, group, 0, :],
                       accumulate=False)
        nisa.tensor_scalar(dst=_row(slots, dest, group, 0), data=counts, op0=nl.greater_equal, operand0=0.5,
                           engine=nisa.vector_engine)


def execute_ops(slots, ops, lower=_conv.execute_ops):
    """Lower the ops of ``OPS`` in place in the caller's instruction stream; hand every other op to ``lower``
    (default ``conv.execute_ops``), one at a time, in stream order."""
    for operation in ops:
        op, dest, left, right = operation
        if op == 'xo_onehot':
            _lower_onehot(slots, dest, left, right)
        elif op == 'xo_gather':
            _lower_gather(slots, dest, left, right)
        elif op == 'xo_scatter':
            _lower_scatter(slots, dest, left, right)
        elif op == 'xo_clean':
            _lower_clean(slots, dest, left, right)
        elif op == 'xo_or':
            _lower_or(slots, dest, left, right)
        else:
            lower(slots, (operation,))
