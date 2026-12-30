"""Transactional material-space restore and dynamic endpoint adapters for cloth."""

from dataclasses import dataclass, field, replace
from functools import partial
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cloth.core.cloth_crease_history import kernel as cloth_crease_history
from neuron_sim.cloth.seams.cloth_seam_damage import kernel as cloth_seam_damage
from neuron_sim.cloth.seams.cloth_tear_topology.kernel import _corner, _execute, _issue, _reduce
from neuron_sim.types import Binding, make_data_class

_NODE = ('position', 'velocity', 'mass', 'fixed')
_FACE = ('plastic_stretch', 'previous', 'direction', 'reversal', 'damage')
_STATE = ('count', 'node_id', *_NODE, 'face_id', 'faces', 'boundary', *_FACE, 'hinge_id', 'hinges',
          'active', 'rest_angle', 'seam_id', 'seam_edges', 'seam_active', 'seam_damage')
_REAL = ('position', 'velocity', 'mass', *_FACE, 'rest_angle', 'seam_damage')
BINDING = Binding('cloth_batch_state', ('reals', 'indices'), (*_STATE, 'accepted'))
_Data = make_data_class((*BINDING.reads, *BINDING.writes))


@dataclass(frozen=True)
class Bound:
    """Local launch cache for the immutable, registry-independent binding."""

    model: object
    kernels: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self.kernels:
            self.kernels[key] = factory()
        return self.kernels[key]


def _release_except(cx, borrowed, *results):
    retained = borrowed | {tile.slot for tile in results if tile is not None}
    for index, shape in enumerate(cx.shapes):
        if index not in retained and index not in cx.free:
            cx.release(_conv.Tile(index, 0, shape[2], 0, shape[3]))


def _index(cx, size):
    tile = cx.temp(size, 1)
    return _issue(cx, 'indices', tile, tile)


def _choose(cx, mask, yes, no):
    result = cx.binary('copy', no) if isinstance(no, _conv.Tile) else cx.binary('fill', yes, no)
    return _issue(cx, 'commit', result, yes, mask)


def _flat(cx, tile, width=1):
    rows, columns = tile.shape
    if columns == width:
        return tile
    return _issue(cx, 'reshape', cx.temp(rows * columns // width, width), tile)


def _prefix(cx, indices, count):
    expanded = _issue(cx, 'expand', cx.temp(*indices.shape), count)
    return cx.binary('greater', expanded, indices)


# Gathers by slot number. A dense match of rows against rows costs rows x rows bytes in each partition; the step's
# adapters below cost a few bytes per row instead, so a sheet of a few hundred vertices fits one partition:
# - ``_gather`` reads rows by number with one GpSimd gather (``nisa.nc_n_gather``) within each partition;
# - ``_inverse`` turns a stored identity column (a permutation of the material rows) into the slot of each
#   material row, eight rows per Vector search (``nisa.nc_find_index8``);
# - ``_fan_sums`` sums the endpoint rows of faces, hinges or seams onto the node slots they name, as a gather
#   over the material fan of each node (``_fan_tables``) instead of a scatter.
#
# Tables left in HBM. A larger sheet does not fit one partition even so, so a kernel may leave an input in HBM
# (a ``Table``) and read it a block of rows at a time: rows in storage order with ``_rows`` (one DMA per block),
# rows by number with ``_gather`` (one DMA, a gather and a masked copy per block of the table, each row taken
# from the one block that holds it, so the value is the same bits as a gather from the whole table), the slots
# of a material range with ``_inverse`` (a search per block of the identity column). A kernel output may be
# written a block at a time too (``_output``, ``_store``). ``cx.block`` is the most rows a kernel keeps of one
# table at a time (None: every table in SBUF, as before).
_FAN_GROUPS = (('face', 'faces', 3), ('hinge', 'hinges', 4), ('seam', 'seam_edges', 4))
_SEARCH = 16384                 # the most elements nisa.nc_find_index8 searches in a partition
_NOT_FOUND = 2. ** 32 - 1       # nisa.nc_find_index8's position of a value it does not find, as float32


@dataclass(frozen=True)
class Table:
    """``rows`` x ``width`` values in HBM that a kernel reads a block of rows at a time (``_load``).

    ``source`` is the HBM tensor's number in ``cx.hbm`` (``_hbm``): a kernel input, a kernel output or a
    kernel constant. Row r holds elements ``offset + r * width`` to ``offset + (r + 1) * width - 1`` of one
    environment's flat tensor. An ``integer`` table holds int32 values; ``_load`` reads them as float32."""

    source: int
    offset: int
    rows: int
    width: int
    integer: bool = False

    @property
    def shape(self):
        return self.rows, self.width

    def part(self, start, count):
        """Rows ``start`` to ``start + count - 1``, a table of the same tensor."""
        if start < 0 or start + count > self.rows:
            raise IndexError((start, count))
        return replace(self, offset=self.offset + start * self.width, rows=count)

    def column(self):
        """The same elements as one column, as ``_flat`` turns a tile."""
        return replace(self, rows=self.rows * self.width, width=1)


def _hbm(cx, entry):
    """Register an HBM tensor of the kernel: ``('input', index)``, ``('output', rows, width, integer)`` or
    ``('constant', values)``; returns its number in ``cx.hbm``."""
    tensors = vars(cx).setdefault('hbm', [])
    tensors.append(entry)
    return len(tensors) - 1


def _block(cx):
    return getattr(cx, 'block', None)


def _load(cx, table, start=0, count=None, convert=True):
    """Rows ``start`` to ``start + count - 1`` of ``table`` as a new float32 tile: one DMA (and a copy of an
    integer table into float32, as a kernel does with its integer inputs). Without ``convert`` the tile has the
    table's type: an integer copied through it keeps every bit (float32 holds integers exactly to 2**24 only)."""
    count = table.rows - start if count is None else count
    part = table.part(start, count)
    tile = cx.temp(count, table.width, nl.int32 if table.integer else nl.float32)
    cx.ops.append(('load', tile.ref(), (part.source, part.offset, count * table.width), None))
    cx.instructions['DMA'] += 1
    if not table.integer or not convert:
        return tile
    value = cx.binary('copy', tile)
    cx.release(tile)
    return value


def _rows(cx, source, start, count):
    """Rows of a tile (a view) or of a table (a new tile, ``_load``)."""
    if isinstance(source, Table):
        return _load(cx, source, start, count)
    return source.rows(start, count)


def _drop(cx, source, tile):
    """Release ``tile`` when ``_rows`` loaded it from ``source``."""
    if isinstance(source, Table):
        cx.release(tile)


def _output(cx, rows, width, integer=False):
    """A kernel output of ``rows`` x ``width`` left in HBM, written a block at a time (``_store``)."""
    return Table(_hbm(cx, ('output', rows, width, integer)), 0, rows, width, integer)


def _store(cx, table, start, tile):
    """Write ``tile`` to rows ``start`` on of the output ``table``: one DMA, after a copy when the tile has
    another type than the table (an integer output) or leaves out columns of its slot."""
    count, width = tile.shape
    if width != table.width:
        raise ValueError('a cloth store writes whole rows')
    source = tile
    if (cx.dtypes[tile.slot] == nl.int32) != table.integer or tile.col or tile.stop != cx.shapes[tile.slot][3]:
        source = cx.temp(count, width, nl.int32 if table.integer else nl.float32)
        cx.issue('copy', source, tile)
    part = table.part(start, count)
    cx.ops.append(('store', (part.source, part.offset, count * width), source.ref(), None))
    cx.instructions['DMA'] += 1
    if source is not tile:
        cx.release(source)


def _material_endpoints(model):
    """{group: (elements, k) material vertices of each endpoint} for the groups the model has."""
    initial = model.initial
    sides = np.asarray(model.seam_sides).reshape(-1, 2, 2)
    seams = initial.faces[sides[..., 0, None], (sides[..., 1, None] + np.arange(2)) % 3].reshape(-1, 4)
    ends = dict(face=initial.faces, hinge=initial.hinges, seam=seams)
    return {group: np.asarray(ends[group], int).reshape(-1, width) for group, _, width in _FAN_GROUPS
            if len(ends[group])}


def _fan_tables(model):
    """Static material incidence for ``_fan_sums``: ``<group>_fan`` and ``<group>_fan_end``, float32 (V * K,),
    which the kernels hold as constants (``_constant``).

    For each material vertex v (V = ``initial.count``) entries v * K to v * K + K - 1 hold the material element
    and the endpoint (corner or end) of the element at which v sits, in element then endpoint order; K is the most
    endpoints any vertex has, and an unused entry holds element -1. ``group`` is face, hinge or seam, for the
    groups the model has.
    """
    vertices = int(model.initial.count)
    tables = {}
    for group, ends in _material_endpoints(model).items():
        rows, local = np.nonzero(ends < vertices)
        owner = ends[rows, local]
        order = np.lexsort((local, rows, owner))
        owner, rows, local = owner[order], rows[order], local[order]
        counts = np.bincount(owner, minlength=vertices)
        width = max(int(counts.max(initial=0)), 1)
        rank = np.arange(len(owner)) - np.repeat(np.cumsum(counts) - counts, counts)
        element = np.full((vertices, width), -1, np.float32)
        end = np.zeros((vertices, width), np.float32)
        element[owner, rank] = rows
        end[owner, rank] = local
        tables[group + '_fan'] = element.reshape(-1)
        tables[group + '_fan_end'] = end.reshape(-1)
    return tables


def _whole(cx, tile):
    """``tile``, or a copy of it when it leaves out columns of its slot (a gather reads whole rows)."""
    if tile.col == 0 and tile.stop == cx.shapes[tile.slot][3]:
        return tile, False
    return cx.binary('copy', tile), True


def _gather(cx, data, rows, width=None):
    """``data[rows]`` in each partition: ``rows`` an (M, 1) tile of row numbers of ``data``, all in range.

    With ``width`` the rows are groups of ``width`` elements of the column ``data`` (an (R * width, 1) table read
    as (R, width)). A ``data`` of one row (a parameter that is the same for every element) is copied to every row.
    ``data`` may be a ``Table``: its blocks are read in turn (``_gather_blocks``).
    """
    if isinstance(data, Table):
        return _gather_blocks(cx, data, rows, width)
    if cx.dtypes[data.slot] != nl.float32:
        raise TypeError('cloth gather reads float32 tiles')
    if width is None and data.shape[0] == 1:
        return _issue(cx, 'expand', cx.temp(rows.shape[0], data.shape[1]), data)
    if width is not None and data.shape[1] != 1:
        raise ValueError('a grouped cloth gather reads a column')
    data, copied = _whole(cx, data)
    width = width or data.shape[1]
    words = _words(cx, rows, width, data.first * data.shape[1])
    result = _gather_words(cx, data, words)
    cx.release(words)
    if copied:
        cx.release(data)
    return result


def _words(cx, rows, width, base=0):
    """The element numbers ``_gather`` reads (uint32, rows x width): element ``base + row * width + column``."""
    count = rows.shape[0]
    words = cx.temp(count, width, nl.uint32)
    if width == 1 and not base:
        # row numbers are the element numbers
        cx.issue('copy', words, rows)
    else:
        # column c is rows x width + base + c: the scaled rows once, then one offset a column (the same two
        # roundings as scaling each column)
        index = cx.temp(count, width)
        first = index.cols(0)
        cx.issue('scale', first, rows, float(width))
        for column in range(width - 1, -1, -1):
            if base + column:
                cx.issue('offset', index.cols(column), first, float(base + column))
        cx.issue('copy', words, index)
        cx.release(index)
    return words


def _gather_words(cx, data, words):
    """One gather of the elements ``words`` (``_words``) of the whole tile ``data``."""
    result = cx.temp(*words.shape)
    cx.ops.append(('gather', result.ref(), data.ref(), words.ref()))
    cx.instructions['GpSimd'] += cx.G
    return result


def _block_rows(cx, rows, blocks, chosen=None):
    """For each block ``(start, length)`` of ``blocks`` (``_chunks``, more than one) yield ``(safe, inside)``:
    ``inside`` 1.0 for the rows of ``rows`` from ``start`` up to the next block's start (to the end for the last),
    else 0.0, so every row lies in exactly one block (a row the moved-back last block shares with the one before
    is the last block's); ``safe`` the row's number in the block there and 0 elsewhere (``(rows - start) x
    inside``, an in-range row for a gather). Two Vector instructions a block for ``inside`` (one ``ge`` reused by
    the next block) and two for ``safe``; both are released when the next block is asked for.

    With ``chosen`` (block numbers) a block not in it yields ``(None, None)`` and costs nothing; a chosen block's
    ``inside`` is computed on its own (``ge`` at its start less ``ge`` at the next, the same 0.0 or 1.0)."""
    if chosen is not None:
        yield from _chosen_rows(cx, rows, blocks, chosen)
        return
    above = None
    for index, (start, _) in enumerate(blocks):
        last = index == len(blocks) - 1
        below = None if last else cx.binary('ge', rows, float(blocks[index + 1][0]))
        if above is None:
            inside = cx.binary('lt', rows, float(blocks[index + 1][0]))
        elif below is None:
            inside = above
        else:
            inside = cx.binary('sub', above, below)
            cx.release(above)
        if start:
            safe = cx.binary('offset', rows, float(-start))
            cx.issue('mul', safe, safe, inside)
        else:
            safe = cx.binary('mul', rows, inside)
        yield safe, inside
        _release(cx, safe, inside)
        above = below


def _chosen_rows(cx, rows, blocks, chosen):
    """``_block_rows`` for the blocks of ``chosen`` only."""
    for index, (start, _) in enumerate(blocks):
        if index not in chosen:
            yield None, None
            continue
        if index == 0:
            inside = cx.binary('lt', rows, float(blocks[1][0]))
        else:
            inside = cx.binary('ge', rows, float(start))
            if index < len(blocks) - 1:
                below = cx.binary('ge', rows, float(blocks[index + 1][0]))
                cx.issue('sub', inside, inside, below)
                cx.release(below)
        if start:
            safe = cx.binary('offset', rows, float(-start))
            cx.issue('mul', safe, safe, inside)
        else:
            safe = cx.binary('mul', rows, inside)
        yield safe, inside
        _release(cx, safe, inside)


def _gather_blocks(cx, table, rows, width=None):
    """``_gather`` from a table in HBM: one block of ``cx.block`` rows (or groups of ``width``) at a time
    (``_gather_many``)."""
    if width is not None and table.width != 1:
        raise ValueError('a grouped cloth gather reads a column')
    return _gather_many(cx, [table], rows, width)[0]


def _gather_many(cx, sources, rows, width=None, *, blocks=None, need=None, missed=None):
    """``[_gather(cx, data, rows, width) for data in sources]``, a table in HBM read one block of ``cx.block`` rows
    (or groups of ``width``) at a time.

    ``blocks`` (a set of block numbers of ``_chunks``) reads only those blocks of the tables in HBM (a schedule,
    ``_fan_schedule``): a row in another block gets 0.0, not its value. With ``need`` (1.0 for the rows whose value
    is used) and ``missed`` (an accumulator of the rows' shape) each needed row in a block left out adds 1.0 to
    ``missed``, so a caller knows when the schedule did not cover its rows.

    Each block is loaded once (``_load``); a row of ``rows`` in the block (``_block_rows``) is gathered from it at
    its local number and committed to the result, a row outside it keeps what it has. Every row is taken from one
    block, and the moved-back last block holds the same values for the rows it shares with the one before, so each
    result row is the bits of the gather from the whole table. A table that fits one block is loaded whole and
    gathered once. The tables of one row count are read together: the rows of each block and their element numbers
    (``_words``) are computed once for all of them."""
    group = width or 1
    results = [None] * len(sources)
    shared = {}
    for index, data in enumerate(sources):
        if not isinstance(data, Table):
            results[index] = _gather(cx, data, rows, width)
        elif data.rows // group <= (_block(cx) or data.rows):
            whole = _load(cx, data)
            results[index] = _gather(cx, whole, rows, width)
            cx.release(whole)
        else:
            shared.setdefault(data.rows // group, []).append(index)
    for count, members in shared.items():
        for index in members:
            results[index] = cx.temp(rows.shape[0], width or sources[index].width)
            cx.issue('fill', results[index], results[index], 0.)
        chunks = _chunks(count, _block(cx))
        chosen = range(len(chunks)) if blocks is None else blocks
        covered = None
        if missed is not None and len(set(chosen)) < len(chunks):
            covered = cx.binary('fill', rows, 0.)
        masks = _block_rows(cx, rows, chunks, None if blocks is None else frozenset(chosen))
        for index, ((start, length), (safe, inside)) in enumerate(zip(chunks, masks, strict=True)):
            if index not in chosen:
                continue
            if covered is not None:
                cx.issue('add', covered, covered, inside)
            words = {}
            for index in members:
                table = sources[index]
                data = _load(cx, table, start * group, length * group)
                columns = width or table.width
                if columns not in words:
                    words[columns] = _words(cx, safe, columns)
                part = _gather_words(cx, data, words[columns])
                _issue(cx, 'commit', results[index], part, inside)
                _release(cx, data, part)
            _release(cx, *words.values())
        if covered is not None:
            # a needed row outside the blocks read: need x (1 - covered), each 0.0 or 1.0
            cx.issue('mul', covered, covered, need)
            cx.issue('sub', covered, need, covered)
            cx.issue('add', missed, missed, covered)
            cx.release(covered)
    if blocks is not None and len(shared) > 1:
        raise ValueError('a block schedule reads tables of one row count')
    return results


def _inverse(cx, ids, start=0, count=None):
    """The slots of material rows ``start`` to ``start + count - 1`` (all by default): ``ids`` (n, 1), a tile or
    a ``Table``, holds a permutation of 0 .. n - 1 (a stored identity).

    The identity is searched a block at a time (at most ``_SEARCH`` rows, ``cx.block`` for a table): a row found
    in a block takes the block's start plus its position there; each row is found in one block (or found again,
    at the same slot, in the moved-back last block). One block is searched as before, unchanged."""
    total = ids.shape[0]
    count = total - start if count is None else count
    if total > _SEARCH and not isinstance(ids, Table):
        raise _conv.CapacityError(f'{total} cloth rows exceed the {_SEARCH} rows one search covers')
    size = min(_block(cx) or total, _SEARCH) if isinstance(ids, Table) else total
    groups = -(-count // 8)
    wanted = _index(cx, 8 * groups)
    if start:
        cx.issue('offset', wanted, wanted, float(start))
    blocks = _chunks(total, size)
    result = None
    for first, length in blocks:
        if isinstance(ids, Table):
            data, copied = _load(cx, ids, first, length), True
        else:
            data, copied = _whole(cx, ids)
        if length < 8:
            padded = cx.temp(8, 1)
            cx.issue('fill', padded, padded, -1.)
            cx.issue('copy', padded.rows(0, length), data)
            if copied:
                cx.release(data)
            data, copied = padded, True
        found = cx.temp(8 * groups, 1, nl.uint32)
        for group in range(groups):
            cx.ops.append(('find8', found.rows(8 * group, 8).ref(), data.ref(), wanted.rows(8 * group, 8).ref()))
            cx.instructions['Vector'] += 1
        position = cx.temp(count, 1)
        cx.issue('copy', position, found.rows(0, count))
        _release(cx, found)
        if copied:
            cx.release(data)
        if len(blocks) == 1:
            result = position
            break
        if result is None:
            result = cx.temp(count, 1)
            cx.issue('fill', result, result, 0.)
        hit = cx.binary('lt', position, float(length))
        cx.issue('offset', position, position, float(first))
        _issue(cx, 'commit', result, position, hit)
        _release(cx, hit, position)
    cx.release(wanted)
    return result


def _constant(cx, values):
    """A tile (n, 1) holding the float32 vector ``values`` in every partition, loaded from the kernel's constants;
    a ``Table`` of them when n exceeds ``cx.block``."""
    values = np.ascontiguousarray(values, np.float32)
    if _block(cx) is not None and len(values) > _block(cx):
        return Table(_hbm(cx, ('constant', values)), 0, len(values), 1)
    tile = cx.temp(len(values), 1)
    cx.ops.append(('constant', tile.ref(), values, None))
    cx.instructions['DMA'] += 1
    return tile


def _release(cx, *tiles):
    for tile in tiles:
        if isinstance(tile, _conv.Tile):
            cx.release(tile)


def _fan_sums(cx, model, group, values, endpoints, slots, vertex, known, nodes, schedule=None, missed=None):
    """Sum each of ``values`` (one row per endpoint, in storage order) onto the node slots ``nodes``.

    ``model`` is the cloth binding, ``group`` face, hinge or seam. ``endpoints`` (E * k, 1) holds the node slot of
    each endpoint (element slot s, endpoint j at row s * k + j), ``slots`` (V_e, 1) the storage slot of each
    material element (``_inverse``), ``nodes`` (n, 1) the slot numbers summed onto, ``vertex`` their material
    vertices (0 for a spare slot) and ``known`` 1.0 where a slot has one. ``endpoints``, ``slots`` and ``values``
    may be tables in HBM. Node slot n gathers the endpoints of its material vertex's fan (``_fan_tables``, kernel
    constants) and keeps those that name n, so each copy of a split vertex takes only its own; the K terms add in
    fan order. A spare slot (material vertex -1) gets zero.

    ``schedule(column, site)`` (``_fan_schedule`` of these node slots) gives the blocks each gather from a table in
    HBM reads, or None for all; ``missed`` (n, 1) then counts the rows whose value is used but lies in a block left
    out. A row whose value is not used may get 0.0 instead of what a full read gives: every such value is an
    index or a 0/1 mask times a hit of 0 (``element``, ``end``, ``row``, ``owner`` through ``same``), or it is
    dropped by a select (``_choose`` of ``parts``), so the sums are the same bits whenever ``missed`` stays 0.
    """
    def site(column, name):
        return None if schedule is None else schedule(column, name)

    width = endpoints.shape[0] // slots.shape[0]
    vertices = int(model.initial.count)
    tables = {name: table.reshape(vertices, -1) for name, table in _fan_tables(model).items()}
    totals = [None] * len(values)
    for column in range(tables[group + '_fan'].shape[1]):
        # one fan column (V, 1) at a time: the constants take V rows, not V x K
        fans = [_constant(cx, tables[group + name][:, column]) for name in ('_fan', '_fan_end')]
        element, end = _gather_many(cx, fans, vertex, blocks=site(column, 'fan'), need=known, missed=missed)
        _release(cx, *fans)
        hit = cx.binary('ge', element, 0.)
        cx.issue('mul', hit, hit, known)
        safe = cx.select(hit, element, 0.)
        if isinstance(slots, Table):
            row, = _gather_many(cx, [slots], safe, blocks=site(column, 'slots'), need=hit, missed=missed)
        else:
            row = _gather(cx, slots, safe)
        cx.issue('scale', row, row, float(width))
        cx.issue('add', row, row, end)
        owner, *parts = _gather_many(cx, (endpoints, *values), row, blocks=site(column, 'rows'), need=hit,
                                     missed=missed)
        same = _issue(cx, 'same', cx.temp(*owner.shape), owner, nodes)
        cx.issue('mul', hit, hit, same)
        _release(cx, element, end, safe, owner, same)
        for index, part in enumerate(parts):
            kept = _choose(cx, hit, part, 0.)
            cx.release(part)
            if totals[index] is None:
                totals[index] = kept
            else:
                cx.issue('add', totals[index], totals[index], kept)
                cx.release(kept)
        _release(cx, row, hit)
    return totals


def _fan_schedule(model, nnode, chunk, block):
    """The blocks ``_fan_sums`` reads from its tables in HBM when the state has a reference layout: ``(schedule,
    saved)``, ``schedule`` {(group, start, column, site): frozenset of block numbers} for node slots ``start`` on (``_chunks(nnode, chunk)``) and tables
    read ``block`` rows at a time (``_chunks``). ``site`` is ``fan`` (the fan constants by material vertex),
    ``slots`` (the storage slot of each element) or ``rows`` (the endpoint rows and their values); a site whose
    table fits one block is left out. ``saved`` is the number of block reads (per table) the schedule leaves out.

    The reference layouts are those ``reference.create`` gives the model (material order, with and without
    released tears and seams): the topology a Sim uploads and that no step changes. Only the rows whose value
    ``_fan_sums`` uses count (known slots for ``fan``, hit fan entries for ``slots`` and ``rows``). A state in
    another layout (a shuffled or restored storage order) is not covered: ``_fan_sums`` counts its rows in
    ``missed`` and the runtime runs the full gather instead (``resident_plan.Leaf.repair``)."""
    from neuron_sim.cloth.core.cloth_batch_state import reference

    layouts = []
    for release in (False, True):
        for seam_release in (False, True):
            try:
                layouts.append(reference.create(model, [0], release, seam_release))
            except ValueError:
                continue
    vertices = int(model.initial.count)
    tables = {name: table.reshape(vertices, -1) for name, table in _fan_tables(model).items()}
    schedule, total = {}, {}
    for group, references, _ in _FAN_GROUPS:
        if group + '_fan' not in tables:
            continue
        fan, fan_end = tables[group + '_fan'].astype(np.int64), tables[group + '_fan_end'].astype(np.int64)
        for state in layouts:
            ends = np.asarray(getattr(state, references))[0]
            ids = np.asarray(getattr(state, group + '_id'))[0]
            count, width = len(ends), int(np.prod(ends.shape[1:], dtype=int))
            slots = np.empty(count, np.int64)
            slots[ids] = np.arange(count)
            node = np.asarray(state.node_id)[0][:, 0]
            sizes = dict(fan=vertices, slots=count, rows=count * width)
            for start, rows in _chunks(nnode, chunk):
                known = node[start:start + rows] >= 0
                vertex = np.where(known, node[start:start + rows], 0)
                for column in range(fan.shape[1]):
                    element = fan[vertex, column]
                    hit = (element >= 0) & known
                    safe = np.where(hit, element, 0)
                    row = slots[safe] * width + fan_end[vertex, column]
                    for name, wanted in (('fan', vertex[known]), ('slots', safe[hit]), ('rows', row[hit])):
                        if block is None or sizes[name] <= block:
                            continue
                        starts = np.array([first for first, _ in _chunks(sizes[name], block)])
                        reached = np.searchsorted(starts, wanted, side='right') - 1
                        key = group, start, column, name
                        schedule[key] = schedule.get(key, frozenset()) | frozenset(reached.tolist())
                        total[key] = len(starts)
    return schedule, sum(total[key] - len(blocks) for key, blocks in schedule.items())


def _node_rows(cx, node_id, start, count):
    """``(vertex, known, nodes)`` of node slots ``start`` to ``start + count - 1`` for ``_fan_sums``: the
    material vertex (0 for a spare slot), 1.0 where there is one, and the slot numbers. ``node_id`` is the
    (N, 2) field, a tile or a table."""
    ids = _rows(cx, node_id, start, count)
    known = cx.binary('ge', ids.cols(0), 0.)
    vertex = cx.select(known, ids.cols(0), 0.)
    _drop(cx, node_id, ids)
    nodes = _index(cx, count)
    if start:
        cx.issue('offset', nodes, nodes, float(start))
    return vertex, known, nodes


def _hbm_tensors(entries, args, G=1):
    """The HBM tensors of a kernel's ``cx.hbm`` (``_hbm``) inside its trace: its inputs ``args``, new outputs
    (one environment per partition) and its constants, one copy each (a load broadcasts it to every partition)."""
    tensors = []
    for entry in entries:
        if entry[0] == 'input':
            tensors.append(args[entry[1]])
        elif entry[0] == 'output':
            _, rows, width, integer = entry
            tensors.append(nl.ndarray((128, G, rows, width), nl.int32 if integer else nl.float32,
                                      buffer=nl.shared_hbm))
        else:
            tensors.append(_conv.shared_constant(entry[1].reshape(1, 1, -1, 1)))
    return tensors


def _flat_view(tensor, first, size):
    """Elements ``first`` to ``first + size - 1`` of each environment of an HBM tensor, broadcast to every
    partition when the tensor has one (a kernel constant)."""
    shape = tuple(tensor.shape)
    view = tensor.reshape((shape[0], shape[1], int(np.prod(shape[2:]))))[:, :, first:first + size]
    return view.broadcast(0, 128) if shape[0] == 1 else view


def _gather_source(slot):
    """A whole (P, G, rows, width) slot as (P, G, 1, rows x width), read a group at a time as ``[:, group, 0, :]``:
    the same elements in the same flat order, so a gather by flat element number reads the same values.

    neuronx-cc 2.29 loads the source of ``nisa.nc_n_gather`` into the GpSimd pool buffer with one PoolBufferLoad
    per 512 elements; for a source with two free axes (rows, width) it emits the access pattern
    ``[rows x width, rows]`` instead, and its ISA check (``valid_pool_buffer_load_element_count``: at most 512
    elements a load) refuses it once rows x width x rows exceeds 512 (24 rows of one column already do). A
    source with one free axis is split into loads of at most 512 elements and compiles at every size. The NKI
    simulator accepts both."""
    shape = tuple(slot.shape)
    return slot.reshape((shape[0], shape[1], 1, shape[2] * shape[3]))


def _execute_ops(slots, ops, tensors=()):
    """Lower the cloth ops; ``tensors`` are the kernel's HBM tensors (``_hbm_tensors``) that loads and stores
    address."""
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'load':
            # _load: a run of one environment's elements of an HBM tensor into a whole tile
            nisa.dma_copy(dst=_conv._view(slots, dest), src=_flat_view(tensors[left[0]], *left[1:]))
        elif kind == 'store':
            # _store: a whole tile into a run of one environment's elements of a kernel output
            nisa.dma_copy(dst=_flat_view(tensors[dest[0]], *dest[1:]), src=_conv._view(slots, left))
        elif kind == 'reshape':
            source = _conv._view(slots, left)
            nisa.tensor_copy(dst=slots[dest[0]].reshape(source.shape), src=source, engine=nisa.vector_engine)
        elif kind == 'gather':
            # _gather: whole rows of the source slot, read by flat element number within each partition. The
            # source goes in as one free axis (``_gather_source``): a (rows, width) source does not compile.
            dst, index = _conv._view(slots, dest), _conv._view(slots, right)
            data = _gather_source(slots[left[0]])
            for group in range(dst.shape[1]):
                nisa.nc_n_gather(dst=dst[:, group], data=data[:, group, 0, :], indices=index[:, group])
        elif kind == 'constant':
            # _constant: the same vector in every partition and group, from one copy in the kernel's constants
            dst = _conv._view(slots, dest)
            source = _conv.shared_constant(np.broadcast_to(left.reshape(1, 1, -1, 1), (1, *dst.shape[1:])))
            nisa.dma_copy(dst=dst, src=source.broadcast(0, dst.shape[0]))
        elif kind == 'find8':
            # _inverse: the first position of each of eight wanted values in a column
            dst, data, wanted = (_conv._view(slots, ref) for ref in (dest, left, right))
            for group in range(dst.shape[1]):
                nisa.nc_find_index8(dst=dst[:, group, :, 0], data=data[:, group, :, 0], vals=wanted[:, group, :, 0])
        elif kind == 'same' and left[4] - left[3] > 1:
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.equal, engine=nisa.vector_engine)
        else:
            _execute(slots, (instruction,))


def _program(segment, groups, specs, compute, integers):
    cx = _conv.Context(groups)
    ports = [cx.temp(sum(rows * width for rows, width, kind in specs.values() if kind == integer), 1, dtype)
             for integer, dtype in enumerate((nl.float32, nl.int32))]
    offsets = [0, 0]
    for name, (rows, width, integer) in specs.items():
        source = ports[integer].rows(offsets[integer], rows * width)
        cx.fields[name] = _issue(cx, 'reshape', cx.temp(rows, width), source)
        offsets[integer] += rows * width
    outputs = compute(cx)
    output_slots = []
    for name, value in outputs.items():
        if name in integers and cx.dtypes[value.slot] != nl.int32:
            result = cx.temp(*value.shape, nl.int32)
            cx.issue('copy', result, value)
            value = result
        output_slots.append(value.slot)
    output_slots = tuple(output_slots)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 2 + len(output_slots)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')

    @nki.jit
    def kernel(reals, indices):
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=reals)
        nisa.dma_copy(dst=slots[1], src=indices)
        _execute_ops(slots, ops)
        results = []
        for index in output_slots:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(segment, BINDING.reads, tuple(outputs), groups, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:2], (np.float32, np.int32))


def _specs(model):
    base = model.initial
    if base.position.dtype != np.float32:
        raise TypeError('expected float32 cloth binding')
    nodes, faces, hinges, seams = len(base.mass), len(base.faces), len(base.active), len(base.seam_active)
    sizes = dict(count=(1, 1), node_id=(nodes, 2), position=(nodes, 3), velocity=(nodes, 3), mass=(nodes, 1),
                 fixed=(nodes, 1), face_id=(faces, 1), faces=(faces, 3), boundary=(faces, 3),
                 plastic_stretch=(faces, 2), previous=(faces, 3), direction=(faces, 3), reversal=(faces, 3),
                 damage=(faces, 3), hinge_id=(hinges, 1), hinges=(hinges, 4), active=(hinges, 1),
                 rest_angle=(hinges, 1), seam_id=(seams, 1), seam_edges=(seams, 4), seam_active=(seams, 1),
                 seam_damage=(seams, 1))
    specs = {prefix + name: (*shape, name not in _REAL) for prefix in ('', 'src_')
             for name, shape in sizes.items() if shape[0]}
    specs.update({'base_' + name: specs[name] for name in (*_NODE, 'plastic_stretch', 'rest_angle', 'seam_active')
                  if name in specs})
    specs.update(selected=(1, 1, True), reset=(1, 1, True))
    return specs


# Restore by gathers and searches: the transaction of the reference ``restore`` with a few bytes per node,
# corner, hinge and seam in each partition (the dense matches of rows against rows it replaced took rows x rows):
# - a stored identity is inverted by search (``_find``, eight values per Vector instruction);
# - the release replay propagates fan labels along the live edges of each corner (``_fan_labels``), as many
#   rounds as the largest material fan has corners less one: the fixed point of the tear topology's labels;
# - a stored node key (material vertex, lowest incident face) names a corner, so its canonical slot is two
#   gathers (``_canonical``), checked against the canonical key there;
# - free slots are ranked by an exclusive prefix sum (``_exclusive``).
# Every input field is a table in HBM (``Table``) and every output is written a block of rows at a time
# (``_blocks``), so only the corner, node and identity columns are held whole.


@dataclass(frozen=True)
class _Mesh:
    """Static tables of the material mesh for the restore (float32 columns the kernel holds as constants)."""

    vertices: int
    capacity: int
    corners: int
    rounds: int
    vertex: np.ndarray         # (3F,) material vertex of each corner: the material faces, flat
    face: np.ndarray           # (3F,) face of each corner
    first: np.ndarray          # (3F,) lowest corner at the same vertex
    links: tuple               # per link column: ((3F,) linked corner, (3F,) its hinge); no link: itself, hinge 0
    order: np.ndarray          # (3F,) corners by (lowest corner at the vertex, corner): the order of fan keys
    place: np.ndarray          # (3F,) position of each corner in ``order``
    keys: np.ndarray           # (V * 2,) canonical key (vertex, lowest face or -1) of each material vertex slot
    side: np.ndarray           # (3F,) the hinge whose side starts at the corner, or H (a constant 1.0 row)
    hinge_corners: np.ndarray  # (H * 4,) corners of each hinge: the three of its left face, one of its right
    seam_corners: np.ndarray   # (S * 4,) the two corners of each side of each seam


def _mesh(model):
    initial = model.initial
    faces = np.asarray(initial.faces, int).reshape(-1)
    size, vertices, capacity = len(faces), int(initial.count), len(initial.mass)
    lowest = np.full(capacity, size)
    np.minimum.at(lowest, faces, np.arange(size))
    links = [[] for _ in range(size)]
    side = np.full(size, len(initial.sides))
    hinge_corners = []
    for edge, ((left, first), (right, second)) in enumerate(np.asarray(initial.sides, int).tolist()):
        for offset in (0, 1):
            start, end = _corner(left, first, offset), _corner(right, second, 1 - offset)
            links[start].append((end, edge))
            links[end].append((start, edge))
        side[_corner(left, first)] = side[_corner(right, second)] = edge
        hinge_corners.extend([_corner(left, first, offset) for offset in range(3)] + [_corner(right, second, 2)])
    columns = []
    for column in range(max((len(link) for link in links), default=0)):
        neighbor, edge = np.arange(size), np.zeros(size, int)
        for corner, link in enumerate(links):
            if column < len(link):
                neighbor[corner], edge[corner] = link[column]
        columns.append((neighbor.astype(np.float32), edge.astype(np.float32)))
    order = np.lexsort((np.arange(size), lowest[faces]))
    place = np.empty(size, int)
    place[order] = np.arange(size)
    keys = np.stack([np.arange(vertices), np.where(lowest[:vertices] < size, lowest[:vertices] // 3, -1)], 1)
    seam_corners = [_corner(face, corner, offset) for pair in np.asarray(model.seam_sides, int).tolist()
                    for face, corner in pair for offset in (0, 1)]
    rounds = max(int(np.bincount(faces, minlength=1).max()) - 1, 0)
    column = partial(np.asarray, dtype=np.float32)
    return _Mesh(vertices, capacity, size, rounds, column(faces), column(np.arange(size) // 3),
                 column(lowest[faces]), tuple(columns), column(order), column(place), column(keys).reshape(-1),
                 column(side), column(hinge_corners), column(seam_corners))


def _static(cx, values):
    """The float32 column ``values`` as a whole tile (n, 1), loaded from the kernel's constants."""
    values = np.ascontiguousarray(values, np.float32)
    tile = cx.temp(len(values), 1)
    cx.ops.append(('constant', tile.ref(), values, None))
    cx.instructions['DMA'] += 1
    return tile


def _find(cx, data, wanted):
    """``(position, found)`` of each value of ``wanted`` (m, 1) in the column tile ``data`` (n, 1): its first
    position (``nisa.nc_find_index8``; 0 where absent) and 1.0 where it is there."""
    count, rows = data.shape[0], wanted.shape[0]
    if count > _SEARCH:
        raise _conv.CapacityError(f'{count} cloth rows exceed the {_SEARCH} rows one search covers')
    groups = -(-rows // 8)
    padded = []
    for tile, size in ((data, max(count, 8)), (wanted, 8 * groups)):
        if tile.shape[0] == size:
            padded.append(_whole(cx, tile))
            continue
        # padding that equals no wanted value: the values searched are slots, ranks and the -1 and -2 markers
        whole = cx.temp(size, 1)
        cx.issue('fill', whole, whole, -8.)
        cx.issue('copy', whole.rows(0, tile.shape[0]), tile)
        padded.append((whole, True))
    (data, data_copied), (values, values_copied) = padded
    found = cx.temp(8 * groups, 1, nl.uint32)
    for group in range(groups):
        cx.ops.append(('find8', found.rows(8 * group, 8).ref(), data.ref(), values.rows(8 * group, 8).ref()))
        cx.instructions['Vector'] += 1
    _release(cx, data if data_copied else None, values if values_copied else None)
    position = cx.temp(rows, 1)
    cx.issue('copy', position, found.rows(0, rows))
    cx.release(found)
    hit = cx.binary('lt', position, float(count))
    # an absent value's position (2 ** 32 - 1) times 0.0 is 0.0
    cx.issue('mul', position, position, hit)
    return position, hit


def _clamp(cx, rows, count):
    """``rows`` where they are row numbers 0 .. count - 1, else 0: a gather reads only rows in range."""
    inside = cx.binary('ge', rows, 0.)
    below = cx.binary('lt', rows, float(count))
    cx.issue('mul', inside, inside, below)
    cx.release(below)
    result = cx.select(inside, rows, 0.)
    cx.release(inside)
    return result


def _below(cx, rows, count):
    """1.0 where ``rows`` (m, 1) is below ``count`` (1, 1), else 0.0."""
    result = _issue(cx, 'expand', cx.temp(*rows.shape), count)
    cx.issue('greater', result, result, rows)
    return result


def _exclusive(cx, values):
    """The exclusive prefix sum of the column ``values`` (small integers, exact), which it overwrites with the
    inclusive one: doubling steps, a copy and an add each."""
    count = values.shape[0]
    shifted = cx.temp(count, 1)
    step = 1
    while step < count:
        cx.issue('copy', shifted.rows(0, count - step), values.rows(0, count - step))
        part = values.rows(step, count - step)
        cx.issue('add', part, part, shifted.rows(0, count - step))
        step *= 2
    cx.issue('fill', shifted.rows(0, 1), shifted.rows(0, 1), 0.)
    if count > 1:
        cx.issue('copy', shifted.rows(1, count - 1), values.rows(0, count - 1))
    return shifted


def _all(cx, valid, mask):
    """``valid`` *= 1.0 when every element of the 0/1 tile ``mask`` is 1.0, else 0.0."""
    rows = _reduce(cx, mask) if mask.shape[1] > 1 else mask
    total = _issue(cx, 'total', cx.temp(1, 1), rows)
    cx.issue('ge', total, total, float(mask.shape[0] * mask.shape[1]))
    cx.issue('mul', valid, valid, total)
    _release(cx, total, rows if rows is not mask else None)


def _same(cx, valid, left, right):
    """``valid`` *= 1.0 when ``left`` and ``right`` hold the same values."""
    same = _issue(cx, 'same', cx.temp(*left.shape), left, right)
    _all(cx, valid, same)
    cx.release(same)


def _zero(cx, valid, values):
    """``valid`` *= 1.0 when every value of ``values`` is 0.0 (not NaN)."""
    low = cx.binary('ge', values, 0.)
    high = cx.binary('le', values, 0.)
    cx.issue('mul', low, low, high)
    cx.release(high)
    _all(cx, valid, low)
    cx.release(low)


def _canonical(cx, mesh, wanted, canon, keys, count):
    """``(slot, found)``: for each node key (material vertex, lowest face) of ``wanted`` (m, 2) the canonical
    slot that has it, and 1.0 where that slot is live (below ``count``); 0.0 where no canonical key equals it.

    A key with a face names the corner of that face at its vertex, so the slot is the canonical slot of that
    corner (``canon``); a key without one (an unused vertex) names the vertex's own slot. The canonical key at
    the slot must be the same."""
    vertex, face = wanted.cols(0), wanted.cols(1)
    slot = _clamp(cx, vertex, mesh.capacity)
    if canon is not None:
        row = _clamp(cx, face, mesh.corners // 3)
        table = _constant(cx, mesh.vertex)
        corners = _gather(cx, table, row, 3)
        _release(cx, table)
        corner = cx.binary('scale', row, 3.)
        cx.release(row)
        for column in (1, 2):
            hit = _issue(cx, 'same', cx.temp(*vertex.shape), corners.cols(column), vertex)
            cx.issue('scale', hit, hit, float(column))
            cx.issue('add', corner, corner, hit)
            cx.release(hit)
        cx.release(corners)
        named = _gather(cx, canon, corner)
        cx.release(corner)
        has = cx.binary('ge', face, 0.)
        cx.issue('copy_if', slot, named, has)
        _release(cx, named, has)
    key = _gather(cx, keys, slot)
    same = _issue(cx, 'same', key, key, wanted)
    found = cx.binary('mul', same.cols(0), same.cols(1))
    cx.release(same)
    live = _below(cx, slot, count)
    cx.issue('mul', found, found, live)
    cx.release(live)
    return slot, found


def _fan_labels(cx, mesh, live):
    """The fan label of every corner: the lowest corner reachable from it over live hinges, around its vertex.

    Each link column names, for each corner, the corner across one of its edges when that edge's hinge is live,
    else the corner itself. Each round takes the lower label across each link column in turn; the largest fan is
    a path of at most ``rounds + 1`` corners, so the labels then hold the lowest corner of each component, the
    fixed point the tear topology's dense labels (``cloth_tear_topology``) reach."""
    labels = _index(cx, mesh.corners)
    links = []
    for neighbor, edge in mesh.links:
        link = _static(cx, neighbor)
        table = _static(cx, edge)
        closed = _gather(cx, live, table)
        cx.release(table)
        cx.issue('lt', closed, closed, .5)
        cx.issue('copy_if', link, labels, closed)
        cx.release(closed)
        links.append(link)
    for _ in range(mesh.rounds):
        for link in links:
            other = _gather(cx, labels, link)
            _issue(cx, 'minimum', labels, labels, other)
            cx.release(other)
    _release(cx, *links)
    return labels


def _claims(cx, mesh, labels):
    """1.0 at the root (the lowest corner) of each fan component that is not its vertex's first: a new slot."""
    claim = _index(cx, mesh.corners)
    _issue(cx, 'same', claim, labels, claim)
    extra = _static(cx, mesh.first)
    cx.issue('greater', extra, labels, extra)
    cx.issue('mul', claim, claim, extra)
    cx.release(extra)
    return claim


def _restore_fans(cx, mesh, live):
    """``(count, canon, keys, present)``: the canonical topology of the material with the hinges ``live`` (H, 1)
    released (None: none), as the tear-topology replay makes it. ``count`` is the node count, ``canon`` the
    canonical slot of each corner (3F, 1; None without faces), ``keys`` the key (material vertex, lowest face)
    of each canonical slot (C, 2; -1 past the count) and ``present`` 1.0 for the slots below the count."""
    vertices, capacity = mesh.vertices, mesh.capacity
    count = cx.temp(1, 1)
    cx.issue('fill', count, count, float(vertices))
    keys = cx.temp(capacity, 2)
    cx.issue('fill', keys, keys, -1.)
    if vertices:
        static = _static(cx, mesh.keys)
        pairs = _issue(cx, 'reshape', cx.temp(vertices, 2), static)
        cx.release(static)
        cx.issue('copy', keys.rows(0, vertices), pairs)
        cx.release(pairs)
    spare = capacity - vertices
    if live is None or not mesh.corners:
        canon = _static(cx, mesh.vertex) if mesh.corners else None
        return count, canon, keys, _below(cx, _index(cx, capacity), count)
    labels = _fan_labels(cx, mesh, live)
    claim = _claims(cx, mesh, labels)
    required = _issue(cx, 'total', cx.temp(1, 1), claim)
    cx.issue('add', count, count, required)
    cx.release(required)
    # the claimed fan keys, in (first corner at the vertex, root corner) order, take the new slots in turn
    table = _static(cx, mesh.order)
    ordered = _gather(cx, claim, table)
    _release(cx, table, claim)
    ranked = _exclusive(cx, ordered)
    cx.release(ordered)
    table = _static(cx, mesh.place)
    rank = _gather(cx, ranked, table)
    _release(cx, table, ranked)
    if spare:
        # each new slot's key: the vertex and face of the claimed root of its rank
        claim = _claims(cx, mesh, labels)
        numbered = cx.binary('offset', rank, 1.)
        cx.issue('mul', numbered, numbered, claim)
        cx.issue('offset', numbered, numbered, -1.)
        cx.release(claim)
        wanted = _index(cx, spare)
        root, hit = _find(cx, numbered, wanted)
        _release(cx, numbered, wanted)
        block = keys.rows(vertices, spare)
        for column, values in enumerate((mesh.vertex, mesh.face)):
            table = _static(cx, values)
            value = _gather(cx, table, root)
            cx.release(table)
            cx.issue('copy_if', block.cols(column), value, hit)
            cx.release(value)
        _release(cx, root, hit)
    new = _gather(cx, rank, labels)
    cx.release(rank)
    cx.issue('offset', new, new, float(vertices))
    extra = _static(cx, mesh.first)
    cx.issue('greater', extra, labels, extra)
    cx.release(labels)
    canon = _static(cx, mesh.vertex)
    cx.issue('copy_if', canon, new, extra)
    _release(cx, new, extra)
    return count, canon, keys, _below(cx, _index(cx, capacity), count)


def _whole_field(cx, data, name):
    """A field of the restore's state as a whole tile."""
    value = data[name]
    return _load(cx, value) if isinstance(value, Table) else value


_GROUPS = (('face', 'face_id', ('faces', 'boundary', *_FACE)), ('hinge', 'hinge_id', ('hinges', 'active',
                                                                                    'rest_angle')),
           ('seam', 'seam_id', ('seam_edges', 'seam_active', 'seam_damage')))


def _expected(cx, mesh, name, ids, canon, node, live, side):
    """The stored references ``name`` (faces, boundary, hinges or seam edges) of the stored rows whose material
    elements are ``ids`` (m, 1, in range): the node slot (``node``, canonical slot -> stored slot) of each
    endpoint's canonical slot (``canon``), the hinges of released ones 0; the boundary flags of each face's
    edges (``side``, ``_boundary_flags``)."""
    rows = ids.shape[0]
    if name == 'boundary':
        return _gather(cx, side, ids, 3)
    corners = {'faces': None, 'hinges': mesh.hinge_corners, 'seam_edges': mesh.seam_corners}[name]
    width = 3 if corners is None else 4
    if corners is None:
        picked = _gather(cx, canon, ids, 3)
        slots = _flat(cx, picked)
        cx.release(picked)
    else:
        table = _constant(cx, corners)
        picked = _gather(cx, table, ids, 4)
        _release(cx, table)
        flat = _flat(cx, picked)
        cx.release(picked)
        slots = _gather(cx, canon, flat)
        cx.release(flat)
    value = _gather(cx, node, slots)
    cx.release(slots)
    result = _issue(cx, 'reshape', cx.temp(rows, width), value)
    cx.release(value)
    if name == 'hinges' and live is not None:
        alive = _gather(cx, live, ids)
        kept = _choose(cx, alive, result, 0.)
        _release(cx, alive, result)
        result = kept
    return result


def _boundary_flags(cx, mesh, live):
    """(3F, 1): the boundary flag of the edge each corner starts: 0.0 on a live hinge, else 1.0."""
    hinges = 0 if live is None else live.shape[0]
    flags = cx.temp(hinges + 1, 1)
    cx.issue('fill', flags, flags, 1.)
    if hinges:
        cx.issue('lt', flags.rows(0, hinges), live, .5)
    table = _static(cx, mesh.side)
    side = _gather(cx, flags, table)
    _release(cx, flags, table)
    return side


def _restore_verify(cx, mesh, data, chunk, reset=None):
    """Check one state (``data``: field name -> table) against the replay of its releases.

    Returns {valid, order, position, count, canon, keys, present, live, node, side}: ``order[group]`` the
    material element of each stored row (in range), ``position[group]`` the stored row of each material element,
    ``node`` the stored slot of each canonical slot; the rest as ``_restore_fans``. ``reset`` (1, 1), when
    given, replays no release where it is 1.0."""
    borrowed = set(range(len(cx.shapes))) - cx.free
    valid = cx.temp(1, 1)
    cx.issue('fill', valid, valid, 1.)
    order, position = {}, {}
    live = None
    for group, identity, _ in _GROUPS:
        if identity not in data:
            continue
        ids = _whole_field(cx, data, identity)
        wanted = _index(cx, ids.shape[0])
        slot, found = _find(cx, ids, wanted)
        cx.release(wanted)
        _all(cx, valid, found)
        cx.release(found)
        order[group] = _clamp(cx, ids, ids.shape[0])
        _release(cx, ids if isinstance(data[identity], Table) else None)
        position[group] = slot
        if group == 'hinge':
            active = _whole_field(cx, data, 'active')
            live = _gather(cx, active, slot)
            if reset is not None:
                ones = cx.binary('fill', live, 1.)
                _issue(cx, 'commit', live, ones, reset)
                cx.release(ones)
            dead = cx.binary('lt', active, .5)
            _release(cx, active if isinstance(data['active'], Table) else None)
            angle = _whole_field(cx, data, 'rest_angle')
            kept = cx.select(dead, angle, 0.)
            _release(cx, dead, angle if isinstance(data['rest_angle'], Table) else None)
            _zero(cx, valid, kept)
            cx.release(kept)
        if group == 'seam':
            stored = _whole_field(cx, data, 'seam_active')
            active = _gather(cx, stored, slot)
            _release(cx, stored if isinstance(data['seam_active'], Table) else None)
            base = _whole_field(cx, data, 'base_seam_active')
            masked = cx.binary('mul', active, base)
            _same(cx, valid, active, masked)
            _release(cx, active, masked, base if isinstance(data['base_seam_active'], Table) else None)
    count, canon, keys, present = _restore_fans(cx, mesh, live)
    kept = [valid, live, count, canon, keys, present, *order.values(), *position.values()]
    capacity = mesh.capacity
    fits = cx.binary('le', count, float(capacity))
    cx.issue('mul', valid, valid, fits)
    cx.release(fits)
    stored = _whole_field(cx, data, 'count')
    _same(cx, valid, count, stored)
    _release(cx, stored if isinstance(data['count'], Table) else None)
    # every live stored key is a live canonical key, and every live canonical key is stored once
    stored = _whole_field(cx, data, 'node_id')
    wanted = _choose(cx, present, stored, -2.)
    _release(cx, stored if isinstance(data['node_id'], Table) else None)
    slot, found = _canonical(cx, mesh, wanted, canon, keys, count)
    cx.release(wanted)
    missing = cx.binary('sub', present, found)
    _zero(cx, valid, missing)
    cx.release(missing)
    owned = cx.select(found, slot, -1.)
    _release(cx, slot, found)
    wanted = _index(cx, capacity)
    node, hit = _find(cx, owned, wanted)
    _release(cx, owned, wanted)
    cx.issue('mul', hit, hit, present)
    cx.issue('sub', hit, present, hit)
    _zero(cx, valid, hit)
    cx.release(hit)
    kept.append(node)
    side = _boundary_flags(cx, mesh, live) if mesh.corners else None
    kept.append(side)
    for group, identity, names in _GROUPS:
        if identity not in data:
            continue
        references = [name for name in names if name in ('faces', 'boundary', 'hinges', 'seam_edges')]
        for start, rows in _chunks(order[group].shape[0], chunk):
            ids = order[group].rows(start, rows)
            for name in references:
                expected = _expected(cx, mesh, name, ids, canon, node, live, side)
                actual = _rows(cx, data[name], start, rows)
                _same(cx, valid, actual, expected)
                _release(cx, expected, actual if isinstance(data[name], Table) else None)
    _release_except(cx, borrowed, *kept)
    return dict(valid=valid, order=order, position=position, count=count, canon=canon, keys=keys,
                present=present, live=live, node=node, side=side)


def _restore_assign(cx, mesh, old, keys, present, canon, count):
    """The destination slot of each canonical slot: a live destination slot that holds its key keeps it, the
    rest pair up by rank (``_exclusive``) with the live destination slots that hold no live key. ``old`` is
    the destination's stored keys, -2 past its count."""
    capacity = mesh.capacity
    wanted = _choose(cx, present, old, -2.)
    slot, kept = _canonical(cx, mesh, wanted, canon, keys, count)
    cx.release(wanted)
    owned = cx.select(kept, slot, -1.)
    cx.release(slot)
    numbers = _index(cx, capacity)
    position, hit = _find(cx, owned, numbers)
    _release(cx, owned, numbers)
    missing = cx.binary('mul', hit, present)
    cx.issue('sub', missing, present, missing)
    empty = cx.binary('sub', present, kept)
    cx.release(kept)
    ranks = []
    for flags, marker in ((missing, -1.), (empty, -2.)):
        total = cx.binary('copy', flags)
        rank = _exclusive(cx, total)
        numbered = cx.select(flags, rank, marker)
        _release(cx, total, rank, flags)
        ranks.append(numbered)
    needed, free = ranks
    node, _ = _find(cx, free, needed)
    _release(cx, free, needed, _)
    cx.issue('copy_if', node, position, hit)
    _release(cx, position, hit)
    return node


def _restore(cx, mesh, chunk):
    """The restore transaction over tables in HBM: {output name: table or tile}, in ``BINDING.writes`` order."""
    fields = cx.fields
    target = {name: fields[name] for name in _STATE if name in fields}
    source = {name: fields['src_' + name] for name in target}
    for name, value in fields.items():
        if name.startswith('base_'):
            target[name] = source[name] = value
    borrowed = set(range(len(cx.shapes))) - cx.free
    reset = _whole_field(cx, fields, 'reset')
    old = _restore_verify(cx, mesh, target, chunk)
    _release_except(cx, borrowed, reset, old['valid'], old['present'], *old['order'].values())
    new = _restore_verify(cx, mesh, source, chunk, reset)
    good = new['valid']
    cx.issue('copy_if', good, reset, reset)
    accepted = cx.binary('mul', old['valid'], good)
    selected = _whole_field(cx, fields, 'selected')
    cx.issue('mul', accepted, accepted, selected)
    count, canon, keys, present, live = (new[name] for name in ('count', 'canon', 'keys', 'present', 'live'))
    kept = (reset, accepted, count, canon, keys, present, live, new['node'], new['side'], old['present'],
            *old['order'].values(), *new['position'].values())
    _release_except(cx, borrowed, *kept)
    stored = _whole_field(cx, target, 'node_id')
    previous = _choose(cx, old['present'], stored, -2.)
    node = _restore_assign(cx, mesh, previous, keys, present, canon, count)
    _release_except(cx, borrowed, node, *kept)
    capacity = mesh.capacity
    # canonical slot of each destination slot
    owned = cx.select(present, node, -1.)
    owner, _ = _find(cx, owned, _index(cx, capacity))
    _release_except(cx, borrowed, node, owner, *kept)
    integers = set(BINDING.writes) - set(_REAL)
    outputs = {}

    def write(name, start, value, total):
        # the destination's rows where the restore is not accepted; written at once, so no block is held
        rows, width = value.shape
        if name not in outputs:
            outputs[name] = _output(cx, total, width, name in integers)
        kept = _rows(cx, target[name], start, rows)
        if not isinstance(target[name], Table):
            kept = cx.binary('copy', kept)
        _issue(cx, 'commit', kept, value, accepted)
        _store(cx, outputs[name], start, kept)
        _release(cx, kept, value)

    for start, rows in _chunks(capacity, chunk):
        part = owner.rows(start, rows)
        live_slot = present.rows(start, rows)
        key = _gather(cx, keys, part)
        write('node_id', start, _choose(cx, live_slot, key, -1.), capacity)
        cx.release(key)
        origin = _gather(cx, new['node'], part)
        for name in _NODE:
            migrated = _gather(cx, source[name], origin)
            initial = _gather(cx, fields['base_' + name], part)
            _issue(cx, 'commit', migrated, initial, reset)
            write(name, start, _choose(cx, live_slot, migrated, 0.), capacity)
            _release(cx, migrated, initial)
        cx.release(origin)
    outputs['count'] = _choose(cx, accepted, count, _whole_field(cx, target, 'count'))
    for group, identity, names in _GROUPS:
        if identity not in target:
            continue
        ids = old['order'][group]
        total = ids.shape[0]
        for start, rows in _chunks(total, chunk):
            part = ids.rows(start, rows)
            same = _rows(cx, target[identity], start, rows)
            if not isinstance(target[identity], Table):
                same = cx.binary('copy', same)
            write(identity, start, same, total)
            origin = _gather(cx, new['position'][group], part)
            for name in names:
                if name in ('faces', 'boundary', 'hinges', 'seam_edges'):
                    write(name, start, _expected(cx, mesh, name, part, canon, node, live, new['side']), total)
                    continue
                value = _gather(cx, source[name], origin)
                if 'base_' + name in fields:
                    initial = _gather(cx, fields['base_' + name], part)
                else:
                    initial = cx.binary('fill', value, float(name == 'active'))
                _issue(cx, 'commit', value, initial, reset)
                cx.release(initial)
                write(name, start, value, total)
            cx.release(origin)
    outputs = {name: outputs[name] for name in _STATE if name in outputs}
    outputs['accepted'] = accepted
    return outputs


def _table_program(segment, groups, specs, compute, integers, block=None):
    """``_program`` with its two packed inputs left in HBM: each field of ``specs`` is a ``Table`` over them
    (``cx.fields``), read whole or a block at a time, and ``compute(cx)`` may return outputs written to HBM
    (``_output``) as well as tiles. ``block`` is ``cx.block``."""
    cx = _conv.Context(groups)
    cx.block = block
    ports = [_hbm(cx, ('input', index)) for index in range(2)]
    offsets = [0, 0]
    for name, (rows, width, integer) in specs.items():
        cx.fields[name] = Table(ports[integer], offsets[integer], rows, width, integer)
        offsets[integer] += rows * width
    outputs = compute(cx)
    results = []
    for name, value in outputs.items():
        if isinstance(value, _conv.Tile):
            dtype = nl.int32 if name in integers else nl.float32
            if cx.dtypes[value.slot] != dtype:
                converted = cx.temp(*value.shape, dtype)
                cx.issue('copy', converted, value)
                value = converted
            cx.instructions['DMA'] += 1
        results.append(value)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')
    entries, shapes, types, ops = tuple(cx.hbm), tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    plan = tuple(('table', value.source) if isinstance(value, Table) else ('tile', value.slot)
                 for value in results)

    @nki.jit
    def kernel(reals, indices):
        tensors = _hbm_tensors(entries, (reals, indices), groups)
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        _execute_ops(slots, ops, tensors)
        returned = []
        for kind, index in plan:
            if kind == 'table':
                returned.append(tensors[index])
            else:
                out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
                nisa.dma_copy(dst=out, src=slots[index])
                returned.append(out)
        return tuple(returned)

    return _conv.Kernel(segment, BINDING.reads, tuple(outputs), groups, cx.instructions, cx.slot_bytes, kernel,
                        ((128, groups, offsets[0], 1), (128, groups, offsets[1], 1)), (np.float32, np.int32))


def _restore_program(model, G, layout):
    """The restore kernel of one layout (``_fit``): its two packed inputs stay in HBM (``_table_program``)."""
    chunk, block = layout
    mesh = _mesh(model)
    result = _table_program(BINDING.segment, G, _specs(model), lambda cx: _restore(cx, mesh, chunk),
                            set(BINDING.writes) - set(_REAL), block)
    result.cloth_layout = layout
    return result


def emit(cx, model, chunk=None):
    """The restore transaction of ``model`` on the fields of ``cx`` (tiles or tables in HBM)."""
    return _restore(cx, _mesh(model), chunk)


def build(m, G=1):
    """The restore kernel of a binding: the first layout of ``_CHUNKS`` that fits one partition (``_fit``), else
    the restore as a sequence of leaf kernels (``_leaves``, a ``LocalPlan``)."""
    if isinstance(m, Bound):
        return m.cache((__name__, G), lambda: build(m.model, G))
    try:
        return _fit(lambda layout: _restore_program(m, G, layout))
    except _conv.CapacityError:
        return _leaves(m, G)


def _pack(specs, values, size):
    ports = [[], []]
    for name, (rows, width, integer) in specs.items():
        value = np.asarray(values[name])
        if value.shape[0] != size or value.size != size * rows * width:
            raise ValueError(f'incompatible {name} shape')
        if integer:
            if value.dtype.kind not in 'biu' or (value.size and (value.min() < -2**24 or value.max() > 2**24)):
                raise ValueError(f'invalid integer port {name}')
        elif value.dtype != np.float32:
            raise TypeError(f'expected float32 {name}')
        ports[integer].append(value.reshape(size, rows * width))
    return SimpleNamespace(nenv=size, reals=np.concatenate(ports[0], axis=1),
                           indices=np.concatenate(ports[1], axis=1, dtype=np.int32))


def _slots(ids, keys):
    if not isinstance(keys, np.ndarray) and any(isinstance(key, (bool, np.bool_)) for key in keys):
        raise ValueError('boolean environment ID')
    ids, keys = np.asarray(ids), np.asarray(keys)
    for vector in (ids, keys):
        if vector.ndim != 1 or (vector.size and (vector.dtype.kind not in 'iu' or vector.min() < 0)):
            raise ValueError('expected nonnegative integer environment IDs')
    lookup = {key: slot for slot, key in enumerate(ids)}
    if len(lookup) != len(ids) or any(key not in lookup for key in keys):
        raise ValueError('duplicate or unknown environment')
    return np.array([lookup[key] for key in keys], int)


def prepare(model, target, dst_ids, source=None, src_ids=None):
    """Only route environment rows. All material and slot identities remain runtime inputs."""
    if isinstance(model, Bound):
        model = model.model
    size = len(target.env_id)
    dst = _slots(target.env_id, dst_ids)
    if len(np.unique(dst)) != len(dst) or (source is None and src_ids is not None):
        raise ValueError('invalid restore request')
    values = {name: getattr(target, name) for name in _STATE}
    selected = np.zeros(size, bool)
    selected[dst] = True
    values.update(selected=selected, reset=selected if source is None else np.zeros(size, bool))
    if source is not None:
        src = _slots(source.env_id, dst_ids if src_ids is None else src_ids)
        if len(src) != len(dst):
            raise ValueError('mismatched environment counts')
    for name in _STATE:
        routed = values[name].copy()
        if source is not None:
            raw = getattr(source, name)
            if raw.shape != (len(source.env_id), *routed.shape[1:]) or raw.dtype != routed.dtype:
                raise ValueError(f'incompatible source {name}')
            routed[dst] = raw[src]
        values['src_' + name] = routed
    base = model.initial
    for name in (*_NODE, 'plastic_stretch', 'rest_angle', 'seam_active'):
        field = getattr(base, name)
        values['base_' + name] = np.broadcast_to(field, (size, *field.shape))
    packed = _pack(_specs(model), values, size)
    return _Data(size, np.float32, reals=packed.reals, indices=packed.indices, accepted=np.zeros(size, bool),
                 **{name: values[name] for name in _STATE})


def _run(program, data, launch):
    if isinstance(program, _Leaves):
        return program.run.values(data, launch)
    chunks = {name: [] for name in program.writes}
    for args in program.batches(data):
        outputs = program.simulate_batch(*args) if launch is None else launch(program, *args)
        for name, output in zip(program.writes, outputs, strict=True):
            chunks[name].append(output.reshape(-1, *output.shape[2:]))
    return {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}


def _unpack(batch, values):
    fields = dict(batch._asdict())
    for name, original in fields.items():
        if name not in values:
            fields[name] = original.copy()
        else:
            fields[name] = values[name].reshape(original.shape).astype(original.dtype)
    return type(batch)(**fields)


def restore(model, target, dst_ids, source=None, src_ids=None, *, program=None, launch=None):
    """Return a private snapshot and a per-environment commit mask (false also for unselected rows)."""
    data = prepare(model, target, dst_ids, source, src_ids)
    if not data.nenv:
        return _unpack(target, {}), np.zeros(0, bool)
    if program is None and launch is None:
        bound = model if isinstance(model, Bound) else Bound(model)
        result, _ = _conv.run_segment(bound, data, BINDING.segment)
        return _unpack(target, {name: getattr(result, name) for name in _STATE}), result.accepted
    values = _run(build(model) if program is None else program, data, launch)
    return _unpack(target, values), values['accepted'].reshape(-1).astype(bool)


# The restore as leaves. A sheet whose restore kernel fits no layout of ``_CHUNKS`` (above 21 x 21 vertices) runs
# the same transaction as a sequence of leaf kernels (``_leaves``) that pass their intermediate columns through
# device memory, as the resident cloth step does: every column of a corner, face or hinge (``canon``, the fan
# labels, the ranks, the slots of each identity, ``live``, ``side``) is a table in HBM, read and written a block
# of ``chunk`` rows at a time, and gathered from a block of ``block`` rows at a time (``_gather_blocks``); only
# columns of the node capacity are held whole. Each leaf computes values of the single kernel, so the outputs are
# its bits and the reference's:
# - ids: the slot of each material face, hinge and seam (a blocked search, ``_search``), ``live`` and the checks of
#   the identities, the released hinges and the seams (``_restore_verify``);
# - labels: the fan labels, one leaf per round. A round takes, for every corner, the lowest of its label and the
#   labels across each live link of the round before. A fan of k corners is a path or cycle of at most k - 1
#   links, so ``mesh.rounds`` rounds reach the lowest corner of every component: the fixed point
#   ``_fan_labels`` reaches (it takes the link columns in turn within a round, which only reaches it sooner);
# - rank: the claimed fan roots in fan-key order, ranked by an exclusive prefix sum a block at a time with the
#   running total carried, and the node count;
# - canon: the canonical slot of each corner, the boundary flag of each corner (``side``) and the keys of the
#   new slots;
# - node: the stored slot of each canonical slot and the checks of the stored keys and count;
# - refs: the checks of the stored faces, boundaries, hinges and seam edges;
# - the two verifications (destination, source) are followed by assign (the destination slot of each canonical
#   slot and the commit mask), nodes (the node fields) and one leaf per group (its fields).
_LEAF_LAYOUTS = ((2048, 4096), (1024, 4096), (1024, 2048), (512, 2048), (512, 1024), (256, 1024), (256, 512),
                 (128, 512), (128, 256))
_REFERENCES = ('faces', 'boundary', 'hinges', 'seam_edges')


def _spans(count, size):
    """``(start, rows)`` blocks of at most ``size`` rows that do not overlap."""
    return tuple((start, min(size, count - start)) for start in range(0, count, size))


def _search(cx, blocks, wanted):
    """``(position, hit)``: the first position of each value of ``wanted`` (m, 1) in a column given a block at a
    time, as ``_find`` gives it for the whole column (0 where absent; 1.0 where found). ``blocks`` is a sequence of
    ``(start, length, make)``: ``make()`` returns ``(tile, release)``, the column's rows ``start`` on. A value is
    taken from the first block that holds it, at its first position there: its first position in the column."""
    position = hit = None
    for start, _, make in blocks:
        data, owned = make()
        local, found = _find(cx, data, wanted)
        if owned:
            cx.release(data)
        if position is None:
            if start:
                cx.issue('offset', local, local, float(start))
            position, hit = local, found
            continue
        fresh = cx.binary('lt', hit, .5)
        cx.issue('mul', fresh, fresh, found)
        if start:
            cx.issue('offset', local, local, float(start))
        _issue(cx, 'commit', position, local, fresh)
        cx.issue('add', hit, hit, fresh)
        _release(cx, local, found, fresh)
    return position, hit


def _table_blocks(cx, table, size):
    """The blocks of a column ``table`` (or tile) for ``_search``: rows of at most ``size`` (and ``_SEARCH``)."""
    if not isinstance(table, Table):
        return ((0, table.shape[0], lambda: (table, False)),)
    size = min(size or table.rows, _SEARCH)
    return tuple((start, rows, partial(lambda start, rows: (_load(cx, table, start, rows), True), start, rows))
                 for start, rows in _chunks(table.rows, size))


def _column(cx, rows, start, count):
    """Rows ``start`` to ``start + count - 1`` of ``rows`` (a tile or table) as a new tile."""
    if isinstance(rows, Table):
        return _load(cx, rows, start, count)
    return cx.binary('copy', rows.rows(start, count))


def _below_rows(cx, start, rows, count):
    """1.0 for the slots ``start`` to ``start + rows - 1`` below ``count`` (1, 1), else 0.0."""
    slots = _index(cx, rows)
    if start:
        cx.issue('offset', slots, slots, float(start))
    result = _below(cx, slots, count)
    cx.release(slots)
    return result


def _owned(cx, mesh, chunk, wanted, canon, keys, count):
    """``(owned, found)``, whole tiles (C, 1): the canonical slot (``_canonical``) of each stored key, -1 and 0.0
    where none is. ``wanted(start, rows)`` gives the stored keys of slots ``start`` on, -2 where a slot is unused;
    the lookups run ``chunk`` slots at a time."""
    capacity = mesh.capacity
    owned, found = cx.temp(capacity, 1), cx.temp(capacity, 1)
    for start, rows in _chunks(capacity, chunk):
        borrowed = set(range(len(cx.shapes))) - cx.free
        slot, hit = _canonical(cx, mesh, wanted(start, rows), canon, keys, count)
        cx.issue('copy', found.rows(start, rows), hit)
        value = cx.select(hit, slot, -1.)
        cx.issue('copy', owned.rows(start, rows), value)
        _release_except(cx, borrowed)
    return owned, found


def _keys_table(cx, mesh, keys):
    """The canonical keys (C, 2) as a table: the table ``keys`` or, without a released hinge, the static keys (-1
    past the vertices) among the kernel's constants."""
    if keys is not None:
        return keys
    values = np.full((mesh.capacity, 2), -1, np.float32)
    values[:mesh.vertices] = mesh.keys.reshape(-1, 2)
    return Table(_hbm(cx, ('constant', values.reshape(-1))), 0, mesh.capacity, 2)


def _keys_tile(cx, mesh, keys):
    """The canonical keys (C, 2) as a tile: the table ``keys`` or, without a released hinge, the static keys."""
    if keys is not None:
        return _load(cx, keys)
    tile = cx.temp(mesh.capacity, 2)
    cx.issue('fill', tile, tile, -1.)
    if mesh.vertices:
        static = _static(cx, mesh.keys)
        pairs = _issue(cx, 'reshape', cx.temp(mesh.vertices, 2), static)
        cx.issue('copy', tile.rows(0, mesh.vertices), pairs)
        _release(cx, static, pairs)
    return tile


def _count_tile(cx, mesh, count):
    if count is not None:
        return _load(cx, count)
    tile = cx.temp(1, 1)
    cx.issue('fill', tile, tile, float(mesh.vertices))
    return tile


def _leaf_ids(cx, mesh, chunk, side, prefix, reset):
    """The ids leaf of one state (``side`` '' or 'src_'): the slot of each material element, ``live`` and the checks
    of ``_restore_verify`` that read them."""
    fields = cx.fields
    valid = cx.temp(1, 1)
    cx.issue('fill', valid, valid, 1.)
    flag = _load(cx, fields['reset']) if reset else None
    outputs = {}
    for group, identity, _ in _GROUPS:
        if side + identity not in fields:
            continue
        ids = fields[side + identity]
        total = ids.rows
        position = outputs[f'{prefix}_position_{group}'] = _output(cx, total, 1)
        if group == 'hinge':
            live_table = outputs[f'{prefix}_live'] = _output(cx, total, 1)
        for start, rows in _chunks(total, chunk):
            borrowed = set(range(len(cx.shapes))) - cx.free
            wanted = _index(cx, rows)
            if start:
                cx.issue('offset', wanted, wanted, float(start))
            slot, found = _search(cx, _table_blocks(cx, ids, _block(cx)), wanted)
            _all(cx, valid, found)
            _store(cx, position, start, slot)
            if group == 'hinge':
                live = _gather(cx, fields[side + 'active'], slot)
                if flag is not None:
                    ones = cx.binary('fill', live, 1.)
                    _issue(cx, 'commit', live, ones, flag)
                _store(cx, live_table, start, live)
            if group == 'seam':
                active = _gather(cx, fields[side + 'seam_active'], slot)
                base = _load(cx, fields['base_seam_active'], start, rows)
                masked = cx.binary('mul', active, base)
                _same(cx, valid, active, masked)
            _release_except(cx, borrowed)
        if group == 'hinge':
            for start, rows in _chunks(total, chunk):
                borrowed = set(range(len(cx.shapes))) - cx.free
                active = _load(cx, fields[side + 'active'], start, rows)
                angle = _load(cx, fields[side + 'rest_angle'], start, rows)
                dead = cx.binary('lt', active, .5)
                kept = cx.select(dead, angle, 0.)
                _zero(cx, valid, kept)
                _release_except(cx, borrowed)
    outputs[f'{prefix}_valid'] = valid
    return outputs


def _leaf_labels(cx, mesh, chunk, prefix, first):
    """One round of fan labels (``_leaves``): the first round reads ``live`` and writes the link columns too."""
    fields = cx.fields
    outputs = {}
    labels = outputs[f'{prefix}_labels'] = _output(cx, mesh.corners, 1)
    if first:
        links = []
        for column in range(len(mesh.links)):
            links.append(_output(cx, mesh.corners, 1))
            outputs[f'{prefix}_link{column}'] = links[-1]
        statics = [(_constant(cx, neighbor), _constant(cx, edge)) for neighbor, edge in mesh.links]
    else:
        links = [fields[f'{prefix}_link{column}'] for column in range(len(mesh.links))]
    previous = None if first else fields[f'{prefix}_labels']
    for start, rows in _chunks(mesh.corners, chunk):
        borrowed = set(range(len(cx.shapes))) - cx.free
        if first:
            label = _index(cx, rows)
            if start:
                cx.issue('offset', label, label, float(start))
            own = cx.binary('copy', label)
            for (neighbor, edge), table in zip(statics, links, strict=True):
                link = _column(cx, neighbor, start, rows)
                hinge = _column(cx, edge, start, rows)
                closed = _gather(cx, fields[f'{prefix}_live'], hinge)
                cx.issue('lt', closed, closed, .5)
                cx.issue('copy_if', link, own, closed)
                _store(cx, table, start, link)
                _issue(cx, 'minimum', label, label, link)
        else:
            label = _load(cx, previous, start, rows)
            for table in links:
                link = _load(cx, table, start, rows)
                other = _gather(cx, previous, link)
                _issue(cx, 'minimum', label, label, other)
                _release(cx, link, other)
        _store(cx, labels, start, label)
        _release_except(cx, borrowed)
    return outputs


def _claimed(cx, mesh, labels, corners, firsts):
    """1.0 at the corners ``corners`` (a column tile) that root a fan other than their vertex's first (``_claims``),
    with ``labels`` the label table and ``firsts`` the first corner at the vertex of each."""
    label = _gather(cx, labels, corners)
    claim = _issue(cx, 'same', cx.temp(*label.shape), label, corners)
    extra = cx.binary('greater', label, firsts)
    cx.issue('mul', claim, claim, extra)
    _release(cx, label, extra)
    return claim


def _leaf_rank(cx, mesh, chunk, prefix):
    """The exclusive rank of each claimed fan root in fan-key order (``mesh.order``) and the node count."""
    labels = cx.fields[f'{prefix}_labels']
    ranked = _output(cx, mesh.corners, 1)
    order = _constant(cx, mesh.order)
    firsts = _constant(cx, mesh.first[mesh.order.astype(int)])
    carry = cx.temp(1, 1)
    cx.issue('fill', carry, carry, 0.)
    done = 0
    for start, rows in _chunks(mesh.corners, chunk):
        borrowed = set(range(len(cx.shapes))) - cx.free
        corners = _column(cx, order, start, rows)
        first = _column(cx, firsts, start, rows)
        values = _claimed(cx, mesh, labels, corners, first)
        rank = _exclusive(cx, values)
        # rows before ``done`` belong to the block before too (the last block moved back): the running total
        # counts them already
        repeated = done - start
        base = cx.binary('copy', carry)
        if repeated > 0:
            cx.issue('sub', base, base, values.rows(repeated - 1, 1))
        offset = _issue(cx, 'expand', cx.temp(rows, 1), base)
        cx.issue('add', rank, rank, offset)
        _store(cx, ranked, start, rank)
        cx.issue('copy', carry, base)
        cx.issue('add', carry, carry, values.rows(rows - 1, 1))
        done = start + rows
        _release_except(cx, borrowed, carry)
    count = cx.binary('offset', carry, float(mesh.vertices))
    return {f'{prefix}_ranked': ranked, f'{prefix}_count': count}


def _leaf_canon(cx, mesh, chunk, prefix):
    """The canonical slot and boundary flag of each corner and the keys of the canonical slots."""
    fields = cx.fields
    labels, ranked, live = (fields[f'{prefix}_{name}'] for name in ('labels', 'ranked', 'live'))
    canon, side = _output(cx, mesh.corners, 1), _output(cx, mesh.corners, 1)
    statics = {name: _constant(cx, getattr(mesh, name)) for name in ('first', 'place', 'vertex', 'side')}
    hinges = live.rows
    for start, rows in _chunks(mesh.corners, chunk):
        borrowed = set(range(len(cx.shapes))) - cx.free
        label = _load(cx, labels, start, rows)
        extra = cx.binary('greater', label, _column(cx, statics['first'], start, rows))
        place = _gather(cx, statics['place'], label)
        new = _gather(cx, ranked, place)
        cx.issue('offset', new, new, float(mesh.vertices))
        value = _column(cx, statics['vertex'], start, rows)
        cx.issue('copy_if', value, new, extra)
        _store(cx, canon, start, value)
        # _boundary_flags: 0.0 at a corner whose edge has a live hinge, else 1.0 (a boundary edge: hinge H)
        edge = _column(cx, statics['side'], start, rows)
        inner = cx.binary('lt', edge, float(hinges))
        safe = cx.select(inner, edge, 0.)
        flag = _gather(cx, live, safe)
        cx.issue('lt', flag, flag, .5)
        ones = cx.binary('fill', flag, 1.)
        outer = cx.binary('lt', inner, .5)
        _issue(cx, 'commit', flag, ones, outer)
        _store(cx, side, start, flag)
        _release_except(cx, borrowed)
    keys = _keys_tile(cx, mesh, None)
    spare = mesh.capacity - mesh.vertices
    if spare:
        # each new slot's key: the vertex and face of the claimed root of its rank (``_restore_fans``)
        def numbered(start, rows):
            corners = _index(cx, rows)
            if start:
                cx.issue('offset', corners, corners, float(start))
            claim = _claimed(cx, mesh, labels, corners, _column(cx, statics['first'], start, rows))
            place = _column(cx, statics['place'], start, rows)
            rank = _gather(cx, ranked, place)
            cx.issue('offset', rank, rank, 1.)
            cx.issue('mul', rank, rank, claim)
            cx.issue('offset', rank, rank, -1.)
            _release(cx, corners, claim, place)
            return rank, True

        wanted = _index(cx, spare)
        size = min(_block(cx) or mesh.corners, _SEARCH)
        blocks = tuple((start, rows, partial(numbered, start, rows)) for start, rows in _chunks(mesh.corners, size))
        root, hit = _search(cx, blocks, wanted)
        block = keys.rows(mesh.vertices, spare)
        for column, values in enumerate((mesh.vertex, mesh.face)):
            table = _constant(cx, values)
            value = _gather(cx, table, root)
            cx.issue('copy_if', block.cols(column), value, hit)
            _release(cx, table, value)
        _release(cx, wanted, root, hit)
    return {f'{prefix}_canon': canon, f'{prefix}_side': side, f'{prefix}_keys': keys}


def _leaf_node(cx, mesh, chunk, side, prefix, fans):
    """The stored slot of each canonical slot (``node``) and the checks of the stored count and keys."""
    fields = cx.fields
    valid = cx.binary('copy', _load(cx, fields[f'{prefix}_valid']))
    count = _count_tile(cx, mesh, fields[f'{prefix}_count'] if fans else None)
    canon = fields[f'{prefix}_canon'] if fans else (_constant(cx, mesh.vertex) if mesh.corners else None)
    keys = _keys_table(cx, mesh, fields[f'{prefix}_keys'] if fans else None)
    capacity = mesh.capacity
    fits = cx.binary('le', count, float(capacity))
    cx.issue('mul', valid, valid, fits)
    cx.release(fits)
    stored = _load(cx, fields[side + 'count'])
    _same(cx, valid, count, stored)
    cx.release(stored)

    def wanted(start, rows):
        present = _below_rows(cx, start, rows, count)
        return _choose(cx, present, _load(cx, fields[side + 'node_id'], start, rows), -2.)

    owned, found = _owned(cx, mesh, chunk, wanted, canon, keys, count)
    node = _output(cx, capacity, 1)
    for start, rows in _chunks(capacity, chunk):
        borrowed = set(range(len(cx.shapes))) - cx.free
        present = _below_rows(cx, start, rows, count)
        missing = cx.binary('sub', present, found.rows(start, rows))
        _zero(cx, valid, missing)
        wanted = _index(cx, rows)
        if start:
            cx.issue('offset', wanted, wanted, float(start))
        position, hit = _find(cx, owned, wanted)
        _store(cx, node, start, position)
        cx.issue('mul', hit, hit, present)
        cx.issue('sub', hit, present, hit)
        _zero(cx, valid, hit)
        _release_except(cx, borrowed)
    return {f'{prefix}_valid': valid, f'{prefix}_node': node}


def _leaf_refs(cx, mesh, chunk, side, prefix, fans):
    """The checks of the stored references (faces, boundaries, hinges, seam edges) of one state."""
    fields = cx.fields
    valid = cx.binary('copy', _load(cx, fields[f'{prefix}_valid']))
    canon = fields[f'{prefix}_canon'] if fans else (_constant(cx, mesh.vertex) if mesh.corners else None)
    flags = fields[f'{prefix}_side'] if fans else (_constant(cx, np.ones(mesh.corners)) if mesh.corners else None)
    live = fields.get(f'{prefix}_live')
    node = _load(cx, fields[f'{prefix}_node'])
    for _, identity, names in _GROUPS:
        if side + identity not in fields:
            continue
        ids = fields[side + identity]
        for start, rows in _chunks(ids.rows, chunk):
            borrowed = set(range(len(cx.shapes))) - cx.free
            order = _clamp(cx, _load(cx, ids, start, rows), ids.rows)
            for name in names:
                if name not in _REFERENCES:
                    continue
                expected = _expected(cx, mesh, name, order, canon, node, live, flags)
                actual = _load(cx, fields[side + name], start, rows)
                _same(cx, valid, actual, expected)
                _release(cx, expected, actual)
            _release_except(cx, borrowed)
    return {f'{prefix}_valid': valid}


def _leaf_assign(cx, mesh, chunk, fans):
    """The commit mask and the destination slot of each canonical slot (``_restore_assign``), and the canonical
    slot of each destination slot (``owner``). Only the columns ``_restore_assign`` searches are held whole; the
    rest are made a block of ``chunk`` slots at a time, and the ranks carry their running total over the blocks."""
    fields = cx.fields
    reset = _load(cx, fields['reset'])
    good = cx.binary('copy', _load(cx, fields['new_valid']))
    cx.issue('copy_if', good, reset, reset)
    accepted = cx.binary('mul', _load(cx, fields['old_valid']), good)
    cx.issue('mul', accepted, accepted, _load(cx, fields['selected']))
    capacity = mesh.capacity
    count = _count_tile(cx, mesh, fields['new_count'] if fans else None)
    old = _count_tile(cx, mesh, fields['old_count'] if fans else None)
    canon = fields['new_canon'] if fans else (_constant(cx, mesh.vertex) if mesh.corners else None)
    keys = _keys_table(cx, mesh, fields['new_keys'] if fans else None)

    def wanted(start, rows):
        # _restore: the destination's keys, -2 past its count; _restore_assign: -2 past the new count
        previous = _choose(cx, _below_rows(cx, start, rows, old), _load(cx, fields['node_id'], start, rows), -2.)
        return _choose(cx, _below_rows(cx, start, rows, count), previous, -2.)

    owned, kept = _owned(cx, mesh, chunk, wanted, canon, keys, count)
    position, hit, needed = (cx.temp(capacity, 1) for _ in range(3))
    carries = [cx.temp(1, 1) for _ in range(2)]
    for carry in carries:
        cx.issue('fill', carry, carry, 0.)
    free = kept
    for start, rows in _spans(capacity, chunk):
        borrowed = set(range(len(cx.shapes))) - cx.free
        present = _below_rows(cx, start, rows, count)
        numbers = _index(cx, rows)
        if start:
            cx.issue('offset', numbers, numbers, float(start))
        place, found = _find(cx, owned, numbers)
        cx.issue('copy', position.rows(start, rows), place)
        cx.issue('copy', hit.rows(start, rows), found)
        missing = cx.binary('mul', found, present)
        cx.issue('sub', missing, present, missing)
        empty = cx.binary('sub', present, kept.rows(start, rows))
        for flags, marker, target, carry in ((missing, -1., needed, carries[0]), (empty, -2., free, carries[1])):
            total = cx.binary('copy', flags)
            rank = _exclusive(cx, total)
            offset = _issue(cx, 'expand', cx.temp(rows, 1), carry)
            cx.issue('add', rank, rank, offset)
            cx.issue('add', carry, carry, total.rows(rows - 1, 1))
            numbered = cx.select(flags, rank, marker)
            cx.issue('copy', target.rows(start, rows), numbered)
        _release_except(cx, borrowed, *carries)
    cx.release(owned)
    outputs = {'accepted': accepted}
    node = cx.temp(capacity, 1)
    for start, rows in _chunks(capacity, chunk):
        borrowed = set(range(len(cx.shapes))) - cx.free
        value, _ = _find(cx, free, needed.rows(start, rows))
        cx.issue('copy_if', value, position.rows(start, rows), hit.rows(start, rows))
        cx.issue('copy', node.rows(start, rows), value)
        _release_except(cx, borrowed)
    outputs['dst_node'] = _output(cx, capacity, 1)
    _store(cx, outputs['dst_node'], 0, node)
    _release(cx, position, hit, needed, free)
    outputs['owner'] = _output(cx, capacity, 1)
    present = _below_rows(cx, 0, capacity, count)
    owned = cx.select(present, node, -1.)
    _release(cx, present, node)
    for start, rows in _chunks(capacity, chunk):
        borrowed = set(range(len(cx.shapes))) - cx.free
        numbers = _index(cx, rows)
        if start:
            cx.issue('offset', numbers, numbers, float(start))
        owner, _ = _find(cx, owned, numbers)
        _store(cx, outputs['owner'], start, owner)
        _release_except(cx, borrowed)
    return outputs


def _write(cx, outputs, target, accepted, integers, name, start, value, total):
    """``_restore``'s write: ``value`` where the restore is accepted, else the destination's rows."""
    rows, width = value.shape
    if name not in outputs:
        outputs[name] = _output(cx, total, width, name in integers)
    kept = _load(cx, target[name], start, rows)
    _issue(cx, 'commit', kept, value, accepted)
    _store(cx, outputs[name], start, kept)
    _release(cx, kept, value)


def _leaf_nodes(cx, mesh, chunk, fans):
    """The node fields and the count (``_restore``)."""
    fields = cx.fields
    integers = set(BINDING.writes) - set(_REAL)
    accepted, reset = _load(cx, fields['accepted']), _load(cx, fields['reset'])
    count = _count_tile(cx, mesh, fields['new_count'] if fans else None)
    keys = _keys_table(cx, mesh, fields['new_keys'] if fans else None)
    capacity = mesh.capacity
    outputs = {}
    write = partial(_write, cx, outputs, fields, accepted, integers)
    for start, rows in _chunks(capacity, chunk):
        borrowed = set(range(len(cx.shapes))) - cx.free
        part = _load(cx, fields['owner'], start, rows)
        slots = _index(cx, rows)
        if start:
            cx.issue('offset', slots, slots, float(start))
        live_slot = _below(cx, slots, count)
        key = _gather(cx, keys, part)
        write('node_id', start, _choose(cx, live_slot, key, -1.), capacity)
        origin = _gather(cx, fields['new_node'], part)
        for name in _NODE:
            migrated = _gather(cx, fields['src_' + name], origin)
            initial = _gather(cx, fields['base_' + name], part)
            _issue(cx, 'commit', migrated, initial, reset)
            write(name, start, _choose(cx, live_slot, migrated, 0.), capacity)
            _release(cx, migrated, initial)
        _release_except(cx, borrowed, accepted, reset, count)
    outputs['count'] = _choose(cx, accepted, count, _load(cx, fields['count']))
    return {name: outputs[name] for name in ('count', 'node_id', *_NODE) if name in outputs}


def _leaf_group(cx, mesh, chunk, fans, group):
    """The fields of one group (faces, hinges or seams) (``_restore``)."""
    fields = cx.fields
    integers = set(BINDING.writes) - set(_REAL)
    _, identity, names = next(item for item in _GROUPS if item[0] == group)
    accepted, reset = _load(cx, fields['accepted']), _load(cx, fields['reset'])
    canon = fields['new_canon'] if fans else (_constant(cx, mesh.vertex) if mesh.corners else None)
    flags = fields['new_side'] if fans else (_constant(cx, np.ones(mesh.corners)) if mesh.corners else None)
    live = fields.get('new_live')
    node = _load(cx, fields['dst_node'])
    ids = fields[identity]
    total = ids.rows
    outputs = {}
    write = partial(_write, cx, outputs, fields, accepted, integers)
    for start, rows in _chunks(total, chunk):
        borrowed = set(range(len(cx.shapes))) - cx.free
        part = _clamp(cx, _load(cx, ids, start, rows), total)
        write(identity, start, _load(cx, ids, start, rows), total)
        origin = _gather(cx, fields[f'new_position_{group}'], part)
        for name in names:
            if name in _REFERENCES:
                write(name, start, _expected(cx, mesh, name, part, canon, node, live, flags), total)
                continue
            value = _gather(cx, fields['src_' + name], origin)
            if 'base_' + name in fields:
                initial = _gather(cx, fields['base_' + name], part)
            else:
                initial = cx.binary('fill', value, float(name == 'active'))
            _issue(cx, 'commit', value, initial, reset)
            cx.release(initial)
            write(name, start, value, total)
        _release_except(cx, borrowed, accepted, reset, node)
    return {name: outputs[name] for name in (identity, *names) if name in outputs}


def _leaf_kernel(name, G, specs, extra, emit, layout):
    """One restore leaf: the packed ``reals`` and ``indices`` (``specs``, as ``_table_program`` reads them) and the
    intermediate columns ``extra`` {name: (rows, width, integer)}, all tables in HBM; ``emit(cx, chunk)`` returns
    {output: table or tile}."""
    chunk, block = layout
    cx = _conv.Context(G)
    cx.block = block
    ports = [_hbm(cx, ('input', index)) for index in range(2)]
    offsets = [0, 0]
    fields = {}
    for key, (rows, width, integer) in specs.items():
        fields[key] = Table(ports[integer], offsets[integer], rows, width, integer)
        offsets[integer] += rows * width
    for index, (key, (rows, width, integer)) in enumerate(extra.items()):
        fields[key] = Table(_hbm(cx, ('input', 2 + index)), 0, rows, width, integer)
    cx.fields = fields
    outputs = emit(cx, chunk)
    integers = set(BINDING.writes) - set(_REAL)
    results = []
    for key, value in outputs.items():
        if isinstance(value, _conv.Tile):
            dtype = nl.int32 if key in integers else nl.float32
            if cx.dtypes[value.slot] != dtype or value.ref()[1:] != (0, value.shape[0], 0, value.shape[1]):
                converted = cx.temp(*value.shape, dtype)
                cx.issue('copy', converted, value)
                value = converted
            cx.instructions['DMA'] += 1
        results.append(value)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'cloth_restore_{name}: {cx.slot_bytes} bytes per partition')
    count = 2 + len(extra)
    if count > 16:
        raise ValueError(f'cloth_restore_{name}: {count} inputs, the kernel takes at most 16')
    entries, shapes, types, ops = tuple(cx.hbm), tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    plan = tuple(('table', value.source) if isinstance(value, Table) else ('tile', value.slot) for value in results)

    @nki.jit
    def kernel(arg0, arg1, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None, arg8=None, arg9=None,
               arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14, arg15)
        tensors = _hbm_tensors(entries, args, G)
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        _execute_ops(slots, ops, tensors)
        returned = []
        for kind, index in plan:
            if kind == 'table':
                returned.append(tensors[index])
            else:
                out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
                nisa.dma_copy(dst=out, src=slots[index])
                returned.append(out)
        return tuple(returned)

    sizes = ((128, G, offsets[0], 1), (128, G, offsets[1], 1),
             *((128, G, rows, width) for rows, width, _ in extra.values()))
    dtypes = (np.float32, np.int32, *(np.int32 if integer else np.float32 for _, _, integer in extra.values()))
    result = _conv.Kernel('cloth_restore_' + name, tuple(f'arg{index}' for index in range(count)), tuple(outputs), G,
                          cx.instructions, cx.slot_bytes, kernel, sizes, dtypes,
                          input_names=('reals', 'indices', *extra))
    result.cloth_layout = layout
    result.cloth_outputs = {key: ((value.rows, value.width, value.integer) if isinstance(value, Table)
                                  else (value.shape[0], value.shape[1], key in integers))
                            for key, value in zip(outputs, results, strict=True)}
    return result


class _Sequence:
    """Run restore leaves on packed Data: each leaf launched on every physical batch of ``128 * G`` environments,
    its outputs kept on the host for the leaves after it."""

    def __init__(self, leaves, writes, G):
        self.leaves, self.writes, self.G = leaves, writes, G

    def values(self, data, launch):
        values = {'reals': data.reals, 'indices': data.indices}
        size = 128 * self.G
        for leaf in self.leaves:
            parts = {name: [] for name in leaf.writes}
            for start in range(0, data.nenv, size):
                rows = np.arange(start, start + size)
                rows[rows >= data.nenv] = 0
                args = tuple(np.ascontiguousarray(values[name][rows], dtype).reshape(shape)
                             for name, shape, dtype in zip(leaf.input_names, leaf.shapes, leaf.dtypes, strict=True))
                outputs = leaf.simulate_batch(*args) if launch is None else launch(leaf, *args)
                outputs = outputs if isinstance(outputs, tuple) else (outputs,)
                for name, output in zip(leaf.writes, outputs, strict=True):
                    parts[name].append(np.asarray(output).reshape(size, -1))
            for name, chunks in parts.items():
                values[name] = np.concatenate(chunks)[:data.nenv]
        return {name: values[name] for name in self.writes}

    def __call__(self, data, launch):
        values = self.values(data, launch)
        return data.replace(**{name: value.reshape(getattr(data, name).shape).astype(getattr(data, name).dtype)
                               for name, value in values.items()})


@dataclass(frozen=True)
class _Leaves(_conv.LocalPlan):
    """The restore of a large sheet as a sequence of leaf kernels (``_leaves``); ``run(data, launch)`` as a
    ``LocalPlan``."""

    leaves: tuple = ()
    writes: tuple = ()
    G: int = 1
    segment: str = BINDING.segment

    @property
    def sbuf_estimate(self):
        return max(leaf.sbuf_estimate for leaf in self.leaves)

    @property
    def instructions(self):
        total = {}
        for leaf in self.leaves:
            for key, count in leaf.instructions.items():
                total[key] = total.get(key, 0) + count
        return total


def _leaves(model, G=1, layouts=None):
    """The restore of ``model`` as leaf kernels (the comment above ``_LEAF_LAYOUTS``); each leaf takes the first
    layout of ``layouts`` that fits one partition."""
    mesh = _mesh(model)
    specs = _specs(model)
    fans = 'hinge_id' in specs and bool(mesh.corners)
    rounds = max(mesh.rounds, 1)
    layouts = _LEAF_LAYOUTS if layouts is None else layouts
    sizes = {}
    leaves = []

    def leaf(name, inputs, emit):
        kernel = _fit(lambda layout: _leaf_kernel(name, G, specs, {key: sizes[key] for key in inputs},
                                                  lambda cx, chunk: emit(cx, mesh, chunk), layout), layouts)
        sizes.update(kernel.cloth_outputs)
        leaves.append(kernel)

    for side, prefix in (('', 'old'), ('src_', 'new')):
        leaf(f'{prefix}_ids', (), partial(_leaf_ids, side=side, prefix=prefix, reset=prefix == 'new'))
        if fans:
            for round_ in range(rounds):
                inputs = ((f'{prefix}_live',) if not round_ else
                          (f'{prefix}_labels', *(f'{prefix}_link{column}' for column in range(len(mesh.links)))))
                leaf(f'{prefix}_labels{round_ + 1}', inputs, partial(_leaf_labels, prefix=prefix, first=not round_))
            leaf(f'{prefix}_rank', (f'{prefix}_labels',), partial(_leaf_rank, prefix=prefix))
            leaf(f'{prefix}_canon', tuple(f'{prefix}_{name}' for name in ('labels', 'ranked', 'live')),
                 partial(_leaf_canon, prefix=prefix))
        tables = tuple(f'{prefix}_{name}' for name in ('count', 'canon', 'keys')) if fans else ()
        leaf(f'{prefix}_node', (f'{prefix}_valid', *tables), partial(_leaf_node, side=side, prefix=prefix, fans=fans))
        tables = (*(f'{prefix}_{name}' for name in ('canon', 'side', 'live') if fans), f'{prefix}_node')
        leaf(f'{prefix}_refs', (f'{prefix}_valid', *tables), partial(_leaf_refs, side=side, prefix=prefix, fans=fans))
    tables = tuple(f'{prefix}_{name}' for prefix in ('old', 'new') for name in ('count',)) if fans else ()
    tables += ('new_canon', 'new_keys') if fans else ()
    leaf('assign', ('old_valid', 'new_valid', *tables), partial(_leaf_assign, fans=fans))
    leaf('nodes', ('accepted', 'owner', 'new_node', *(('new_count', 'new_keys') if fans else ())),
         partial(_leaf_nodes, fans=fans))
    for group, identity, _ in _GROUPS:
        if identity in specs:
            tables = ('new_canon', 'new_side', 'new_live') if fans else ()
            leaf(group + 's', ('accepted', 'dst_node', f'new_position_{group}', *tables),
                 partial(_leaf_group, fans=fans, group=group))
    produced = {name for leaf_ in leaves for name in leaf_.writes}
    writes = tuple(name for name in (*_STATE, 'accepted') if name in produced)
    return _Leaves(_Sequence(tuple(leaves), writes, G), tuple(leaves), writes, G)


_CREASE = ('yield_min', 'yield_max', 'stiffness', 'damping')
_SEAM = ('coordinate', 'stiffness', 'damping', 'strength', 'rate', 'dt', 'rest_gap')


def _load_specs(model):
    specs = _specs(model)
    names = ('node_id', 'position', 'velocity', 'fixed', 'hinge_id', 'hinges', 'active', 'rest_angle',
             'seam_id', 'seam_edges', 'seam_active', 'seam_damage')
    inputs = {name: specs[name] for name in names if name in specs}
    for group, params in (('hinge', _CREASE), ('seam', _SEAM)):
        if group + '_id' in inputs:
            rows = inputs[group + '_id'][0]
            for name in params:
                inputs[group + '_' + name] = (rows, {'coordinate': 2, 'rest_gap': 3}.get(name, 1), False)
    return inputs


# The loads the cloth step reads (``_emit_loads(keep=...)``), and the layouts a step build tries, in order, until
# its kernel fits a partition (``_fit``): ``(chunk, block)``, with ``chunk`` the elements (or nodes) a kernel
# evaluates at a time (None: all) and ``block`` the most rows it keeps of one table (None: every table in SBUF;
# else larger tables stay in HBM, ``Table``). Neither changes a value. A blocked layout costs instructions for
# each block of elements times each block of a table it gathers from, so the larger element blocks come first, with
# a smaller table block where that is what lets them fit.
_STEP_LOADS = ('hinge_force', 'hinge_rest_angle', 'hinge_node_force', 'seam_point_force', 'seam_active',
              'seam_damage', 'seam_node_force')
_RESIDENT = ((None, None), (256, None), (128, None), (64, None), (32, None), (16, None))
_CHUNKS = _RESIDENT + ((1024, 2048), (512, 4096), (512, 2048), (256, 4096), (256, 2048), (256, 1024), (128, 2048),
                       (128, 1024), (64, 1024), (64, 512), (32, 512), (32, 256), (16, 256))
_SUMS_CHUNK = 256


def _sums_layouts():
    """``_CHUNKS`` in the order the fan sums (``cloth_resident._sums``) try them: the layouts with tables in HBM and
    node chunks of more than ``_SUMS_CHUNK`` last. With its tables in HBM the leaf reads only the blocks its block
    schedule names (``_fan_schedule``), so a smaller node chunk reaches fewer of them; each chunk repeats the
    leaf's Vector work, so a smaller one costs instructions. On trn2 (2026-12-30) the 64 x 64 sums leaf took
    1,646 ms at (1024, 2048) without a schedule; with it 497 ms there, 315 ms at (512, 2048), 273 ms at (512, 1024),
    183 ms at (256, 1024), 148 ms at (128, 1024); (256, 2048) is the first of them that fits in SBUF and keeps the
    step under the instruction budget of ``tests/cloth/core/test_cloth_sheet_sizes.py``."""
    late = [layout for layout in _CHUNKS if layout[1] is not None and layout[0] > _SUMS_CHUNK]
    return (*(layout for layout in _CHUNKS if layout not in late), *late)


def _fit(build, layouts=None):
    """``build((chunk, block))`` with the first layout of ``layouts`` (``_CHUNKS``) whose kernel fits one
    partition; the last layout's ``CapacityError`` when none does."""
    layouts = _CHUNKS if layouts is None else layouts
    for layout in layouts:
        try:
            return build(layout)
        except _conv.CapacityError as error:
            failure = error
    chunk, block = layouts[-1]
    held = 'every table in SBUF' if block is None else f'tables of more than {block} rows in HBM'
    raise _conv.CapacityError(f'{failure} (evaluated {chunk} elements at a time with {held}, the smallest '
                              'layout the cloth step tries)') from failure


def _chunks(count, size):
    """``(start, rows)`` blocks of ``count`` element rows: one block when ``size`` is None or covers them, else
    blocks of ``size`` rows, the last moved back to end at ``count`` (it repeats rows of the one before), so every
    block has the same tile shapes and reuses the slots of the one before."""
    if size is None or count <= size:
        return ((0, count),)
    return tuple((start, size) for start in (*range(0, count - size, size), count - size))


def _blocks(cx, count, size, emit, store=None):
    """Run ``emit(start, rows)`` on each of ``_chunks(count, size)`` and assemble its outputs.

    ``emit`` returns {name: tile} with rows proportional to its block; each is copied into a tile over all
    ``count`` elements at the block's rows (a repeated row is written again with the same value), and every
    other tile the block made is released, so the blocks share their working slots. ``store(name, rows, width)``
    may return a kernel output in HBM (``_output``) for an output of ``rows`` x ``width`` in all: that output is
    written there a block at a time (``_store``) and returned as that table, never held whole."""
    blocks = _chunks(count, size)
    if len(blocks) == 1 and store is None:
        return emit(0, count)
    result = None
    for start, rows in blocks:
        borrowed = set(range(len(cx.shapes))) - cx.free
        outputs = emit(start, rows)
        if result is None:
            result = {}
            for name, tile in outputs.items():
                total = tile.shape[0] * count // rows
                table = None if store is None else store(name, total, tile.shape[1])
                result[name] = table if table is not None else cx.temp(total, tile.shape[1], cx.dtypes[tile.slot])
            borrowed |= {tile.slot for tile in result.values() if isinstance(tile, _conv.Tile)}
        for name, tile in outputs.items():
            scale = tile.shape[0] // rows
            if isinstance(result[name], Table):
                _store(cx, result[name], scale * start, tile)
            else:
                cx.issue('copy', result[name].rows(scale * start, scale * rows), tile)
        _release_except(cx, borrowed, *(tile for tile in result.values() if isinstance(tile, _conv.Tile)))
    return result


def _endpoints(cx, references):
    """The endpoint node slots of a (rows, k) slot table as one column: ``_flat`` of a tile, or the column view
    of a table in HBM (read a block at a time)."""
    return references.column() if isinstance(references, Table) else _flat(cx, references)


def _corner_major(cx, tile):
    """An (n, k) tile as one (k n, 1) float32 column, column j at rows j n to j n + n - 1: k copies."""
    count, width = tile.shape
    result = cx.temp(count * width, 1)
    for column in range(width):
        cx.issue('copy', result.rows(column * count, count), tile.cols(column))
    return result


def _corner_ends(cx, references, start, count):
    """The endpoint node slots of elements ``start`` to ``start + count - 1`` of a (rows, k) slot table (a tile or
    a table in HBM) as one column in endpoint-major order (``_corner_major``): endpoint j of element s at row
    j count + s, so the endpoints of one kind are a run of rows."""
    block = _rows(cx, references, start, count)
    ends = _corner_major(cx, block)
    _drop(cx, references, block)
    return ends


def _interleave(cx, tile, width):
    """A float32 tile of ``width`` endpoints per element in endpoint-major order (``_corner_ends``) in storage
    order: row j n + s to row s width + j, by ``width`` copies into an (n, width x columns) tile and one reshape
    (the same elements in the same order); no value changes. ``tile``, when a whole slot, is released."""
    rows, columns = tile.shape
    count = rows // width
    packed = cx.temp(count, width * columns)
    for column in range(width):
        cx.issue('copy', packed.cols(column * columns, columns), tile.rows(column * count, count))
    if tile.ref()[1:] == (0, *cx.shapes[tile.slot][2:3], 0, *cx.shapes[tile.slot][3:]):
        cx.release(tile)
    result = _flat(cx, packed, columns)
    cx.release(packed)
    return result


def _block_ends(cx, references, endpoints, start, count):
    """Endpoint rows of elements ``start`` to ``start + count - 1``: rows of ``endpoints`` (``_endpoints``), or
    a block of the table ``references`` flattened."""
    width = references.shape[1]
    if not isinstance(references, Table):
        return endpoints.rows(width * start, width * count)
    block = _load(cx, references, start, count)
    ends = _flat(cx, block)
    cx.release(block)
    return ends


def _load_pass(cx, model, keep=None, chunk=None, enable=None, store=None):
    """The element pass of ``_emit_loads``: crease history and seam damage of each hinge and seam, in storage order.

    Returns {group: (outputs, endpoints, ids)} for the groups (hinge, seam) the state has: the emitters' outputs
    over all elements (``_blocks``; ``keep`` as in ``_emit_loads``, the endpoint forces always kept), the
    endpoint node slots as one column (``_endpoints``) and the stored identities. Any state field may be a table
    in HBM. ``enable(part)``, given the material hinge of each hinge of a block, returns a 0/1 tile that scales
    the hinges' ``active``. ``store(group, name, rows, width)`` as ``_blocks``'s ``store``."""
    state = cx.fields
    passes = {}
    for group, params, references in (('hinge', _CREASE, 'hinges'), ('seam', _SEAM, 'seam_edges')):
        if references not in state:
            continue
        ids = state[group + '_id']
        endpoints = _endpoints(cx, state[references])

        def emit(start, count, group=group, params=params, ids=ids, references=references):
            part = _rows(cx, ids, start, count)
            # the four endpoints of each element as private nodes in endpoint-major order (``_corner_ends``): the
            # emitters read and sum each endpoint as one run of rows
            ends = _corner_ends(cx, state[references], start, count)
            # the gathers by one row tile from tables of one row count share their block masks (_gather_many)
            cx.fields = dict(zip(params, _gather_many(cx, [state[group + '_' + name] for name in params], part),
                                 strict=True))
            nodes = ('position', 'velocity', 'fixed') if group == 'hinge' else ('position', 'velocity')
            cx.fields.update(zip(nodes, _gather_many(cx, [state[name] for name in nodes], ends), strict=True))
            virtual = np.arange(4 * count).reshape(4, count).T
            if group == 'hinge':
                active = _rows(cx, state['active'], start, count)
                if enable is not None:
                    active = cx.binary('mul', active, enable(part))
                cx.fields.update(active=active, rest_angle=_rows(cx, state['rest_angle'], start, count))
                cloth_crease_history.emit(cx, virtual)
                outputs = {name: cx.fields[name] for name in cloth_crease_history.BINDING.writes}
            else:
                active = _rows(cx, state['seam_active'], start, count)
                cx.fields.update(active=active, damage=_rows(cx, state['seam_damage'], start, count),
                                 reset=cx.binary('fill', part, 0.))
                tiles = cloth_seam_damage.emit(cx, virtual.reshape(count, 2, 2))
                outputs = dict(zip(cloth_seam_damage.BINDING.writes, tiles, strict=True))
                failed = cx.binary('copy', outputs['failed'])
                outputs['active'] = cx.binary('mul', active, cx.binary('lt', failed, .5))
            cx.fields = state
            # the endpoint forces are kept for the sums, in storage order
            return {name: _interleave(cx, tile, 4) if tile.shape[0] == 4 * count else tile
                    for name, tile in outputs.items()
                    if keep is None or name == 'node_force' or group + '_' + name in keep}

        saved = None if store is None else (lambda name, rows, width, group=group: store(group, name, rows, width))
        passes[group] = _blocks(cx, ids.shape[0], chunk, emit, saved), endpoints, ids
    return passes


def _emit_loads(cx, model, keep=None, chunk=None):
    """Lift dynamic endpoints to private virtual nodes for crease history and seam damage, then sum back.

    ``model`` is the cloth binding. The parameters and endpoint states are gathered by slot (``_gather``) and the
    endpoint forces summed onto the node slots over the material fans (``_fan_sums``): a few bytes per hinge,
    seam and node in each partition. ``keep`` names the outputs to return (as ``hinge_<name>`` and
    ``seam_<name>``; None keeps all); ``chunk`` evaluates the hinges and seams that many at a time
    (``_chunks``), which bounds the working tiles of a large sheet without changing a value."""
    state = cx.fields
    result = {}
    vertex = known = nodes = None
    for group, (outputs, endpoints, ids) in _load_pass(cx, model, keep, chunk).items():
        if nodes is None:
            vertex, known, nodes = _node_rows(cx, state['node_id'], 0, state['position'].shape[0])
        ends = [name for name in ('node_force', 'reaction') if name in outputs]
        slots = _inverse(cx, ids)
        sums = _fan_sums(cx, model, group, [outputs[name] for name in ends], endpoints, slots, vertex, known, nodes)
        cx.release(slots)
        outputs.update(zip(ends, sums, strict=True))
        result.update({group + '_' + name: value for name, value in outputs.items()})
    if not result:
        result['empty_force'] = cx.binary('fill', state['position'], 0.)
    cx.fields = state
    return result


def build_loads(m, G=1):
    if isinstance(m, Bound):
        return m.cache((__name__, 'loads', G), lambda: build_loads(m.model, G))
    specs = _load_specs(m)
    # one kernel holds every table in SBUF (``_program`` has no tables in HBM)
    return _fit(lambda layout: _program('cloth_batch_loads', G, specs,
                                        lambda cx: _emit_loads(cx, m, chunk=layout[0]),
                                        {'hinge_valid', 'seam_failed', 'seam_active'}), _RESIDENT)


def loads(model, data, *, crease, seam, program=None, launch=None):
    """Advance one frame of a validated batch with shared, material-ordered parameters."""
    size = len(data.env_id)
    if not size:
        raise ValueError('loads require at least one environment')
    if program is None:
        program = build_loads(model)
    if isinstance(model, Bound):
        model = model.model
    specs = _load_specs(model)
    values = data._asdict()
    for group, params, material in (('hinge', _CREASE, crease), ('seam', _SEAM, seam)):
        for name in params:
            port = group + '_' + name
            if port in specs:
                rows, width, _ = specs[port]
                if name == 'coordinate':
                    value = model.coordinate
                elif name == 'rest_gap' or (group == 'hinge' and name in ('stiffness', 'damping')):
                    value = material.get(name, float(name == 'stiffness'))
                else:
                    value = material[name]
                shape = (size, rows, width) if width > 1 else (size, rows)
                values[port] = np.broadcast_to(np.asarray(value, np.float32), shape)
    physical = _pack(specs, values, size)
    raw = _run(program, physical, launch)
    updates = {}

    def read(group, name):
        rows = getattr(data, group + '_id').shape[1]
        tail = {'force': (rows, 4, 3), 'node_force': data.position.shape[1:], 'reaction': data.position.shape[1:],
                'trial_force': (rows, 2, 3), 'point_force': (rows, 2, 3)}.get(name, (rows,))
        dtype = bool if name in ('failed', 'valid') else np.float32
        key = group + '_' + name
        if key in raw:
            return raw[key].reshape(size, *tail).astype(dtype)
        if rows:
            raise KeyError(key)
        if name in ('node_force', 'reaction') and 'empty_force' in raw:
            return raw['empty_force'].reshape(size, *tail).copy()
        return np.zeros((size, *tail), dtype)

    bend = cloth_crease_history.ClothCreaseHistory(*(read('hinge', name)
                                                   for name in cloth_crease_history.BINDING.writes))
    pair = cloth_seam_damage.ClothSeamDamage(*(read('seam', name) for name in cloth_seam_damage.BINDING.writes))
    updates.update(rest_angle=bend.rest_angle, seam_damage=pair.damage)
    if 'seam_active' in raw:
        updates['seam_active'] = raw['seam_active']
    return _unpack(data, updates), bend, pair
