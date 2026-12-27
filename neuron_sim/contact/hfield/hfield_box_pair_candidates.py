"""Build one uncompressed box/terrain interval from caller-resident world poses."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.hfield import hfield_box_prism as _hfield_box_prism, hfield_interval_store as _hfield_interval_store
from neuron_sim.contact.convex_ccd.convex.kernel import _Work, execute_ops
from neuron_sim.contact.hfield.hfield_mesh_prism_source import _constant, _prism, _rotate
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.types import GeomType

OPERATOR = Operator(
    name="hfield_box_pair_candidates",
    summary="Build one uncompressed box and terrain candidate interval from resident world poses.",
    reference=(),
    kernel=("build", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, terrain, size, interval, poses, tables):
    """Return a resident loop emitter. Slot start+i always belongs to prism i."""
    start, width = interval
    rows, cols = terrain.hfield_data.shape
    capacity = tables[0].shape[0]
    if width != 2 * (rows - 1) * (cols - 1) or not 0 <= start <= capacity - width:
        raise ValueError('expected one in-bounds slot per prism')
    if tuple(tile.shape for tile in tables) != ((capacity, 1), (capacity, 3), (capacity, 9)):
        raise ValueError('invalid candidate table shape')
    hpos, hmat, bpos, bmat = poses
    begin = len(cx.ops)
    fixed = _Work(cx)
    size_tile = _constant(fixed, size.reshape(3, 1))
    center = fixed.op('sub', bpos, hpos)
    source = fixed.temp(1, 1, nl.int32)
    cx.issue('fill', source, source, 0)
    prelude = tuple(cx.ops[begin:])
    del cx.ops[begin:]
    before = cx.instructions.copy()
    work = _Work(cx)
    local = _prism(work, terrain, source)
    prism = _rotate(work, hmat, local)
    work.keep(prism)
    valid, origin, dist, pos, frame = _hfield_box_prism.emit(cx, prism, size_tile, center, bmat, source)
    work.keep()
    row = [cx.temp(1, cols) for cols in (1, 3, 9)]
    packed_pos = cx.temp(1, 3)
    for axis in range(3):
        cx.issue('add', packed_pos.cols(axis), pos.rows(axis, 1), hpos.rows(axis, 1))
    _hfield_interval_store.emit(cx, *row, (0, 1), valid, dist, packed_pos, frame)
    cx.issue('offset', source, source, 1)
    body = tuple(cx.ops[begin:])
    del cx.ops[begin:]
    for engine in before:
        cx.instructions[engine] += (width - 1) * (cx.instructions[engine] - before[engine])
    cx.instructions['Vector'] += 3 * width
    for tile in (valid, origin, dist, pos, frame, packed_pos, *row):
        cx.release(tile)
    fixed.keep()

    def refresh(slots):
        execute_ops(slots, prelude)

        def visit(prism):
            execute_ops(slots, body)
            for dest, record in zip(tables, row, strict=True):
                target = _conv._view(slots, dest.ref())[:, :, nl.ds(start + prism, 1), :]
                nisa.tensor_copy(dst=target, src=slots[record.slot], engine=nisa.vector_engine)

        nl.fori_loop(0, width, visit, unroll=False)

    return refresh


def build(m, G=1, layout=None, pair=0):
    """Wrap emit for standalone validation; never resize a supplied layout."""
    standalone = layout is None
    layout = make_contact_layout(m) if standalone else layout
    if not 0 <= pair < layout.npair:
        raise ValueError('invalid pair index')
    ground, box = layout.pair_geom[pair]
    if tuple(m.geom_type[[ground, box]]) != (GeomType.HFIELD, GeomType.BOX):
        raise ValueError('expected a terrain/box pair')
    terrain = make_convex(m).hfields[m.geom_dataid[ground]]
    key = (*sorted((ground, box)), layout.pair_dim[pair])
    start, width = next((start, width) for owner, start, width in layout.candidates[key] if owner == pair)
    capacity = layout.ncand
    if standalone and layout.npair == 1:
        rows, cols = terrain.hfield_data.shape
        start, width = 0, 2 * (rows - 1) * (cols - 1)
        capacity = width
    return m.cache((__name__, G, ground, box, start, width, capacity),
                   lambda: _build(G, terrain, m.geom_size[box], (start, width), capacity))


def _build(G, terrain, size, interval, capacity):
    cx = _conv.Context(G)
    poses = [cx.temp(3, cols) for cols in (1, 3, 1, 3)]
    tables = [cx.temp(capacity, cols) for cols in (1, 3, 9)]
    refresh = emit(cx, terrain, size, interval, poses, tables)
    shapes, dtypes = tuple(cx.shapes), tuple(cx.dtypes)

    @nki.jit
    def kernel(hpos, hmat, bpos, bmat, cand_dist, cand_pos, cand_frame):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate((hpos, hmat, bpos, bmat, cand_dist, cand_pos, cand_frame)):
            nisa.dma_copy(dst=slots[index], src=value)
        refresh(slots)
        outputs = []
        for tile in tables:
            output = nl.ndarray(shapes[tile.slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[tile.slot])
            outputs.append(output)
        return tuple(outputs)

    fields = ('cand_dist', 'cand_pos', 'cand_frame')
    cx.instructions['DMA'] += 10
    return _conv.Kernel('hfield_box_pair_candidates', ('hpos', 'hmat', 'bpos', 'bmat', *fields), fields,
                        G, cx.instructions, cx.peak, kernel, shapes[:7])
