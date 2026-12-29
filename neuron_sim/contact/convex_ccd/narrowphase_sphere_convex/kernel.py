"""Sphere to convex contact. Feature columns share a geom-local coordinate system."""

from collections import defaultdict

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid import kernel as plane
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.convex_ccd.narrowphase_sphere_convex.static import BINDING, feature_tables, tables


def _dot(work, left, right):
    terms = [work.op('mul', first, second) for first, second in zip(left, right, strict=True)]
    return work.op('add', work.op('add', terms[0], terms[1]), terms[2])


def _first_min(work, scores, valid):
    def minimum(tile):
        result = work.temp(tile.shape[0], 1)
        work.cx.issue('min_cols', result, tile)
        return result

    scores = work.choose(valid, scores, float('inf'))
    minima = work.op('lt', work.op('greater', scores, minimum(scores)), 1.)
    ordinal = work.expand(work.ramp(scores.shape[1]), scores.shape)
    index = minimum(work.choose(minima, ordinal, float('inf')))
    return work.equal(ordinal, index)


def emit_sphere_convex(cx, sphere, radius, origin, rotation, normals, anchors, sides, starts, directions,
                       face_mask, edge_mask):
    """Borrow pose rows and xyz triples of [pairs,F/E] tiles; return gap, midpoint and normal.

    sides contains (vertex, outward side vector) tiles for each polygon side.
    Pads have finite coordinates and zero masks; every hull has a valid face and edge.
    This path accepts environment-dependent tables and uses no Tensor instructions.
    """
    work = _convex._Work(cx)
    op = work.op
    local = work.own(_math.emit_mat_t_vec(cx, rotation, op('sub', sphere, origin)))
    center = [local.cols(axis) for axis in range(3)]
    support = _dot(work, [op('sub', coord, anchor) for coord, anchor in zip(center, anchors, strict=True)], normals)
    face = _first_min(work, op('neg', support), face_mask)
    height = work.sum(op('mul', face, support))
    outward = work.own(_math._join(cx, *(work.sum(op('mul', face, coord)) for coord in normals)))
    on_face = op('fill', height, 1.)
    work.keep(local, face, height, outward, on_face)
    for vertices, boundaries in sides:
        offset = [op('sub', coord, work.sum(op('mul', vertex, face)))
                  for coord, vertex in zip(center, vertices, strict=True)]
        side = [work.sum(op('mul', coord, face)) for coord in boundaries]
        on_face = op('mul', on_face, op('le', _dot(work, offset, side), 0.))
        work.keep(local, face, height, outward, on_face)

    plane = op('ge', op('add', op('le', height, 0.), on_face), 1.)
    offset = [op('sub', coord, start) for coord, start in zip(center, starts, strict=True)]
    square = _dot(work, directions, directions)
    safe = work.choose(op('greater', square, op('fill', square, 0.)), square, 1.)
    fraction = op('mul', _dot(work, offset, directions), work.own(emit_recip(cx, safe)))
    fraction = work.extra('clamp01', work.temp(*fraction.shape), fraction)
    work.keep(local, plane, height, outward, fraction)
    delta = [op('sub', op('add', start, op('mul', direction, fraction)), coord)
             for start, direction, coord in zip(starts, directions, center, strict=True)]
    edge = _first_min(work, _dot(work, delta, delta), edge_mask)
    nearest = work.own(_math._join(cx, *(work.sum(op('mul', coord, edge)) for coord in delta)))
    unit, length = emit_normalize3(cx, nearest)
    work.own(unit)
    work.own(length)
    direction = work.choose(plane, op('neg', outward), unit)
    normal = work.own(_math.emit_mat_vec(cx, rotation, direction))
    gap = op('sub', work.choose(plane, height, length), radius)
    midpoint = work.own(_math.emit_scale_add(cx, sphere, op('add', radius, op('scale', gap, .5)), normal))
    work.keep(gap, midpoint, normal)
    return gap, midpoint, normal


def _batch(cx, model, rows):
    work = _convex._Work(cx)

    def constant(array):
        tile = work.temp(*array.shape)
        cx.ops.append(('hull_constant', tile.ref(), np.ascontiguousarray(array, np.float32), None))
        cx.instructions['DMA'] += 1
        return tile

    def columns(arrays):
        width = max(array.shape[1] for array in arrays)
        packed = np.stack([np.pad(array, ((0, 0), (0, width - array.shape[1]))) for array in arrays])
        return tuple(constant(packed[:, axis]) for axis in range(3))

    def mask(arrays):
        lengths = np.array([array.shape[1] for array in arrays])
        return constant(np.arange(max(lengths))[None, :] < lengths[:, None])

    slots, spheres, convexes, hulls = zip(*rows, strict=True)
    normals, anchors, sides, starts, directions = zip(*(feature_tables(hull) for hull in hulls), strict=True)
    bounds = [(columns(vertices), columns(norms)) for vertices, norms in
              (zip(*side, strict=True) for side in zip(*sides, strict=True))]
    radius = constant(model.geom_size[list(spheres), :1])
    pos = cx.fields['geom_xpos']
    sphere = work.own(_conv.gather_static(cx, pos, spheres))
    if len(rows) > 1:
        loads = []
        selectors = plane._selectors(cx, np.array(convexes), loads)
        for tile, value in loads:
            work.own(tile)
            cx.ops.append(('selector', tile.ref(), value, None))
            cx.instructions['DMA'] += 1
        origin, rotation = plane._poses(cx, selectors, len(rows), range(9))
    else:
        origin = _conv.gather_static(cx, pos, convexes)
        rotation = _conv.gather_static(cx, cx.fields['geom_xmat'], convexes)
    work.own(origin)
    work.own(rotation)
    result = emit_sphere_convex(cx, sphere, radius, origin, rotation, columns(normals), columns(anchors), bounds,
                                columns(starts), columns(directions), mask(normals), mask(starts))
    frame = work.temp(len(rows), 9)
    plane._frame(cx, result[2], frame)
    for name, tile in zip(('dist', 'pos', 'frame'), (*result[:2], frame), strict=True):
        _conv.scatter_static(cx, cx.fields['cand_' + name], slots, tile)
    for tile in result:
        cx.release(tile)
    work.keep()


def _batches(model, group):
    family_table = tables(model)
    if family_table is not None:
        family, pairs = family_table
        groups = defaultdict(list)
        for slot, (sphere, convex, hull) in enumerate(pairs, family.slots.start):
            size = max(len(hull.edge), len(hull.face)).bit_length()
            groups[size, hull.face.shape[1]].append((slot, int(sphere), int(convex), hull))
        for (size, _), rows in groups.items():
            batch = max(1, 512 // ((1 << size) * group))
            for start in range(0, len(rows), batch):
                yield rows[start:start + batch]


def emit(cx, model):
    """Write only this family's raw candidates. Fuse using execute_ops."""
    for rows in _batches(model, cx.G):
        _batch(cx, model, rows)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, value, _ = instruction
        if kind == 'hull_constant':
            target = slots[dest[0]]
            nisa.dma_copy(dst=target, src=_conv.shared_constant(np.broadcast_to(value, target.shape).copy()))
        elif kind == 'selector':
            nisa.dma_copy(dst=slots[dest[0]][:value.shape[0], 0, 0, :], src=_conv.shared_constant(value))
        elif kind == 'project':
            plane.execute_ops(slots, (instruction,))
        else:
            compact.execute_ops(slots, (instruction,), _convex.execute_ops)


def _broadcast_copies(cx):
    """Lower a scalar copy followed by contiguous prefix doublings as one broadcast."""
    stream = []
    index = 0
    while index < len(cx.ops):
        instruction = cx.ops[index]
        kind, dest, source, _ = instruction
        index += 1
        if kind == 'copy' and dest[4] == dest[3] + 1 and dest[0] != source[0]:
            end = dest[4]
            while index < len(cx.ops):
                move, target, prefix, _ = cx.ops[index]
                if (move != 'copy' or target[:3] != dest[:3] or target[3] != end or
                        prefix != (*dest[:3], dest[3], dest[3] + target[4] - end) or prefix[4] > end):
                    break
                end = target[4]
                cx.instructions['Vector'] -= 1
                index += 1
            if end != dest[4]:
                instruction = ('expand', (*dest[:4], end), source, None)
        stream.append(instruction)
    return tuple(stream)


class _StandaloneContext(_conv.Context):
    """Count distinct static slots within each independent hull batch."""

    def __init__(self, group):
        super().__init__(group)
        self.batch_slots = {}

    def temp(self, rows, width, dtype=nl.float32):
        tile = super().temp(rows, width, dtype)
        self.batch_slots[tile.slot] = 4 * self.G * rows * width
        return tile


def _build(model, group):
    cx = _StandaloneContext(group)
    layout = make_contact_layout(model)
    dims = {'contact_' + key: (layout.ncon_max, width) for key, width in compact._WIDTH.items()}
    dims.update(geom_xpos=(model.ngeom, 3), geom_xmat=(model.ngeom, 9), cand_dist=(layout.ncand, 1),
                cand_pos=(layout.ncand, 3), cand_frame=(layout.ncand, 9), pair_hit=(layout.npair, 1),
                ncon=(1, 1), flags=(1, 1),
                overflow_count=(1, getattr(model, 'noverflow', max(1, flags.counter_count()))))
    family_table = tables(model)
    writes = tuple(name for name in BINDING.writes if all(dims[name]))
    reads = BINDING.reads if family_table is not None else writes
    for name in dict.fromkeys((*reads, *writes)):
        cx.fields[name] = cx.temp(*dims[name], nl.int32 if name in compact._INT else nl.float32)
    bound = cx.slot_bytes
    if family_table is not None:
        largest = 0
        for rows in _batches(model, group):
            cx.batch_slots.clear()
            _batch(cx, model, rows)
            largest = max(largest, sum(cx.batch_slots.values()))
        bound += largest
        if cx.instructions['Tensor']:
            bound += 128 * np.dtype(np.float32).itemsize
        cx.batch_slots.clear()
        pair_slice = family_table[0].pairs
        eligible = cx.fields['pair_hit'].rows(pair_slice.start, pair_slice.stop - pair_slice.start)
        cx.issue('fill', eligible, eligible, 1)
        compact.emit_compact(cx, layout, make_contact_params(model))
        bound += sum(cx.batch_slots.values())
    if bound > _conv.CAPACITY:
        raise _conv.CapacityError(f'{bound} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), _broadcast_copies(cx)
    count = len(reads)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(first, second, third, fourth=None, fifth=None, sixth=None, seventh=None, eighth=None, ninth=None,
               tenth=None, eleventh=None, twelfth=None, thirteenth=None, fourteenth=None, fifteenth=None,
               sixteenth=None, seventeenth=None):
        args = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh, twelfth,
                thirteenth, fourteenth, fifteenth, sixteenth, seventeenth)
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            output = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, bound, kernel,
                        shapes[:count], tuple(np.int32 if key in compact._INT else np.float32 for key in reads),
                        input_names=reads, output_names=writes)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
