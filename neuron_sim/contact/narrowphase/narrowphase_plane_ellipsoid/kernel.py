"""Plane–ellipsoid candidates on [128 environments, G, pairs, components]."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.static import BINDING, tables


def _standalone_sbuf(cx):
    """All declared slots plus the shared fp32 identity lowered for nc_transpose."""
    identity = 128 * 4 if cx.instructions['Tensor'] else 0
    bound = cx.slot_bytes + identity
    if bound > _conv.CAPACITY:
        raise _conv.CapacityError(f'{bound} bytes/partition exceeds {_conv.CAPACITY}')
    return bound


def _selectors(cx, indices, loads):
    blocks = []
    start = 0
    while start < len(indices):
        block = int(indices[start]) // 128
        stop = start + 1
        while stop < min(len(indices), start + 128) and indices[stop] // 128 == block:
            stop += 1
        subset = indices[start:stop]
        first = int(min(subset))
        rows = int(max(subset)) - first + 1
        selector = np.zeros((rows, stop - start), np.float32)
        selector[subset - first, np.arange(stop - start)] = 1
        weights = cx.temp(1, stop - start)
        loads.append((weights, selector))
        blocks.append((start, stop, first, rows, weights))
        start = stop
    return tuple(blocks)


def prepare_constants(cx, model):
    """Return emit arguments and (resident tile, host value) loads for the wrapper."""
    family = tables(model)
    if family is None:
        return (), []
    _, plane, ellipsoid, semiaxes = family
    size = cx.temp(len(plane), 3)
    loads = [(size, np.broadcast_to(semiaxes, cx.shapes[size.slot]).copy())]
    return (size, _selectors(cx, plane, loads), _selectors(cx, ellipsoid, loads)), loads


def _poses(cx, blocks, count, components):
    positions, rotations = cx.fields['geom_xpos'], cx.fields['geom_xmat']
    position = cx.temp(count, 3)
    rotation = cx.temp(count, len(components))
    scratch = cx.temp(1, 128)
    for start, stop, first, rows, weights in blocks:
        for source, dest, columns in ((positions, position, range(3)), (rotations, rotation, components)):
            for column, axis in enumerate(columns):
                cx.ops.append(('project', dest.rows(start, stop - start).cols(column).ref(),
                               source.rows(first, rows).cols(axis).ref(), (weights.slot, scratch.slot)))
                cx.instructions['Tensor'] += 2 * cx.G
                cx.instructions['Vector'] += 2 * cx.G
    cx.release(scratch)
    return position, rotation


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'project':
            source, first, end, axis, _ = left
            target, start, stop, column, _ = dest
            rows = end - first
            for group in range(slots[source].shape[1]):
                trans = nl.ndarray((rows, 128), nl.float32, buffer=nl.psum)
                nisa.nc_transpose(dst=trans, data=slots[source][:, group, first:end, axis])
                stationary = slots[right[1]][:rows, group, 0, :]
                nisa.tensor_copy(dst=stationary, src=trans, engine=nisa.vector_engine)
                result = nl.ndarray((128, stop - start), nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=result, stationary=stationary, moving=slots[right[0]][:rows, 0, 0, :],
                               accumulate=False)
                nisa.tensor_copy(dst=slots[target][:, group, start:stop, column], src=result, engine=nisa.vector_engine)
        else:
            compact.execute_ops(slots, ((op, dest, left, right),))


def _unit(cx, vector):
    unit, length = emit_normalize3(cx, vector)
    cx.release(length)
    return unit


def _frame(cx, normal, frame):
    unit = _unit(cx, normal)
    neg_y = cx.binary('neg', unit.cols(1))
    use_y = cx.binary('lt', neg_y, .5)
    upper = cx.binary('lt', unit.cols(1), .5)
    cx.issue('mul', use_y, use_y, upper)
    axis = cx.temp(*unit.shape)
    cx.issue('fill', axis, axis, 0.)
    cx.issue('copy', axis.cols(1), use_y)
    cx.issue('fill', axis.cols(2), axis.cols(2), 1.)
    cx.issue('sub', axis.cols(2), axis.cols(2), use_y)
    projection = cx.select(use_y, unit.cols(1), unit.cols(2))
    scaled = _math._scale(cx, projection, unit)
    cx.issue('sub', axis, axis, scaled)
    tangent = _unit(cx, axis)
    third = _math.emit_cross(cx, unit, tangent)
    for offset, vector in enumerate((unit, tangent, third)):
        cx.issue('copy', frame.cols(3 * offset, 3), vector)
    for tile in (unit, neg_y, use_y, upper, axis, projection, scaled, tangent, third):
        cx.release(tile)


def emit(cx, model, constants):
    """Borrow resident size and selection tiles; lower the fused stream with execute_ops."""
    family = tables(model)
    if family is None:
        return
    slots, plane, ellipsoid, _ = family
    size, plane_blocks, ellipsoid_blocks = constants
    origin, normal = _poses(cx, plane_blocks, len(plane), (2, 5, 8))
    center, rotation = _poses(cx, ellipsoid_blocks, len(ellipsoid), range(9))
    local = _math.emit_mat_t_vec(cx, rotation, normal)
    cx.issue('mul', local, local, size)
    direction = _unit(cx, local)
    cx.issue('mul', local, direction, size)
    offset = _math.emit_mat_vec(cx, rotation, local)
    cx.issue('sub', center, center, offset)
    cx.issue('sub', origin, center, origin)
    dist = _math.emit_dot3(cx, normal, origin)
    fields = [cx.fields['cand_' + key].rows(slots.start, len(plane)) for key in ('dist', 'pos', 'frame')]
    cx.issue('copy', fields[0], dist)
    cx.issue('scale', dist, dist, -.5)
    midpoint = _math.emit_scale_add(cx, center, dist, normal)
    cx.issue('copy', fields[1], midpoint)
    for tile in (midpoint, dist, origin, center, rotation, local, direction, offset):
        cx.release(tile)
    _frame(cx, normal, fields[2])
    cx.release(normal)


def _build(model, group):
    cx = _conv.Context(group)
    layout = make_contact_layout(model)
    family = tables(model)
    dims = {'contact_' + name: (layout.ncon_max, width) for name, width in compact._WIDTH.items()}
    dims.update(geom_xpos=(model.ngeom, 3), geom_xmat=(model.ngeom, 9), cand_dist=(layout.ncand, 1),
                cand_pos=(layout.ncand, 3), cand_frame=(layout.ncand, 9), pair_hit=(layout.npair, 1),
                ncon=(1, 1), flags=(1, 1),
                overflow_count=(1, getattr(model, 'noverflow', max(1, flags.counter_count()))))
    writes = tuple(name for name in BINDING.writes if all(dims[name]))
    reads = BINDING.reads if family is not None else writes
    for name in dict.fromkeys((*reads, *writes)):
        cx.fields[name] = cx.temp(*dims[name], nl.int32 if name in compact._INT else nl.float32)
    if family is not None:
        constants, loads = prepare_constants(cx, model)
        emit(cx, model, constants)
        for tile, _ in loads:
            cx.release(tile)
        compact.emit_compact(cx, layout, make_contact_params(model))
    else:
        loads = []
    constants_dma = tuple((tile.slot, value) for tile, value in loads)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    output_slots = tuple(cx.fields[name].slot for name in writes)
    count = len(reads)
    cx.instructions['DMA'] += count + len(writes) + len(loads)

    @nki.jit
    def kernel(first, second, third, fourth=None, fifth=None, sixth=None, seventh=None, eighth=None, ninth=None,
               tenth=None, eleventh=None, twelfth=None, thirteenth=None, fourteenth=None, fifteenth=None,
               sixteenth=None, seventeenth=None):
        args = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh, twelfth,
                thirteenth, fourteenth, fifteenth, sixteenth, seventeenth)
        tiles = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=tiles[index], src=args[index])
        for index, value in constants_dma:
            if value.ndim == 4:
                nisa.dma_copy(dst=tiles[index], src=_conv.shared_constant(value))
            else:
                nisa.dma_copy(dst=tiles[index][:value.shape[0], 0, 0, :], src=_conv.shared_constant(value))
        execute_ops(tiles, ops)
        results = []
        for index in output_slots:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        _standalone_sbuf(cx), kernel,
                        shapes[:count], tuple(np.int32 if key in compact._INT else np.float32 for key in reads),
                        input_names=reads, output_names=writes)


def build(m, G=1):
    try:
        return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))
    except _conv.CapacityError as error:
        raise _conv.CapacityError(f'ngeom={m.ngeom}, npair={make_contact_layout(m).npair}, G={G}: {error}') from error


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
