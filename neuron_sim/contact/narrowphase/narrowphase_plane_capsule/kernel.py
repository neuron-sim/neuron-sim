"""Plane–capsule candidates: environments on P, geometry pairs on the free axis."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import _poses, _selectors, _standalone_sbuf, execute_ops
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_plane_capsule.static import BINDING, tables


def prepare_constants(cx, model):
    table = tables(model)
    if table is None:
        return (), []
    _, planes, capsules, sizes = table
    size = cx.temp(len(planes), 2)
    loads = [(size, np.broadcast_to(sizes, cx.shapes[size.slot]).copy())]
    return (size, _selectors(cx, planes, loads), _selectors(cx, capsules, loads)), loads


def _unit(cx, vector):
    square = _math.emit_dot3(cx, vector, vector)
    positive = cx.binary('ge', square, 2.**-126)
    safe = cx.select(positive, square, 1.)
    inverse = emit_rsqrt(cx, safe)
    unit = _math._scale(cx, inverse, vector)
    _math._release(cx, square, positive, safe, inverse)
    return unit


def _equal_axes(cx, normal, axis, op):
    diff = cx.binary(op, normal, axis)
    magnitude = cx.binary('abs', diff)
    total = cx.temp(normal.shape[0], 1)
    cx.issue('sum_cols', total, magnitude)
    equal = cx.binary('le', total, 0.)
    _math._release(cx, diff, magnitude, total)
    return equal


def _frame(cx, normal, axis):
    unit = _unit(cx, normal)
    cross = _math.emit_cross(cx, unit, axis)
    square = _math.emit_dot3(cx, cross, cross)
    parallel = cx.binary('lt', square, 1e-30)
    for op in ('add', 'sub'):
        equal = _equal_axes(cx, normal, axis, op)
        cx.issue('add', parallel, parallel, equal)
        cx.release(equal)
    fallback = cx.binary('ge', parallel, 1.)
    yz = cx.binary('mul', unit.cols(1, 2), unit.cols(1, 2))
    yz_sum = cx.binary('add', yz.cols(0), yz.cols(1))
    hint = cx.temp(*unit.shape)
    cx.issue('ge', hint.cols(0), yz_sum, 1e-30)
    cx.issue('lt', hint.cols(1), yz_sum, 1e-30)
    cx.issue('fill', hint.cols(2), hint.cols(2), 0.)
    alternative = _math.emit_cross(cx, unit, hint)
    for col in range(3):
        cx.issue('copy_if', cross.cols(col), alternative.cols(col), fallback)
    tangent = _math.emit_cross(cx, cross, unit)
    second = _unit(cx, tangent)
    third = _math.emit_cross(cx, unit, second)
    frame = _math._join(cx, unit, second, third)
    _math._release(cx, unit, cross, square, parallel, fallback, yz, yz_sum, hint, alternative, tangent, second, third)
    return frame


def emit(cx, model, constants):
    """Write only the family slots. Borrow tiles from prepare_constants; lower with execute_ops."""
    table = tables(model)
    if table is None:
        return
    family, planes, capsules, _ = table
    size, plane_blocks, capsule_blocks = constants
    origin, normal = _poses(cx, plane_blocks, len(planes), (2, 5, 8))
    center, axis = _poses(cx, capsule_blocks, len(capsules), (2, 5, 8))
    frame = _frame(cx, normal, axis)
    offset = _math._scale(cx, size.cols(1), axis)
    for ordinal, op in enumerate(('add', 'sub')):
        end = cx.binary(op, center, offset)
        relative = cx.binary('sub', end, origin)
        depth = _math.emit_dot3(cx, relative, normal)
        cx.issue('sub', depth, depth, size.cols(0))
        shift = cx.binary('scale', depth, .5)
        cx.issue('add', shift, shift, size.cols(0))
        correction = _math._scale(cx, shift, normal)
        position = cx.binary('sub', end, correction)
        for index in range(len(planes)):
            slot = family.slots.start + 2 * index + ordinal
            for name, value in (('dist', depth), ('pos', position), ('frame', frame)):
                cx.issue('copy', cx.fields['cand_' + name].rows(slot, 1), value.rows(index, 1))
        _math._release(cx, end, relative, depth, shift, correction, position)
    _math._release(cx, origin, normal, center, axis, frame, offset)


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
        eligible = cx.fields["pair_hit"].rows(family[0].pairs.start, len(family[1]))
        cx.issue("fill", eligible, eligible, 1)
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
