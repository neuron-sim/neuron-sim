"""Two segment witnesses per static capsule pair, batched over environments and pairs."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.primitives.prim_recip import emit_div_rounded
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.convex_ccd.narrowphase_capsule_convex.kernel import _Work
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import _frame, _poses, _selectors, _standalone_sbuf
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import execute_ops as project_ops
from neuron_sim.contact.narrowphase.narrowphase_sphere_capsule.kernel import _broadcast_copies
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_capsule_capsule.static import BINDING, tables


def prepare_constants(cx, model):
    family = tables(model)
    if family is None:
        return (), []
    _, first, second, size1, size2, inactive = family
    sizes = cx.temp(len(first), 5)
    values = np.concatenate((size1[:, :2], size2[:, :2], inactive[:, None]), axis=1)
    loads = [(sizes, np.broadcast_to(values, cx.shapes[sizes.slot]).astype(np.float32))]
    return (sizes, _selectors(cx, first, loads), _selectors(cx, second, loads)), loads


def _weights(work, ab, cd, delta):
    """The segment weights of the closest points, with float32 division as the reference divides.

    A reciprocal times the numerator can sit an ulp off the quotient on the chip (0.5 / 1 reading 0.49999997),
    which moves crossing segments' closest points apart and replaces the coincident-point fallback normal with
    the direction of a rounding error.
    """
    def clamp(value):
        return work.extra('clamp01', work.temp(*value.shape), value)

    def divide(numerator, denominator):
        return work.own(emit_div_rounded(work.cx, numerator, denominator, exact=True))

    aa, bb = work.dot(ab, ab), work.dot(cd, cd)
    point1, point2 = work.op('le', aa, 1e-15), work.op('le', bb, 1e-15)
    one = work.fill(aa, 1.)
    denom1 = work.choose(point1, one, aa)
    denom2 = work.choose(point2, one, bb)
    dot3, dot4, dot5 = work.dot(cd, delta), work.dot(ab, delta), work.dot(ab, cd)
    start = clamp(divide(work.neg(dot4), denom1))
    end = clamp(divide(work.sub(dot5, dot4), denom1))
    cross = work.cross3(ab, cd)
    det = work.dot(cross, cross)
    skew = work.gt(det, work.mul(work.op('scale', aa, 1e-8), bb))
    parallel = work.op('lt', work.add(skew, work.add(point1, point2)), 1.)
    closest = clamp(divide(work.dot(cross, work.cross3(cd, delta)), work.choose(skew, det, 1.)))
    zero = work.fill(one, 0.)
    result = []
    for first in (work.choose(skew, closest, zero), one):
        second = divide(work.add(work.mul(dot5, first), dot3), denom2)
        first = work.choose(work.op('lt', second, 0.), start, work.choose(work.gt(second, one), end, first))
        first = work.choose(point1, zero, work.choose(point2, start, first))
        second = work.choose(point2, zero, clamp(work.choose(point1, divide(dot3, denom2), second)))
        result.append((first, second))
    return result, parallel


def emit(cx, model, constants):
    family = tables(model)
    if family is None:
        return
    slots, pairs = family[:2]
    sizes, left, right = constants
    work = _Work(cx)

    def segment(blocks, half_length):
        center, axis = (work.own(tile) for tile in _poses(cx, blocks, len(pairs), (2, 5, 8)))
        half = work.mul(axis, half_length)
        start = work.sub(center, half)
        return axis, start, work.sub(work.add(center, half), start)

    axis1, start1, ab = segment(left, sizes.cols(1))
    axis2, start2, cd = segment(right, sizes.cols(3))
    weights, parallel = _weights(work, ab, cd, work.sub(start1, start2))
    fallback, _ = work.normalize(work.cross3(axis1, axis2))
    work.keep(start1, start2, ab, cd, parallel, fallback, *weights[0], *weights[1])
    for ordinal, (first, second) in enumerate(weights):
        scratch = _Work(cx)
        pos1 = scratch.own(_math.emit_scale_add(cx, start1, first, ab))
        pos2 = scratch.own(_math.emit_scale_add(cx, start2, second, cd))
        direction, length = scratch.normalize(scratch.sub(pos2, pos1))
        normal = scratch.choose(scratch.op('lt', length, 1e-15), fallback, direction)
        dist = scratch.sub(scratch.sub(length, sizes.cols(0)), sizes.cols(2))
        shift = scratch.add(sizes.cols(0), scratch.op('scale', dist, .5))
        pos = scratch.own(_math.emit_scale_add(cx, pos1, shift, normal))
        frame = scratch.temp(len(pairs), 9)
        _frame(cx, normal, frame)
        for name, value, inactive in (('dist', dist, sizes.cols(4)), ('pos', pos, 0.), ('frame', frame, 0.)):
            if ordinal:
                value = scratch.choose(parallel, value, inactive)
            _conv.scatter_static(cx, cx.fields['cand_' + name], range(slots.start + ordinal, slots.stop, 2), value)
        scratch.keep()
    work.keep()


def execute_ops(tiles, ops):
    for instruction in ops:
        op, dst, src, arg = instruction
        if op == 'project':
            project_ops(tiles, (instruction,))
        elif op == 'broadcast_copy':
            nisa.tensor_copy(dst=_conv._view(tiles, dst), src=_conv._view(tiles, src).broadcast(3, arg),
                             engine=nisa.vector_engine)
        else:
            compact.execute_ops(tiles, (instruction,), _convex.execute_ops)


def _build(model, group, resident):
    cx = _conv.Context(resident)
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
    try:
        bound = _standalone_sbuf(cx)
    except _conv.CapacityError:
        if resident == 1:
            raise
        return _build(model, group, resident // 2 if resident % 2 == 0 else 1)
    constants_dma = tuple((tile.slot, value) for tile, value in loads)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(_broadcast_copies(cx.ops))
    cx.instructions["Vector"] -= len(cx.ops) - len(ops)
    output_slots = tuple(cx.fields[name].slot for name in writes)
    count = len(reads)
    blocks = group // resident
    physical = tuple((128, group, *shape[2:]) for shape in shapes)
    cx.instructions['DMA'] += count + len(writes) + len(loads)

    @nki.jit
    def kernel(first, second, third, fourth=None, fifth=None, sixth=None, seventh=None, eighth=None, ninth=None,
               tenth=None, eleventh=None, twelfth=None, thirteenth=None, fourteenth=None, fifteenth=None,
               sixteenth=None, seventeenth=None):
        args = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh, twelfth,
                thirteenth, fourteenth, fifteenth, sixteenth, seventeenth)
        tiles = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        results = [nl.ndarray(physical[index], types[index], buffer=nl.shared_hbm) for index in output_slots]
        for block in range(blocks):
            start = block * resident
            for index in range(count):
                nisa.dma_copy(dst=tiles[index], src=args[index][:, start:start + resident, :, :])
            for index, value in constants_dma:
                if value.ndim == 4:
                    nisa.dma_copy(dst=tiles[index], src=_conv.shared_constant(value))
                else:
                    nisa.dma_copy(dst=tiles[index][:value.shape[0], 0, 0, :], src=_conv.shared_constant(value))
            execute_ops(tiles, ops)
            for output, index in enumerate(output_slots):
                nisa.dma_copy(dst=results[output][:, start:start + resident, :, :], src=tiles[index])
        return tuple(results)

    instructions = {key: value * blocks for key, value in cx.instructions.items()}
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, instructions, bound, kernel,
                        physical[:count], tuple(np.int32 if key in compact._INT else np.float32 for key in reads),
                        input_names=reads, output_names=writes)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')

    def create():
        try:
            return _build(m.cast(np.float32), G, G)
        except _conv.CapacityError as error:
            dims = f'ngeom={m.ngeom}, npair={make_contact_layout(m).npair}, G={G}'
            raise _conv.CapacityError(f'{dims}: {error}') from error

    return m.cache((__name__, G), create)


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
