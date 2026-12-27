# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched pair query.
"""NKI port of the legacy sphere–ellipsoid first support, before portal discovery."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_rsqrt import emit_normalize3

OPERATOR = Operator(
    name="sphere_ellipsoid_first_support",
    summary="First support point of a sphere-ellipsoid pair with possible and segment masks, before portal discovery.",
    reference=(),
    kernel=("build", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

_EPS = 2.**-52


def _unit(cx, vector):
    """For a non-tiny axial vector the unit component is its sign, not an rsqrt estimate."""
    unit, length = emit_normalize3(cx, vector)
    cx.release(length)
    magnitude = cx.binary('abs', vector)
    zero = cx.binary('le', magnitude, 0.)
    substantial = cx.binary('ge', magnitude, 1e-15)
    negative = cx.binary('signbit', vector)
    sign = cx.binary('scale', negative, -2.)
    cx.issue('offset', sign, sign, 1.)
    for col in range(3):
        axial = cx.binary('mul', zero.cols((col + 1) % 3), zero.cols((col + 2) % 3))
        cx.issue('mul', axial, axial, substantial.cols(col))
        cx.issue('copy_if', unit.cols(col), sign.cols(col), axial)
        cx.release(axial)
    _math._release(cx, magnitude, zero, substantial, negative, sign)
    return unit


def emit(cx, geom_xpos, geom_xmat, geom_size, margin):
    """Borrow sphere-first pair tiles; return owned int32 (possible, segment) masks."""
    if tuple(tile.shape for tile in (geom_xpos, geom_xmat, geom_size, margin)) != ((2, 3), (2, 9), (2, 3), (1, 1)):
        raise ValueError('expected a sphere and an ellipsoid, and one pair margin')
    sphere, ellipsoid = geom_xpos.rows(0, 1), geom_xpos.rows(1, 1)
    sphere_mat, ellipsoid_mat = geom_xmat.rows(0, 1), geom_xmat.rows(1, 1)
    radius, axes = geom_size.rows(0, 1).cols(0), geom_size.rows(1, 1)
    origin = cx.binary('sub', sphere, ellipsoid)
    magnitude = cx.binary('abs', origin)
    small = cx.binary('lt', magnitude, _EPS)
    coincident = cx.temp(1, 1)
    cx.issue('min_cols', coincident, small)
    _math._release(cx, small, magnitude)
    for col in range(3):
        offset = cx.binary('fill', coincident, 10 * _EPS if col == 0 else 0.)
        cx.issue('copy_if', origin.cols(col), offset, coincident)
        cx.release(offset)
    cx.release(coincident)
    toward = cx.binary('neg', origin)
    initial = _unit(cx, toward)
    cx.release(toward)

    half = cx.binary('scale', margin, .5)
    local = _math.emit_mat_t_vec(cx, sphere_mat, initial)
    surface = _math._scale(cx, radius, local)
    padded = _math.emit_scale_add(cx, surface, half, local)
    _math._release(cx, surface, local)
    first = _math.emit_mat_vec(cx, sphere_mat, padded)
    cx.release(padded)
    cx.issue('add', first, sphere, first)

    opposite = cx.binary('neg', initial)
    local = _math.emit_mat_t_vec(cx, ellipsoid_mat, opposite)
    cx.release(opposite)
    weighted = cx.binary('mul', local, axes)
    surface = _unit(cx, weighted)
    cx.release(weighted)
    cx.issue('mul', surface, surface, axes)
    padded = _math.emit_scale_add(cx, surface, half, local)
    _math._release(cx, surface, local, half)
    second = _math.emit_mat_vec(cx, ellipsoid_mat, padded)
    cx.release(padded)
    cx.issue('add', second, ellipsoid, second)
    vertex = cx.binary('sub', first, second)
    _math._release(cx, first, second)

    projection = _math.emit_dot3(cx, vertex, initial)
    possible = cx.temp(1, 1, nl.int32)
    cx.issue('ge', possible, projection, _EPS)
    _math._release(cx, projection, initial)
    cross = _math.emit_cross(cx, origin, vertex)
    _math._release(cx, origin, vertex)
    square = _math.emit_dot3(cx, cross, cross)
    cx.release(cross)
    segment = cx.temp(1, 1, nl.int32)
    cx.issue('lt', segment, square, _EPS)
    cx.issue('mul', segment, segment, possible)
    cx.release(square)
    return possible, segment


def build(m=None, G=1):
    """Wrap the resident emitter for an isolated pair; no contact record is written."""
    cx = _conv.Context(G)
    inputs = tuple(cx.temp(*shape) for shape in ((2, 3), (2, 9), (2, 3), (1, 1)))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(geom_xpos, geom_xmat, geom_size, margin):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((geom_xpos, geom_xmat, geom_size, margin)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    reads = ('geom_xpos', 'geom_xmat', 'geom_size', 'margin')
    writes = ('possible', 'segment')
    cx.instructions['DMA'] += len(reads) + len(writes)
    return _conv.Kernel('sphere_ellipsoid_first_support', reads, writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:4])
