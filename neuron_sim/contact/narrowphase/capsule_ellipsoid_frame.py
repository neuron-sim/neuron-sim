# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched support points; batched EPA face map; C -> NumPy, explicit environment axis, static loops;
#   specialized simplex, EPA and edge clipping.
"""Capsule core distance and contact frame in the production candidate path."""

import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.contact.narrowphase import capsule_ellipsoid_pair as pair
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase.native_capsule_cylinder_pair import _closest, execute_ops
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _frame
from neuron_sim.primitives.prim_rsqrt import emit_normalize3

OPERATOR = Operator(
    name="capsule_ellipsoid_frame",
    summary="Distance, midpoint and contact frame of one capsule and ellipsoid pair, shallow or deep.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

__all__ = ('emit', 'execute_ops')


def _core(cx, poses, tolerance, iterations):
    work = pair._Work(cx)
    op = work.op
    delta = op('neg', poses[0])
    center = tuple(delta.cols(idx) for idx in range(3))
    coords = tuple(work.temp(1, 4) for _ in range(6))
    weights = work.temp(1, 4)
    for tile in (*coords, weights):
        cx.issue('fill', tile, tile, 0.)
    live = work.constant(1.)
    direction = tuple(op('copy', val) for val in center)
    coincident = op('lt', work.dotv(direction, direction), 1e-30)
    for idx, component in enumerate(direction):
        cx.issue('copy_if', component, work.constant(float(idx == 0)), coincident)
    work.keep(*coords, weights, live, *direction)
    start = len(cx.ops)
    active = op('greater', weights, work.constant(0.))
    initial = op('le', work.sum(active), 0.)
    square = work.dotv(direction, direction)
    safe = op('ge', square, 1e-30)
    inverse = work.rsqrt(work.choose(safe, square, 1.))
    axis = tuple(work.choose(safe, op('mul', op('neg', value), inverse), float(idx == 0))
                 for idx, value in enumerate(direction))
    support = pair._support(work, poses, axis, core=True, normalized=True)
    gap = work.dotv(direction, tuple(op('sub', value, vertex)
                                     for value, vertex in zip(direction, support[:3], strict=True)))
    stop = op('mul', op('le', initial, 0.), op('lt', gap, .5 * tolerance ** 2))
    cx.issue('copy_if', live, work.constant(0.), stop)
    vacant = op('le', active, 0.)
    insert = op('mul', live, work.equal(work.index(vacant), work.ramp(4)))
    for tile, value in zip(coords, support, strict=True):
        cx.issue('copy_if', tile, work.expand(value, (1, 4)), insert)
    new, point = _closest(work, coords[:3], op('add', active, insert))
    cx.issue('copy_if', weights, new, work.expand(live, (1, 4)))
    for target, value in zip(direction, point, strict=True):
        cx.issue('copy_if', target, value, live)
    same = op('mul', op('le', initial, 0.), op('le', op('abs', op('sub', work.dotv(point, point), square)), 0.))
    full = op('ge', work.sum(op('greater', weights, work.constant(0.))), 4.)
    tiny = op('lt', work.dotv(point, point), 1e-30)
    cx.issue('copy_if', live, work.constant(0.), op('ge', op('add', same, op('add', tiny, full)), 1.))
    body = tuple(cx.ops[start:])
    cx.ops[start:] = [('ccd_loop', None, iterations, body)]
    work.keep(*coords, weights)
    active = op('greater', weights, work.constant(0.))
    count = work.sum(active)
    fields = tuple(work.sum(op('mul', weights, val)) for val in coords)
    delta = work.own(_math._join(cx, *fields[:3]))
    normal, length = (work.own(tile) for tile in emit_normalize3(cx, op('neg', delta)))
    deep = op('ge', op('add', op('ge', count, 4.), op('le', length, tolerance)), 1.)
    dist = op('sub', length, poses[2].cols(0))
    radius = op('scale', poses[2].cols(0), .5)
    pos = op('add', work.own(_math._join(cx, *fields[3:])), op('mul', radius, normal))
    work.keep(deep, dist, pos, normal)
    return deep, dist, pos, normal


def emit(cx, pos1, mat1, size1, pos2, mat2, size2, *, ccd_iterations=35, ccd_tolerance=1e-6, margin=0.):
    """Emit into a Context lowered by execute_ops; only valid lanes carry contact geometry.

    Borrow six pair-local pose/size tiles; return owned validity, distance, midpoint and frame.
    A lane is valid when its distance is below ``margin`` (the pair's static margin plus gap). The deep
    branch runs at zero margin: inflating both shapes by half the margin moves the depth by exactly the
    margin along the same normal and leaves the midpoint in place, so the distance is the same.
    """
    relative_center = cx.binary('sub', pos2, pos1)
    poses = relative_center, mat1, size1, mat2, size2
    deep, distance, midpoint, direction = _core(cx, poses, ccd_tolerance, ccd_iterations)
    flags = cx.temp(1, 1, nl.int32)
    start = len(cx.ops)
    simplex, count = pair._gjk(cx, poses, ccd_tolerance, ccd_iterations)
    witness = pair._epa(cx, poses, simplex, count, ccd_tolerance, min(ccd_iterations, 1000))
    _math._release(cx, *simplex, count)
    dist = cx.binary('neg', witness[6])
    cx.issue('copy_if', distance, dist, deep)
    for col in range(3):
        cx.issue('copy_if', direction.cols(col), witness[col], deep)
        cx.issue('copy_if', midpoint.cols(col), witness[3+col], deep)
    body = tuple(cx.ops[start:])
    cx.ops[start:] = [('ccd_if', flags.ref(), deep.ref(), body)]
    _math._release(cx, *witness, dist, flags, deep, relative_center)
    cx.issue('add', midpoint, midpoint, pos1)
    work = pair._Work(cx)
    frame = work.own(_frame(cx, direction))
    valid = work.op('lt', distance, float(margin))
    active = work.temp(1, 1, nl.int32)
    cx.issue('copy', active, valid)
    outputs = (active, *(work.choose(valid, field, 0.) for field in (distance, midpoint, frame)))
    _math._release(cx, midpoint, distance, direction)
    work.keep(*outputs)
    return outputs
