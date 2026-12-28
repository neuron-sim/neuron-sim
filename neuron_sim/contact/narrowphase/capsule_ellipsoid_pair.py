# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched support points; batched EPA face map; C -> NumPy, explicit environment axis, static loops;
#   specialized simplex, EPA and edge clipping.
"""Pair-local capsule–ellipsoid CCD; the capsule owns the first witness."""

from itertools import combinations

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase.native_capsule_cylinder_pair import _closest, _find, _Geometry, execute_ops
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _column, _frame
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="capsule_ellipsoid_pair",
    summary="Native convex contact of one capsule and ellipsoid pair, with the capsule as first body.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_capsule_ellipsoid_pair', ('pos1', 'mat1', 'size1', 'pos2', 'mat2', 'size2'),
                  ('valid', 'cand_dist', 'cand_pos', 'cand_frame'))


def _rounded_sqrt(cx, x):
    """The correctly rounded float32 ``sqrt(x)``.

    The GpSimd square root is correctly rounded on Trainium2 and in the NKI simulator (all of 131072 samples over
    [1e-8, 10], 2026-12-28), but the compiler's simulation of it is up to 7 ulp off in [2**-40, 2**40] and far more
    outside. One correction with the exact residual ``x - s * s`` (Dekker's product on a 12-bit split, exact for
    ``x`` in [2**-102, 2**126)) changes nothing where ``s`` is correctly rounded and, in the compiler's simulation,
    lands on the correctly rounded root for all samples in [2**-60, 2**50] and within 1 ulp in [2**-80, 2**80].
    """
    root = cx.temp(*x.shape)
    cx.ops.append(('convex_sqrt', root.ref(), x.ref(), None))
    cx.instructions['GpSimd'] += 1
    product = cx.binary('mul', root, root)
    high = cx.binary('mask_bits', root, 0xfffff000)
    low = cx.binary('sub', root, high)
    error = cx.binary('mul', high, high)
    cx.issue('sub', error, error, product)
    cross = cx.binary('mul', high, low)
    cx.issue('scale', cross, cross, 2.)
    cx.issue('add', error, error, cross)
    cx.issue('mul', cross, low, low)
    cx.issue('add', error, error, cross)
    residual = cx.binary('sub', x, product)
    cx.issue('sub', residual, residual, error)
    cx.issue('recip_exact', cross, root)
    cx.issue('scale', cross, cross, .5)
    cx.issue('mul', residual, residual, cross)
    cx.issue('add', root, root, residual)
    for tile in (product, high, low, error, cross, residual):
        cx.release(tile)
    return root


def _rounded_rsqrt(cx, x):
    """``1 / sqrt(x)`` as two correctly rounded float32 steps, :func:`_rounded_sqrt` and the Vector reciprocal
    (correctly rounded on Trainium2, in the NKI simulator and in the compiler's simulation).

    This is the value NumPy's ``1 / np.sqrt(x)`` and the NKI simulator's rsqrt table give.
    """
    root = _rounded_sqrt(cx, x)
    inverse = cx.binary('recip_exact', root)
    cx.release(root)
    return inverse


def _rounded_recip(cx, x):
    """The correctly rounded float32 ``1 / x`` of the Vector engine, the simulator's reciprocal table value."""
    return cx.binary('recip_exact', x)


def _rsqrt_seeded(cx, x):
    """``emit_rsqrt`` seeded with :func:`_rounded_rsqrt` instead of the Scalar-engine table.

    The GJK and EPA loops of the ellipsoid pairs converge on smooth surfaces only as far as float32 resolves their
    support points (a contact normal to about sqrt(float32 epsilon)), so the last bit of a normalization decides
    where they stop. The NKI simulator's table is NumPy's ``1 / np.sqrt(x)``; the Trainium2 table is an
    approximation, and after the two Newton steps the root equals the simulator's for 64% of samples against 79%
    in the simulator (131072 samples over [1e-8, 10], 2026-12-28). That moved the chip's capsule-ellipsoid margin
    contact by 2.88e-5 in position and 4.2e-4 in normal, and the sphere-ellipsoid near-surface normal by 2.06e-5,
    from the simulator's. Seeded with the simulator's value, the chip takes the simulator's path: those contacts
    match the simulator to 6e-8 (the sphere's bit for bit).
    """
    return emit_rsqrt(cx, x, seed=_rounded_rsqrt)


def _recip_seeded(cx, x):
    """``emit_recip`` seeded with the correctly rounded reciprocal instead of the Scalar-engine table.

    The NKI simulator's table is the correctly rounded reciprocal; on Trainium2 the table plus its Newton step equals
    it for 63% of samples (131072 samples over [1e-8, 10], 2026-12-28).
    """
    return emit_recip(cx, x, seed=_rounded_recip)


class _Work(_Geometry):
    """``_Geometry`` whose unit vectors and reciprocals take the same float32 values on the chip as in the
    simulator (see :func:`_rsqrt_seeded`)."""

    def unit(self, components):
        square = self.dotv(components, components)
        safe = self.op('ge', square, 1e-30)
        inverse = self.own(_rsqrt_seeded(self.cx, self.choose(safe, square, 1.)))
        return tuple(self.choose(safe, self.op('mul', val, inverse), float(idx == 0))
                     for idx, val in enumerate(components))

    def inverse(self, value):
        mask = self.op('ge', self.op('abs', value), 2.**-126)
        safe = self.choose(mask, value, 1.)
        return self.choose(mask, self.own(_recip_seeded(self.cx, safe)), 0.)

    def rsqrt(self, value):
        """NumPy's ``1 / np.sqrt(value)``, the simulator's value of the GpSimd ``rsqrt_exact``."""
        return self.own(_rounded_rsqrt(self.cx, value))


def _support(work, poses, direction, core=False, normalized=False):
    """Both support points are in world axes relative to the capsule center."""
    cx = work.cx
    center, cap_mat, cap_size, ell_mat, ell_size = poses
    axis = work.own(_math._join(cx, *(direction if normalized else work.unit(direction))))

    local = work.own(_math.emit_mat_t_vec(cx, cap_mat, axis))
    endpoint = work.op('mul', work.sign(local.cols(2)), cap_size.cols(1))
    if core:
        first = work.op('mul', work.own(_column(cx, cap_mat, 2)), endpoint)
    else:
        cap = work.op('mul', cap_size.cols(0), local)
        cap = work.own(_math._join(cx, cap.cols(0), cap.cols(1), work.op('add', cap.cols(2), endpoint)))
        first = work.own(_math.emit_mat_vec(cx, cap_mat, cap))
    local = work.own(_math.emit_mat_t_vec(cx, ell_mat, work.op('neg', axis)))
    scaled = work.op('mul', ell_size, local)
    square = work.own(_math.emit_dot3(cx, scaled, scaled))
    nonzero = work.op('ge', square, 1e-30)
    inverse = work.own(_rsqrt_seeded(cx, work.choose(nonzero, square, 1.)))
    offset = work.op('mul', scaled, work.op('mul', inverse, ell_size))
    fallback = work.own(_math._join(cx, ell_size.cols(0), work.constant(0.), work.constant(0.)))
    offset = work.choose(nonzero, offset, fallback)
    second = work.op('add', center, work.own(_math.emit_mat_vec(cx, ell_mat, offset)))
    delta = work.op('sub', first, second)
    midpoint = work.op('scale', work.op('add', first, second), .5)
    return tuple(tile.cols(idx) for tile in (delta, midpoint) for idx in range(3))


def _gjk(cx, poses, tolerance, iterations, core=False):
    work = _Work(cx)
    op = work.op
    delta = op('neg', poses[0])
    center = tuple(delta.cols(idx) for idx in range(3))
    coords = tuple(work.temp(1, 4) for _ in range(6))
    weights = work.temp(1, 4)
    for tile in (*coords, weights):
        cx.issue('fill', tile, tile, 0.)
    live, separated = work.constant(1.), work.constant(0.)
    direction = tuple(op('copy', val) for val in center)
    coincident = op('lt', work.dotv(direction, direction), 1e-30)
    for idx, component in enumerate(direction):
        cx.issue('copy_if', component, work.constant(float(idx == 0)), coincident)
    work.keep(*coords, weights, live, separated, *direction)
    start = len(cx.ops)
    active = op('greater', weights, work.constant(0.))
    initial = op('le', work.sum(active), 0.)
    support = _support(work, poses, tuple(op('neg', val) for val in direction), core)
    vertex = support[:3]
    square = work.dotv(direction, direction)
    lower = work.dotv(direction, vertex)
    outside = op('greater', lower, work.constant(0.))
    cx.issue('copy_if', separated, work.constant(1.), op('mul', live, outside))
    stop = op('mul', op('le', initial, 0.), op('lt', op('sub', square, lower), .5 * tolerance ** 2))
    cx.issue('copy_if', live, work.constant(0.), stop if core else op('ge', op('add', stop, outside), 1.))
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
    limit = work.choose(op('ge', work.sum(op('greater', weights, work.constant(0.))), 2.),
                        work.constant(tolerance ** 2), 1e-30)
    tiny = op('greater', work.constant(1e-30) if core else limit, work.dotv(point, point))
    cx.issue('copy_if', live, work.constant(0.), op('ge', op('add', same, op('add', tiny, full)), 1.))
    body = tuple(cx.ops[start:])
    cx.ops[start:] = [('ccd_loop', None, iterations, body)]
    work.keep(*coords, weights, separated, *direction)
    active = op('greater', weights, work.constant(0.))
    count = work.sum(active)
    if core:
        fields = tuple(work.sum(op('mul', weights, val)) for val in coords)
        delta = work.own(_math._join(cx, *fields[:3]))
        normal, length = (work.own(tile) for tile in emit_normalize3(cx, op('neg', delta)))
        deep = op('ge', op('add', op('ge', count, 4.), op('le', length, tolerance)), 1.)
        dist = op('sub', length, poses[2].cols(0))
        radius = op('scale', poses[2].cols(0), .5)
        pos = op('add', work.own(_math._join(cx, *fields[3:])), op('mul', radius, normal))
        work.keep(deep, dist, pos, normal)
        return deep, dist, pos, normal
    residual = work.dotv(direction, direction)
    support = _support(work, poses, tuple(op('neg', val) for val in direction))
    enclosed = op('ge', count, 4.)
    close = op('le', residual, tolerance ** 2)
    plane_ok = op('le', work.dotv(direction, support[:3]), 0.)
    touching = op('ge', op('add', plane_ok, op('lt', residual, 1e-30)), 1.)
    hit = op('ge', op('add', enclosed, op('mul', close, touching)), 1.)
    count = work.choose(op('mul', hit, op('le', separated, 0.)), count, 0.)
    priority = op('sub', op('scale', active, 4.), work.ramp(4))
    order = []
    for _ in range(4):
        idx = work.index(priority)
        order.append(idx)
        priority = work.choose(work.equal(idx, work.ramp(4)), op('fill', priority, -8.), priority)
    indices = work.own(_math._join(cx, *order))
    packed = tuple(work.gather(tile, indices) for tile in coords)
    work.keep(*packed, count)
    return packed, count


def _segment_seed(work, poses, vertices, count):
    op = work.op

    def diff(left, right):
        return tuple(op('sub', first, second) for first, second in zip(left, right, strict=True))

    origin, end = (tuple(tile.cols(idx) for tile in vertices[:3]) for idx in range(2))
    edge = diff(end, origin)
    sector = tuple(diff(tuple(tile.cols(idx) for tile in vertices[:3]), origin) for idx in range(2, 5))

    def volumes(triangle):
        return tuple(work.dotv(triangle[idx], work.crossv(triangle[(idx + 1) % 3], edge)) for idx in range(3))

    def encloses(det, tol):
        positive, negative = work.constant(1.), work.constant(1.)
        for value in det:
            positive = op('mul', positive, op('ge', op('sub', value, tol), 0.))
            negative = op('mul', negative, op('le', op('add', value, tol), 0.))
        return op('ge', op('add', positive, negative), 1.)

    square = work.dotv(edge, edge)
    length = work.dotv(work.unit(edge), edge)
    tol = op('scale', op('mul', square, length), 1e-15)
    det = volumes(sector)
    retry = op('mul', work.equal(count, work.constant(2.)), op('le', encloses(det, tol), 0.))
    start = work.index(op('neg', work.own(_math._join(work.cx, *det))))
    order = [start]
    for _ in range(2):
        following = op('offset', order[-1], 1.)
        order.append(work.choose(op('ge', following, 3.), op('offset', following, -3.), following))
    triangle = tuple(diff(tuple(work.gather(tile.cols(2, 3), idx) for tile in vertices[:3]), origin) for idx in order)
    side = diff(triangle[1], triangle[0])
    sign = work.sign(op('sub', work.dotv(triangle[2], edge), op('scale', square, .5)))
    tilt = op('scale', op('mul', sign, work.dotv(work.unit(side), side)), .001)
    new = _support(work, poses, work.along(work.crossv(side, edge), tilt, edge))
    relative = diff(new[:3], origin)
    for idx in range(3):
        accepted = encloses(volumes(triangle[:idx] + (relative,) + triangle[idx+1:]), tol)
        mask = op('mul', retry, accepted)
        slots = op('mul', mask, work.equal(order[idx], work.ramp(3)))
        for tile, value in zip(vertices, new, strict=True):
            work.cx.issue('copy_if', tile.cols(2, 3), work.expand(value, (1, 3)), slots)
        retry = op('mul', retry, op('le', accepted, 0.))
    reject = op('mul', retry, op('le', encloses(det, work.constant(0.)), 0.))
    return work.choose(reject, work.constant(0.), count)


def _epa(cx, poses, simplex, count, tolerance, iterations):
    """Expand the native enclosing polytope; store shared vertices only once."""
    work = _Work(cx)
    op = work.op
    width = 5 + iterations
    capacity = ((2 * width + 7) // 8) * 8
    zero = work.constant(0.)

    def diff(first, second):
        return tuple(op('sub', val, alt) for val, alt in zip(first, second, strict=True))

    def support(direction):
        return _support(work, poses, direction)

    def pick(mask, first, second):
        return tuple(work.choose(mask, val, alt) for val, alt in zip(first, second, strict=True))

    verts = tuple(work.temp(1, width) for _ in simplex)
    for tile, src in zip(verts, simplex, strict=True):
        cx.issue('fill', tile, tile, 0.)
        cx.issue('copy', tile.cols(0, 4), src)
    first, second, third = (tuple(val.cols(idx) for val in verts[:3]) for idx in range(3))
    edge = diff(second, first)
    line = work.unit(edge)
    normal = work.crossv(edge, diff(third, first))
    magnitude = work.own(_math._join(cx, *(op('abs', val) for val in line)))
    least = work.index(op('neg', magnitude))
    basis = tuple(work.equal(least, work.constant(idx)) for idx in range(3))
    equator = work.crossv(basis, line)
    two = work.equal(count, work.constant(2.))
    for idx in range(2, 5):
        direction = pick(two, equator, normal if idx == 3 else tuple(op('neg', val) for val in normal))
        fields = support(direction)
        mask = op('mul', op('le', count, float(idx)), op('lt', count, 4.))
        for tile, val in zip(verts, fields, strict=True):
            cx.issue('copy_if', tile.cols(idx), val, mask)
        cross = work.crossv(line, equator)
        rotated = tuple(op('add', op('scale', val, -.5), op('scale', orth, .86602540378))
                        for val, orth in zip(equator, cross, strict=True))
        equator = work.along(rotated, op('scale', work.dotv(line, equator), 1.5), line)
        work.keep(*verts, zero, *normal, *line, two, *equator)

    count = _segment_seed(work, poses, verts, count)
    work.keep(*verts, zero, count)
    initial = tuple(combinations(range(5), 3))
    faces = [work.temp(1, capacity) for _ in range(3)]
    for corner, tile in enumerate(faces):
        cx.issue('fill', tile, tile, 0.)
        cx.issue('copy', tile.cols(0, len(initial)), work.table([face[corner] for face in initial]))
    corners = [tuple(work.gather(val, idx) for val in verts[:3]) for idx in faces]
    normal = work.crossv(diff(corners[1], corners[0]), diff(corners[2], corners[0]))
    positive, negative = zero, zero
    four = work.equal(count, work.constant(4.))
    center = tuple(work.choose(four, op('scale', work.sum(val.cols(0, 4)), .25),
                               op('scale', work.sum(val.cols(0, 5)), .2)) for val in verts[:3])
    seed = (*verts, *faces, zero, four, *normal, *corners[0], *center, count)
    work.keep(*seed)
    for idx in range(5):
        delta = diff(tuple(val.cols(idx) for val in verts[:3]), corners[0])
        offset = work.dotv(normal, delta)
        other = work.constant(1.)
        for face in faces:
            other = op('mul', other, op('ge', op('abs', op('offset', face, -float(idx))), .5))
        if idx == 4:
            other = op('mul', other, op('le', four, 0.))
        positive = op('add', positive, op('mul', other, op('greater', offset, zero)))
        negative = op('add', negative, op('mul', other, op('lt', offset, 0.)))
        work.keep(*seed, positive, negative)
    ids = op('copy', work.ids(capacity))
    active = op('mul', op('lt', ids, float(len(initial))), op('le', op('mul', positive, negative), 0.))
    active = op('mul', active, op('le', op('add', faces[2], four), 4.))
    floor, upper = work.constant(0.), work.constant(3.4e38)
    live = op('ge', count, 2.)
    cursor = work.constant(5.)
    witness = tuple(work.constant(0.) for _ in range(7))
    vramp = op('copy', work.ids(width))
    ranks = op('offset', ids, 1.)
    state = (*verts, *faces, active, floor, upper, live, cursor, *witness, vramp, ranks, zero, *center)
    work.keep(*state)
    start = len(cx.ops)
    corners = [tuple(work.gather(val, idx) for val in verts[:3]) for idx in faces]
    edges = tuple(diff(corners[(idx+1) % 3], corners[idx]) for idx in range(3))
    squares = tuple(work.dotv(edge, edge) for edge in edges)
    use_first = op('mul', op('ge', op('sub', squares[0], squares[1]), 0.),
                    op('ge', op('sub', squares[0], squares[2]), 0.))
    use_second = op('ge', op('sub', squares[1], squares[2]), 0.)
    first_edge = pick(use_first, edges[1], pick(use_second, edges[2], edges[0]))
    next_edge = pick(use_first, edges[2], pick(use_second, edges[0], edges[1]))
    vertex = pick(use_first, corners[2], pick(use_second, corners[0], corners[1]))
    normal = work.crossv(first_edge, next_edge)
    scale = op('mul', work.dotv(normal, vertex), work.inverse(work.dotv(normal, normal)))
    outward = work.dotv(normal, diff(corners[0], center))
    scale = op('mul', op('abs', scale), work.sign(outward))
    projections = tuple(op('mul', val, scale) for val in normal)
    squared = work.dotv(projections, projections)
    work.keep(*state, *projections, squared, outward)
    eligible = op('mul', active, op('ge', op('sub', squared, floor), 0.))
    best = work.index(work.choose(eligible, op('neg', squared), -3.4e38))
    projection = tuple(work.gather(val, best) for val in projections)
    direction = work.unit(projection)
    depth = work.dotv(projection, direction)
    keep = op('mul', work.gather(eligible, best), op('le', op('sub', depth, upper), 0.))
    keep = op('mul', keep, op('greater', depth, zero))
    cx.issue('mul', live, live, keep)
    fields = _support(work, poses, direction, normalized=True)
    bound = work.dotv(direction, fields[:3])
    first_iteration = work.equal(cursor, work.constant(5.))
    bad_seed = op('mul', first_iteration, op('lt', op('sub', bound, depth), -tolerance))
    cx.issue('mul', live, live, op('le', bad_seed, 0.))
    selected = [work.gather(idx, best) for idx in faces]
    chosen = [tuple(work.gather(val, idx) for val in verts) for idx in selected]
    edge, other = diff(chosen[1][:3], chosen[0][:3]), diff(chosen[2][:3], chosen[0][:3])
    area = work.crossv(other, edge)
    inverse = work.inverse(work.dotv(area, area))
    delta = diff(projection, chosen[0][:3])
    second = op('mul', work.dotv(work.crossv(other, delta), area), inverse)
    third = op('mul', work.dotv(work.crossv(delta, edge), area), inverse)
    for idx in range(6):
        val = op('add', chosen[0][idx], op('mul', second, op('sub', chosen[1][idx], chosen[0][idx])))
        val = op('add', val, op('mul', third, op('sub', chosen[2][idx], chosen[0][idx])))
        cx.issue('copy_if', witness[idx], val, live)
    cx.issue('copy_if', witness[6], depth, live)
    cx.issue('mul', live, live, op('ge', op('sub', bound, depth), tolerance))
    cx.issue('copy', floor, work.gather(squared, best))
    cx.issue('copy_if', upper, bound, op('greater', upper, bound))
    advance = op('sub', work.dotv(projections, fields[:3]), squared)
    lengths = work.dotv(projections, work.unit(projections))
    face_tol = op('scale', lengths, 1e-7)
    threshold = work.choose(op('ge', face_tol, 1e-15), face_tol, 1e-15)
    visible = op('mul', active, op('greater', advance, threshold))
    mask = work.expand(work.equal(vramp, cursor), (1, width))
    for tile, val in zip(verts, fields, strict=True):
        cx.issue('copy_if', tile, work.expand(val, (1, width)), mask)
    work.keep(*state, visible, outward)

    flipped = op('lt', outward, 0.)
    second = work.choose(flipped, faces[2], faces[1])
    third = work.choose(flipped, faces[1], faces[2])
    starts = work.own(_math._join(cx, faces[0], second, third))
    ends = work.own(_math._join(cx, second, third, faces[0]))
    visible3 = work.own(_math._join(cx, visible, visible, visible))
    keys = work.choose(visible3, op('add', op('scale', starts, width), ends), -1.)
    reverse = work.choose(visible3, op('add', op('scale', ends, width), starts), -2.)
    horizon = op('mul', visible3, op('ge', _find(work, keys, reverse), float(3 * capacity)))
    keep = work.own(_math._join(cx, op('sub', active, visible), horizon))
    work.keep(*state, starts, ends, keep)
    ones = op('fill', keep, 1.)
    prefix = work.custom('ccd_scan', work.temp(*keep.shape), ones, keep, count=cx.G)
    packed = _find(work, work.choose(keep, prefix, -1.), ranks)
    valid = op('lt', packed, float(4 * capacity))
    index = work.choose(valid, packed, 0.)
    new = (work.expand(cursor, starts.shape), starts, ends)
    for tile, incoming in zip(faces, new, strict=True):
        source = work.own(_math._join(cx, tile, incoming))
        cx.issue('copy', tile, work.gather(source, index))
    cx.issue('copy', active, valid)
    cx.issue('offset', cursor, cursor, 1.)
    body = tuple(cx.ops[start:])
    cx.ops[start:] = [('ccd_loop', None, iterations, body)]
    work.keep(*witness)
    return witness


def emit(cx, pos1, mat1, size1, pos2, mat2, size2, *, ccd_iterations=35, ccd_tolerance=1e-6):
    """Emit into a Context lowered by execute_ops; only valid lanes carry contact geometry.

    Borrow six pair-local pose/size tiles; return owned validity, distance, midpoint and frame.
    """
    relative_center = cx.binary('sub', pos2, pos1)
    poses = relative_center, mat1, size1, mat2, size2
    deep, distance, midpoint, direction = _gjk(cx, poses, ccd_tolerance, ccd_iterations, core=True)
    flags = cx.temp(1, 1, nl.int32)
    start = len(cx.ops)
    simplex, count = _gjk(cx, poses, ccd_tolerance, ccd_iterations)
    witness = _epa(cx, poses, simplex, count, ccd_tolerance, min(ccd_iterations, 1000))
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
    work = _Work(cx)
    frame = work.own(_frame(cx, direction))
    valid = work.op('lt', distance, 0.)
    active = work.temp(1, 1, nl.int32)
    cx.issue('copy', active, valid)
    outputs = (active, *(work.choose(valid, field, 0.) for field in (distance, midpoint, frame)))
    _math._release(cx, midpoint, distance, direction)
    work.keep(*outputs)
    return outputs


def build(m=None, G=1):
    cx = _conv.Context(G)
    inputs = tuple(cx.temp(1, width) for width in (3, 9, 3, 3, 9, 3))
    options = {} if m is None else dict(ccd_iterations=int(m.opt.ccd_iterations),
                                        ccd_tolerance=float(m.opt.ccd_tolerance))
    ports = tuple(tile.slot for tile in emit(cx, *inputs, **options))
    ops, shapes, types = tuple(cx.ops), tuple(cx.shapes), tuple(cx.dtypes)

    @nki.jit
    def kernel(pos1, mat1, size1, pos2, mat2, size2):
        slots = [nl.ndarray(shape, types[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        for idx, field in enumerate((pos1, mat1, size1, pos2, mat2, size2)):
            nisa.dma_copy(dst=slots[idx], src=field)
        execute_ops(slots, ops)
        results = []
        for port in ports:
            field = nl.ndarray(shapes[port], types[port], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[port])
            results.append(field)
        return tuple(results)

    cx.instructions['DMA'] += len(inputs) + len(ports)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:len(inputs)])
