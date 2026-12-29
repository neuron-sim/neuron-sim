"""Which raster pixels two float32 evaluations of the same scene may give to different geoms, and why.

The batch camera intersects each curved geom (sphere, ellipsoid, capsule, cylinder) by its own float32 sequence
of operations; the reference (``render/core/raster/reference.py``) and the device kernel
(``primitives/ray_prim``, ``ray_extra``) use different sequences (``np.einsum`` against Vector-engine
products, ``np.sqrt`` against an rsqrt and a reciprocal, the chip's reciprocal table and Newton step). Each lands
within a bound ``B`` of the exact depth ``t`` of the same float32 inputs, and ``B`` grows without limit at a
silhouette, where the ray grazes the surface. So where two surfaces are within ``B_1 + B_2`` of each other, the
two evaluations may order them differently and show different geoms: two touching capsules of the quick start's
fingers did (r2 camsplitdiag2: geom ids one apart at 3 pixels, depths 3.5e-6 apart). Everywhere else they
must agree, and the images are compared as before.

The bound, first order in the unit roundoff ``u = 2**-24`` (``gamma(n) = n u / (1 - n u)``), for one root of
``a t^2 + 2 b t + c = 0`` in the geom's frame, every quantity evaluated in float64 from the float32 inputs:

1. ``delta = cam_xpos - geom_xpos`` (error ``u |delta|``); origin ``p0 = delta R`` (``gamma(3)`` of the products
   plus ``|R| e_delta``); world ray ``w = cam_xmat d`` (``gamma(3)``) and local ray ``v = w R`` (``gamma(3)`` plus
   ``|R| e_w``); start ``p = p0 + s v`` (``e_p0 + |s| e_v + gamma(2) (|p0| + |s v|)``). The shift ``s`` itself
   cancels: the depth is ``s + root`` for any ``s``.
2. Coefficients over the root's axes (two for a side, three for a cap or sphere; a cap's axis ``z`` is
   ``p_z -+ h``, one more rounding): ``e_a = gamma(n) sum v^2 + 2 sum |v| e_v``,
   ``e_b = gamma(n) sum |v q| + sum (|q| e_v + |v| e_q)``, ``e_c = gamma(n + 1) (sum q^2 + r^2) + 2 sum |q| e_q``.
3. The root moves by ``(e_a t^2 + 2 e_b |t| + e_c) / |q'(t)|`` with ``|q'(t)| = 2 sqrt(det)``,
   ``det = b^2 - a c``; computing it from the coefficients adds ``gamma(2) (b^2 + |a c|) / (2 a sqrt(det))``
   (the discriminant), ``3 u sqrt(det) / a`` (the square root as rsqrt, 1 ulp on the chip, then a correctly
   rounded reciprocal), ``u (|b| + sqrt(det)) / a`` (the numerator) and ``5 u |t|`` (the chip's table reciprocal
   of ``a``, 1 to 2 ulp, and the product); the depth ``s + t`` adds ``u |s + t|``.
4. Where ``det`` is within its own error ``2 |b| e_b + |c| e_a + |a| e_c + gamma(2) (b^2 + |a c|)`` of zero the
   hit itself is uncertain: the root may lie anywhere in ``-b / a -+ sqrt(det + e_det) / a``. A root's validity test
   (a capsule side's ``|z| <= h``, a cap's side of ``h``, a cylinder cap's radius) is uncertain within the error of
   the coordinate it tests; such a root is a possible, not a certain, hit.
5. A cylinder cap is a plane: ``t = (+-h - p_z) / v_z`` with error
   ``(u (h + |p_z|) + e_p_z + |t| e_v_z) / |v_z| + 5 u |t|``.

6. The normal is the direction of the hit point ``p + t v`` (less the capsule's clamped axis point, over the
   ellipsoid's squared half-axes). The point moves by ``e_p + |t| e_v + |v| B + gamma(2) (|p| + |t v|)`` per axis,
   a unit vector ``x / |x|`` by at most ``|dx| / |x|``, and normalising and rotating it to world add
   ``gamma(12)``: ``B_n``. Each evaluation is within ``B_n`` of the exact normal, so two differ by at most
   ``2 B_n``, and their rgb by ``0.7 rgba 2 B_n`` (the shade is ``0.3 + 0.7 max(0, n.l)``, ``|l| = 1``). A
   cylinder's cap normal is exact, but where its side and a cap both reach a pixel (the rim) the normal may be
   either.

Flat primitives (planes, boxes, meshes) give the same float32 depth on both (camsplitdiag2: 0 difference), so
they enter with ``B = 0``. A pixel is ambiguous when more than one geom has a possible hit whose interval
``[t - B, t + B]`` reaches below the smallest upper end ``t + B`` of the certain hits; the geoms it may show are
those. The reference's own winner must be one of them (``ambiguous`` checks it), which tests the bound.
"""

import numpy as np

from neuron_sim.render.core.raster import reference as _reference
from neuron_sim.render.core.raster.static import pixels
from neuron_sim.runtime.layout_render import _hw
from neuron_sim.types import GeomType

U = 2.0 ** -24


def gamma(n):
    return n * U / (1 - n * U)


def _image_rays(model):
    """Camera-frame rays (ncam, height * width, 3) in image order, float64 of the float32 rays."""
    tiles, directions = pixels(model)
    height, width = _hw(model)
    rays = np.zeros((model.ncam, height * width, 3))
    for tile in range(len(tiles.indices)):
        valid = tiles.valid[tile]
        rays[:, tiles.indices[tile, valid]] = directions[:, tile, valid]
    return rays


def _flat(model, data):
    """The reference's image of the flat primitives alone: depth and geom id (nenv, ncam, pixels)."""
    original = _reference.candidates

    def flat_only(m):
        order, rank, flat, _ = original(m)
        return order, rank, flat, ()

    _reference.candidates = flat_only
    try:
        result = _reference._render(model, data)
    finally:
        _reference.candidates = original
    shape = (data.nenv, model.ncam, -1)
    return np.asarray(result.raster_depth, np.float64).reshape(shape), np.asarray(result.raster_geomid).reshape(shape)


class _Roots:
    """Possible hits of one geom per pixel: lists of (t, B, certain) arrays."""

    def __init__(self):
        self.items = []

    def add(self, t, bound, possible, certain, normal=None, surface=0):
        normal = np.zeros_like(t) if normal is None else normal
        self.items.append((t, bound, possible, certain & possible, normal, surface))


def _normal_bound(p, e_p, v, e_v, t, bound, point):
    """Bound on the unit normal ``point / |point|`` of a root: the point ``p + t v`` moves by its rounding and by
    ``|v| bound``; a unit vector moves by at most ``|d point| / |point|``; normalising and rotating it to world add
    ``gamma(12)`` (three squares and their sum, an rsqrt of 1 to 2 ulp, the scale, a three-term rotation)."""
    error = np.sqrt(sum((e_p[..., i] + abs(t) * e_v[..., i] + abs(v[..., i]) * bound
                         + gamma(2) * (abs(p[..., i]) + abs(t * v[..., i]))) ** 2 for i in range(3)))
    length = np.sqrt(sum(x * x for x in point))
    return np.where(length > 0, error / np.where(length > 0, length, 1.), 2.) + gamma(12)


def _quadratic(roots, axes, p, e_p, v, e_v, radius, shift, extra_c=None, valid=None, normal=None, surface=0):
    """Both roots of the quadric over ``axes``; ``valid(t, bound)`` gives (possible, certain) of a root and
    ``normal(t)`` the point whose direction is the surface normal there."""
    n = len(axes)
    q, e_q = [p[..., i] for i in axes], [e_p[..., i] for i in axes]
    if extra_c is not None:
        q[-1], e_q[-1] = extra_c(q[-1], e_q[-1])
    w, e_w = [v[..., i] for i in axes], [e_v[..., i] for i in axes]
    a = sum(x * x for x in w)
    b = sum(x * y for x, y in zip(w, q, strict=True))
    c = sum(y * y for y in q) - radius ** 2
    e_a = gamma(n) * a + 2 * sum(abs(x) * e for x, e in zip(w, e_w, strict=True))
    e_b = (gamma(n) * sum(abs(x * y) for x, y in zip(w, q, strict=True))
           + sum(abs(y) * ex + abs(x) * ey for x, y, ex, ey in zip(w, q, e_w, e_q, strict=True)))
    e_c = gamma(n + 1) * (sum(y * y for y in q) + radius ** 2) + 2 * sum(abs(y) * e for y, e in zip(q, e_q, strict=True))
    det = b * b - a * c
    e_det = 2 * abs(b) * e_b + abs(c) * e_a + abs(a) * e_c + gamma(2) * (b * b + abs(a * c))
    moving = a > 0
    a_safe = np.where(moving, a, 1.)
    root = np.sqrt(np.maximum(det, 0.))
    root_safe = np.where(root > 0, root, 1.)
    certain_hit = moving & (det > e_det)
    possible_hit = moving & (det > -e_det)
    for sign in (-1., 1.):
        t = (-b + sign * root) / a_safe
        depth = shift + t
        bound = ((e_a * t * t + 2 * e_b * abs(t) + e_c) / (2 * root_safe)
                 + (gamma(2) * (b * b + abs(a * c)) / (2 * root_safe) + 3 * U * root + U * (abs(b) + root)) / a_safe
                 + 5 * U * abs(t) + U * abs(depth))
        wide = np.sqrt(np.maximum(det, 0.) + e_det) / a_safe + 5 * U * abs(t) + U * abs(depth)
        bound = np.where(certain_hit, bound, wide)
        possible, certain = valid(t, bound) if valid is not None else (np.ones_like(certain_hit), certain_hit)
        point = normal(t) if normal is not None else [p[..., i] + t * v[..., i] for i in range(3)]
        roots.add(depth, bound, possible_hit & possible & (depth + bound >= 0),
                  certain_hit & certain & (depth - bound >= 0), _normal_bound(p, e_p, v, e_v, t, bound, point), surface)


def _coordinate(p, e_p, v, e_v, t, bound, axis):
    value = p[..., axis] + t * v[..., axis]
    error = e_p[..., axis] + abs(t) * e_v[..., axis] + abs(v[..., axis]) * bound + gamma(2) * (abs(p[..., axis])
                                                                                               + abs(t * v[..., axis]))
    return value, error


def _geom_roots(kind, size, p, e_p, v, e_v, shift):
    roots = _Roots()
    if kind == GeomType.SPHERE:
        _quadratic(roots, (0, 1, 2), p, e_p, v, e_v, size[0], shift)
    elif kind == GeomType.ELLIPSOID:
        scale = np.asarray(size[:3], np.float64)
        q, e_q = p / scale, e_p / scale + U * abs(p / scale)
        w, e_w = v / scale, e_v / scale + U * abs(v / scale)
        _quadratic(roots, (0, 1, 2), q, e_q, w, e_w, 1.0, shift,
                   normal=lambda t: [(q[..., i] + t * w[..., i]) / scale[i] for i in range(3)])
    elif kind == GeomType.CAPSULE:
        radius, half = size[0], size[1]

        def side(t, bound):
            z, e_z = _coordinate(p, e_p, v, e_v, t, bound, 2)
            return abs(z) <= half + e_z, abs(z) < half - e_z

        _quadratic(roots, (0, 1), p, e_p, v, e_v, radius, shift, valid=side,
                   normal=lambda t: [p[..., 0] + t * v[..., 0], p[..., 1] + t * v[..., 1], 0. * t])
        for sign in (1., -1.):
            def cap_axis(z, e_z, sign=sign):
                return z - sign * half, e_z + U * (abs(z) + half)

            def cap(t, bound, sign=sign):
                z, e_z = _coordinate(p, e_p, v, e_v, t, bound, 2)
                return sign * z >= half - e_z, sign * z > half + e_z

            def cap_point(t, sign=sign):
                return [p[..., 0] + t * v[..., 0], p[..., 1] + t * v[..., 1], p[..., 2] + t * v[..., 2] - sign * half]

            _quadratic(roots, (0, 1, 2), p, e_p, v, e_v, radius, shift, extra_c=cap_axis, valid=cap,
                       normal=cap_point)
    elif kind == GeomType.CYLINDER:
        radius, half = size[0], size[1]

        def side(t, bound):
            z, e_z = _coordinate(p, e_p, v, e_v, t, bound, 2)
            return abs(z) <= half + e_z, abs(z) < half - e_z

        _quadratic(roots, (0, 1), p, e_p, v, e_v, radius, shift, valid=side, surface=1,
                   normal=lambda t: [p[..., 0] + t * v[..., 0], p[..., 1] + t * v[..., 1], 0. * t])
        vz = v[..., 2]
        moving = abs(vz) > 0
        vz_safe = np.where(moving, vz, 1.)
        for sign in (1., -1.):
            t = (sign * half - p[..., 2]) / vz_safe
            depth = shift + t
            bound = ((U * (half + abs(p[..., 2])) + e_p[..., 2] + abs(t) * e_v[..., 2]) / abs(vz_safe)
                     + 5 * U * abs(t) + U * abs(depth))
            radial = sum(_coordinate(p, e_p, v, e_v, t, bound, axis)[0] ** 2 for axis in (0, 1))
            e_radial = sum(2 * abs(value) * error for value, error in
                           (_coordinate(p, e_p, v, e_v, t, bound, axis) for axis in (0, 1)))
            e_radial = e_radial + gamma(2) * (radial + radius ** 2)
            possible = moving & (radial <= radius ** 2 + e_radial) & (depth + bound >= 0)
            certain = moving & (radial < radius ** 2 - e_radial) & (depth - bound >= 0)
            # A cap's normal is the axis, exact; where a side root and a cap root of the cylinder both reach the
            # pixel (its rim), the normal may be either (surface 2 against 1).
            roots.add(depth, bound, possible, certain, np.zeros_like(depth), 2)
    else:
        raise ValueError(f'not a curved geom: {kind}')
    return roots


def ambiguous(model, data, expected=None):
    """``(mask, allowed, normal)`` over (nenv, ncam, pixels): ``mask`` marks the ambiguous pixels, ``allowed`` (the
    same shape plus one slot per geom and a last one for no geom) the geoms each may show, and ``normal`` the
    bound on each evaluation's unit normal of the geom ``expected`` shows there (0 on flat primitives, 2 where a
    cylinder's side and cap both reach). ``data`` holds the float32 poses; ``expected`` (the reference's batch
    camera result) is checked against ``allowed``."""
    from neuron_sim.render.core.raster.static import candidates

    model = model.cast(np.float32)
    rays = _image_rays(model)
    nenv, ncam, npix = data.nenv, model.ncam, rays.shape[1]
    flat_depth, flat_geom = _flat(model, data)
    lows, highs, geoms, normals, surfaces = [], [], [], [], []
    hit = flat_depth > 0
    lows.append(np.where(hit, flat_depth, np.inf))
    highs.append(np.where(hit, flat_depth, np.inf))
    geoms.append(np.where(hit, flat_geom, model.ngeom))
    normals.append(np.zeros(hit.shape))
    surfaces.append(np.zeros(hit.shape, np.int8))
    cam_pos = np.asarray(data.cam_xpos, np.float64)
    cam_mat = np.asarray(data.cam_xmat, np.float64).reshape(nenv, ncam, 3, 3)
    world = np.einsum('ecij,cpj->ecpi', cam_mat, rays)
    e_world = gamma(3) * np.einsum('ecij,cpj->ecpi', abs(cam_mat), abs(rays))
    for kind, group in candidates(model)[3]:
        for geom in group:
            geom = int(geom)
            rotation = np.asarray(data.geom_xmat, np.float64).reshape(nenv, -1, 3, 3)[:, geom]
            delta = cam_pos - np.asarray(data.geom_xpos, np.float64)[:, None, geom]
            e_delta = U * abs(delta)
            origin = np.einsum('eci,eij->ecj', delta, rotation)[:, :, None]
            e_origin = (gamma(3) * np.einsum('eci,eij->ecj', abs(delta), abs(rotation))
                        + np.einsum('eci,eij->ecj', e_delta, abs(rotation)))[:, :, None]
            vec = np.einsum('ecpi,eij->ecpj', world, rotation)
            e_vec = (gamma(3) * np.einsum('ecpi,eij->ecpj', abs(world), abs(rotation))
                     + np.einsum('ecpi,eij->ecpj', e_world, abs(rotation)))
            speed = np.linalg.norm(vec, axis=-1)
            rbound = float(model.geom_rbound[geom])
            projection = -np.sum(origin * vec, axis=-1) / speed
            shift = np.maximum(projection - rbound, 0) / speed
            start = origin + shift[..., None] * vec
            e_start = e_origin + shift[..., None] * e_vec + gamma(2) * (abs(origin) + abs(shift[..., None] * vec))
            roots = _geom_roots(kind, model.geom_size[geom], start, e_start, vec, e_vec, shift)
            for t, bound, possible, certain, normal, surface in roots.items:
                lows.append(np.where(possible, t - bound, np.inf))
                highs.append(np.where(certain, t + bound, np.inf))
                geoms.append(np.full(t.shape, geom))
                normals.append(normal)
                surfaces.append(np.full(t.shape, surface, np.int8))
    low, high, geom = np.stack(lows, -1), np.stack(highs, -1), np.stack(geoms, -1)
    ceiling = high.min(axis=-1, keepdims=True)
    reach = low <= ceiling
    allowed = np.zeros((nenv, ncam, npix, model.ngeom + 1), bool)
    env, cam, pix, slot = np.nonzero(reach)
    allowed[env, cam, pix, geom[env, cam, pix, slot]] = True
    # No certain hit: the pixel may also show nothing.
    allowed[..., model.ngeom] |= ~np.isfinite(ceiling[..., 0])
    mask = allowed.sum(-1) > 1
    normal, surface = np.stack(normals, -1), np.stack(surfaces, -1)
    if expected is None:
        own = reach
    else:
        shown = np.asarray(expected.raster_geomid).reshape(nenv, ncam, npix)
        shown = np.where(shown >= 0, shown, model.ngeom)
        inside = np.take_along_axis(allowed, shown[..., None], -1)[..., 0]
        if not inside.all():
            raise AssertionError(f'the reference shows a geom outside the derived set at {int((~inside).sum())} '
                                 f'pixels: the bound is wrong')
        own = reach & (geom == shown[..., None])
    bound = np.where(own, normal, 0.).max(-1)
    rim = (own & (surface == 1)).any(-1) & (own & (surface == 2)).any(-1)
    return mask, allowed, np.where(rim, 2., bound)


def check_images(drawn, reference, model, data, expected, tolerance):
    """Compare a device's raster images ``drawn`` with the reference's (dicts of the four ``raster_*`` arrays):
    at an ambiguous pixel the device must show an allowed geom; elsewhere the geom ids are equal, and the normal
    and rgb may differ by the derived normal bound of both evaluations (``2 B_n``, triangle inequality through
    the exact normal; the rgb by its shade, ``0.7 * rgba * 2 B_n``) beyond ``tolerance(name, drawn, reference)``,
    the caller's usual comparison, which must pass on what is left. Returns the number of ambiguous pixels."""
    mask, allowed, normal = ambiguous(model, data, expected)
    nenv, ncam, npix = mask.shape
    shown = np.asarray(drawn["raster_geomid"]).reshape(mask.shape)
    shown = np.where(shown >= 0, shown, model.ngeom)
    outside = ~np.take_along_axis(allowed, shown[..., None], -1)[..., 0]
    assert not outside.any(), f'{int(outside.sum())} pixels show a geom outside the derived set'
    drawn = {name: np.array(value) for name, value in drawn.items()}
    reference = {name: np.asarray(value) for name, value in reference.items()}
    geom = np.asarray(reference["raster_geomid"]).reshape(mask.shape)
    colour = np.where(geom[..., None] >= 0, model.geom_rgba[np.maximum(geom, 0), :3], 0.)
    for name in drawn:
        tail = (3,) if name in ("raster_rgb", "raster_normal") else ()
        value = drawn[name].reshape(*mask.shape, *tail)
        want = reference[name].reshape(*mask.shape, *tail)
        value[mask] = want[mask]
        if name in ("raster_normal", "raster_rgb"):
            slack = 2 * normal[..., None] * (0.7 * colour if name == "raster_rgb" else 1.)
            near = np.abs(value - want) <= slack
            conditioned = ~mask & (normal > 0)
            fix = conditioned[..., None] & near
            value[fix] = want[fix]
    tolerance(drawn, reference)
    return int(mask.sum())
