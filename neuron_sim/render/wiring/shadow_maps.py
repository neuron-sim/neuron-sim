"""Shadow maps of the shadow step: light-space depth maps of the scene and the visibility they give.

``Options(shadows=True, shadow_map=...)`` replaces the ray-traced visibility of the lights a map covers;
every other light keeps the ray-traced visibility, and the ray distances and blocker ids stay as the ray
pass computed them:

filter    shadow_filter (four-tap PCF) for directional and spot lights; with a nonzero normal offset or slope
          scale in ``shadow_bias``, shadow_receiver (the same four taps with normal-offset, slope-scaled bias).
soft      soft_shadow (blocker search, then variable-width PCF) for directional and spot lights.
cascade   cascade_shadow for directional lights: one map per camera and cascade, fitted to the camera
          slices ('frustum'), world-anchored ('stable', shadow_stable_cascades) or shared by the cameras of
          an environment ('union', shadow_camera_union). An environment whose light direction or camera
          poses are not finite (a diverged state) keeps the ray-traced visibility of that light.
point     point_shadow for point lights: six cube faces per light.

Every map is rendered by shadow_depth_pass from the world triangles of the scene (``render_mesh`` at the
current geom poses; infinite planes cast no shadow). Light views: directional, orthographic over the
scene triangles and the visible surface; spot, perspective over the cone (a spot light with a cutoff of
89 degrees or more keeps the ray-traced visibility); point, the six 90-degree faces in world axes, as
point_shadow addresses them (the faces are mirror views; the depth pass is two-sided). Map visibility is
a fraction: the step shades with it and ``shadow_visibility`` holds, per light, whether any of its light
reaches the pixel (map fraction > 0).

On cpu every map and lookup is its NumPy reference. On the simulator and trainium they are kernels
(``shadow_taps``): shadow_depth_pass renders the maps in bands of rows over the partitions, and the lookups run
in their taps form on tiles of 64 pixels, reading only the texels each pixel samples, so maps of any
``shadow_size`` fit on-chip memory; ``route`` (the step's local plan) carries their launches, else they launch on
the device the selections were attached on (``statics.device``). cascade_shadow's kernel fits only the camera
slices itself, so the cascade fits 'stable' and 'union' are computed apart, by shadow_stable_cascades and
shadow_camera_union on that device; they keep cascade_shadow's cascade selection and blend weights and sample the
maps through the fitted projections with shadow_filter (``fitted_projection``, ``fitted_shadow``).
"""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.render.core.render_mesh import make_render_mesh
from neuron_sim.render.lighting.render_shadow_step.static import DIRECTIONAL, POINT, SPOT
from neuron_sim.render.wiring import shadow_taps, statics
from neuron_sim.runtime.layout_render import _hw

MAPS = ('filter', 'soft', 'cascade', 'point')
VARIANTS = {'filter': 'shadow_filter', 'soft': 'soft_shadow', 'cascade': 'cascade_shadow', 'point': 'point_shadow'}
COVERED = {'filter': (DIRECTIONAL, SPOT), 'soft': (DIRECTIONAL, SPOT), 'cascade': (DIRECTIONAL,), 'point': (POINT,)}
FITS = {'frustum': 'cascade_shadow', 'stable': 'shadow_stable_cascades', 'union': 'shadow_camera_union'}
_CUTOFF = 89
_MARGIN = 1e-3

# the six cube faces as point_shadow addresses them: +X,-X,+Y,-Y,+Z,-Z, right and down vectors
_NORMAL = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
_RIGHT = np.array([[0, 0, -1], [0, 0, 1], [1, 0, 0], [1, 0, 0], [1, 0, 0], [-1, 0, 0]], float)
_DOWN = np.cross(_RIGHT, _NORMAL)


def apply(model, frame, *, route=None):
    """``(frame, shaded)``: the frame to commit and the frame to shade.

    Without a shadow map both are ``frame``. With one, ``shaded`` carries the map visibility (a fraction)
    and the committed frame its lit bits (fraction > 0). ``route(kernel)`` returns the kernel with its
    launches routed through the step's local plan; None launches the kernels on the device the selections were
    attached on, or runs the NumPy references on cpu (``shadow_taps.launches``).
    """
    kind = statics.selected(model, 'shadow_map')
    if kind is None:
        return frame, frame
    fraction = visibility(model, frame, kind, route)
    return frame._replace(visibility=fraction > 0), frame._replace(visibility=fraction)


def covered(model, frame, kind):
    """Bool (L,): the light slots of ``frame`` whose visibility the map ``kind`` replaces."""
    ids = frame.light_id
    mask = np.isin(model.light_type[ids], COVERED[kind]) & model.light_active[ids].astype(bool)
    mask &= model.light_castshadow[ids].astype(bool)
    spot = model.light_type[ids] == SPOT
    mask &= ~spot | (np.asarray(model.light_cutoff)[ids] < _CUTOFF)
    return mask


def visibility(model, frame, kind, route=None):
    """Visibility (E,C,H,W,L) in the frame's precision: the map's for the covered lights, else the ray pass's."""
    with shadow_taps.launches(model, route) as route:
        return _visibility(model, frame, kind, route)


def _visibility(model, frame, kind, route):
    dtype = frame.position.dtype
    result = frame.visibility.astype(dtype)
    slots = np.flatnonzero(covered(model, frame, kind))
    if not slots.size:
        return result
    model = model.cast(dtype)
    size = statics.selected(model, 'shadow_size')
    constant, offset, slope = statics.selected(model, 'shadow_bias')
    data = frame.data
    tri = triangles(model, data, dtype)
    lights = frame.light_id[slots]
    points = map_points(tri, frame)
    if kind == 'point':
        view, projection, near, far = cube_views(data.light_xpos[:, lights], points)
        maps = depth_maps(model, tri, view, projection, near, far, size, route)
        maps = maps.reshape(len(tri), len(slots), 6, size, size)
        rotation = np.broadcast_to(np.eye(3, dtype=dtype), (len(slots), 3, 3))
        values = _call(model, 'point_shadow', route, frame.valid, frame.position,
                       data.light_xpos[:, lights].astype(dtype), rotation, maps, near[..., ::6], far[..., ::6],
                       constant, frame.valid, env=(1, 4, 5), maps=3).visibility
    elif kind == 'cascade':
        values = np.stack([_cascade(model, frame, tri, light, size, constant, route, result[..., slot])
                           for slot, light in zip(slots, lights, strict=True)], -1)
    else:
        view, projection, near, far = light_views(model, data, lights, points)
        maps = depth_maps(model, tri, view, projection, near, far, size, route)
        matrix = (projection @ view).astype(dtype)
        if kind == 'soft':
            values = _call(model, 'soft_shadow', route, frame.valid, frame.position, matrix, maps, constant,
                           frame.valid, statics.selected(model, 'light_size'), env=(1,), maps=2).visibility
        elif offset or slope:
            values = _call(model, 'shadow_receiver', route, frame.valid, frame.position,
                           data.raster_normal.astype(dtype), matrix, maps, frame.valid, normal_offset=offset,
                           bias=constant, slope_scale=slope, env=(2,), maps=3).visibility
        else:
            values = _call(model, 'shadow_filter', route, frame.valid, frame.position, matrix, maps, constant,
                           frame.valid, env=(1,), maps=2).visibility
    result[..., slots] = values
    return result


def triangles(model, data, dtype):
    """World triangles (E,T,3,3) of the visible geoms at the current geom poses."""
    mesh = make_render_mesh(model)
    xpos = np.asarray(data.geom_xpos, dtype)[:, mesh.tri_geom]
    xmat = np.asarray(data.geom_xmat, dtype).reshape(len(xpos), -1, 3, 3)[:, mesh.tri_geom]
    return (np.einsum('etij,tvj->etvi', xmat, mesh.tri_vert.astype(dtype)) + xpos[:, :, None]).astype(dtype)


def map_points(tri, frame):
    """Per environment: every point a map has to hold, triangle vertices and visible surface points (E,N,3)
    with their mask."""
    nenv = len(tri)
    surface = frame.position.reshape(nenv, -1, 3)
    points = np.concatenate((tri.reshape(nenv, -1, 3), surface), 1)
    mask = np.concatenate((np.ones((nenv, tri.shape[1] * 3), bool), frame.valid.reshape(nenv, -1)), 1)
    return points, mask


def _basis(forward):
    """Rows (right, up, forward) for light directions (...,3), the convention of cascade_projection."""
    forward = forward / np.linalg.norm(forward, axis=-1, keepdims=True)
    up = np.where(np.abs(forward[..., 1:2]) < 0.99, [0., 1, 0], [0., 0, 1])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right, axis=-1, keepdims=True)
    return np.stack((right, np.cross(right, forward), forward), -2)


def _extent(local, mask):
    """Lower and upper bounds (...,3) of masked light-space points (...,N,3); empty or degenerate spans pad out."""
    lower = np.min(local, axis=-2, where=mask[..., None], initial=np.inf)
    upper = np.max(local, axis=-2, where=mask[..., None], initial=-np.inf)
    empty = ~np.isfinite(lower) | ~np.isfinite(upper)
    lower, upper = np.where(empty, -1., lower), np.where(empty, 1., upper)
    pad = _MARGIN * np.maximum(np.max(upper - lower, -1, keepdims=True), 1.)
    return lower - pad, upper + pad


def orthographic(basis, lower, upper):
    """World-to-clip (...,4,4) of the light-space box [lower, upper], as cascade_projection builds it."""
    scale = 2 / (upper - lower)
    matrix = np.zeros((*lower.shape[:-1], 4, 4))
    matrix[..., :3, :3] = scale[..., None] * basis
    matrix[..., :3, 3] = -(upper + lower) / (upper - lower)
    matrix[..., 3, 3] = 1
    return matrix


def split(matrix):
    """View, projection, near and far for shadow_depth_pass of an affine orthographic world-to-clip ``matrix``
    (...,4,4) with orthogonal rows, the third along the light: ``projection @ view == matrix``, the view looks
    down -Z and its axial distance spans the clip depth range with a margin on both sides. A zero matrix (an
    inactive shared cascade) gives a zero projection, which covers no texel."""
    matrix = np.asarray(matrix, float)
    rows = matrix[..., :3, :3]
    length = np.linalg.norm(rows, axis=-1)
    length = np.where(length > 0, length, 1)
    unit = rows / length[..., None]
    depth = 2 / length[..., 2]
    view = np.zeros_like(matrix)
    view[..., :2, :3] = unit[..., :2, :]
    view[..., 2, :3] = -unit[..., 2, :]
    view[..., 2, 3] = (-1 - matrix[..., 2, 3]) / length[..., 2] - _MARGIN * depth
    view[..., 3, 3] = 1
    inverse = np.zeros_like(view)
    inverse[..., :3, :3] = view[..., :3, :3].swapaxes(-1, -2)
    inverse[..., :3, 3] = -np.einsum('...ji,...j->...i', view[..., :3, :3], view[..., :3, 3])
    inverse[..., 3, 3] = 1
    return view, matrix @ inverse, np.zeros(depth.shape), depth * (1 + 2 * _MARGIN)


def perspective(tangent, near, far):
    """Projection (...,4,4) of a square frustum with half-angle tangent ``tangent``, depth [-1,1] near to far."""
    matrix = np.zeros((*np.shape(near), 4, 4))
    matrix[..., 0, 0] = matrix[..., 1, 1] = 1 / tangent
    matrix[..., 2, 2] = -(far + near) / (far - near)
    matrix[..., 2, 3] = -2 * far * near / (far - near)
    matrix[..., 3, 2] = -1
    return matrix


def _look(rows, eye):
    """View (...,4,4) with rotation rows ``rows`` (...,3,3) and eye ``eye`` (...,3)."""
    view = np.zeros((*eye.shape[:-1], 4, 4))
    view[..., :3, :3] = rows
    view[..., :3, 3] = -np.einsum('...ij,...j->...i', rows, eye)
    view[..., 3, 3] = 1
    return view


def _range(axial, mask):
    """Near and far (...) of masked axial distances (...,N): just inside the nearest positive one and just past
    the farthest, near at least a thousandth of far."""
    ahead = mask & (axial > 0)
    far = np.max(np.where(ahead, axial, 0), axis=-1) * (1 + _MARGIN)
    far = np.where(far > 0, far, 1.)
    near = np.min(np.where(ahead, axial, np.inf), axis=-1) * (1 - _MARGIN)
    return np.clip(near, far * _MARGIN, far * (1 - _MARGIN)), far


def light_views(model, data, lights, points):
    """View, projection, near, far (E,L) of directional (orthographic) and spot (perspective) lights."""
    points, mask = points
    xdir = np.asarray(data.light_xdir, float)[:, lights]
    basis = _basis(xdir)
    nenv, count = xdir.shape[:2]
    view, projection = np.zeros((nenv, count, 4, 4)), np.zeros((nenv, count, 4, 4))
    near, far = np.zeros((nenv, count)), np.zeros((nenv, count))
    for slot, light in enumerate(lights):
        rows = basis[:, slot]
        if model.light_type[light] == DIRECTIONAL:
            local = np.einsum('eij,enj->eni', rows, points)
            matrix = orthographic(rows, *_extent(local, mask))
            view[:, slot], projection[:, slot], near[:, slot], far[:, slot] = split(matrix)
        else:
            eye = np.asarray(data.light_xpos, float)[:, light]
            look = np.stack((rows[:, 0], rows[:, 1], -rows[:, 2]), 1)
            axial = np.einsum('ej,enj->en', rows[:, 2], points - eye[:, None])
            near[:, slot], far[:, slot] = _range(axial, mask)
            view[:, slot] = _look(look, eye)
            tangent = np.tan(np.deg2rad(float(model.light_cutoff[light])))
            projection[:, slot] = perspective(tangent, near[:, slot], far[:, slot])
    return view, projection, near, far


def cube_views(light_xpos, points):
    """View, projection, near, far (E,6L) of the six cube faces of each point light, face-minor."""
    points, mask = points
    eye = np.asarray(light_xpos, float)
    nenv, count = eye.shape[:2]
    rows = np.stack((_RIGHT, -_DOWN, -_NORMAL), 1)
    view = _look(np.broadcast_to(rows, (nenv, count, 6, 3, 3)), np.broadcast_to(eye[:, :, None], (nenv, count, 6, 3)))
    major = np.max(np.abs(points[:, None] - eye[:, :, None]), axis=-1)
    near, far = _range(major, mask[:, None])
    near = np.repeat(near, 6, axis=1).reshape(nenv, count, 6)
    far = np.repeat(far, 6, axis=1).reshape(nenv, count, 6)
    projection = perspective(1., near, far)
    return (view.reshape(nenv, -1, 4, 4), projection.reshape(nenv, -1, 4, 4), near.reshape(nenv, -1),
            far.reshape(nenv, -1))


def depth_maps(model, tri, view, projection, near, far, size, route=None):
    """Depth maps (E,L,size,size) of the scene triangles by shadow_depth_pass; clear texels hold 1.

    ``route`` None: the NumPy reference; else the kernel's band form launched through ``route``
    (``shadow_taps.depth_maps``; ``shadow_taps.launches`` gives the route of the Sim's device).
    """
    dtype = tri.dtype
    view, projection, near, far = (np.asarray(value, dtype) for value in (view, projection, near, far))
    if route is None:
        valid = np.ones(tri.shape[:2], bool)
        return ops.reference('shadow_depth_pass')(tri, view, projection, near, far, valid, size, size).depth
    return shadow_taps.depth_maps(model, tri, view, projection, near, far, size, route)


def _cascade(model, frame, tri, light, size, bias, route, fallback):
    """Visibility (E,C,H,W) of directional light ``light`` through cascade_shadow, maps by the selected fit.

    An environment whose light direction is not finite and nonzero, or whose camera poses are not all finite (a
    diverged state), is fitted with a placeholder camera pose and light so the other environments still are;
    it keeps ``fallback`` (E,C,H,W), the ray pass's visibility of the light.
    """
    data, dtype = frame.data, tri.dtype
    chosen = statics.selected(model, 'cascade')
    splits, fit, overlap = np.asarray(chosen['splits'], dtype), chosen['fit'], chosen['overlap']
    height, width = _hw(model)
    cam_xpos = np.asarray(data.cam_xpos, dtype)
    cam_xmat = np.asarray(data.cam_xmat, dtype).reshape(*cam_xpos.shape, 3)
    light_xdir = np.asarray(data.light_xdir, dtype)[:, light]
    ok = _cascade_ok(cam_xpos, cam_xmat, light_xdir)
    position, valid = frame.position, frame.valid
    if not ok.all():
        cam_xpos = np.where(ok[:, None, None], cam_xpos, 0).astype(dtype)
        cam_xmat = np.where(ok[:, None, None, None], cam_xmat, np.eye(3, dtype=dtype)).astype(dtype)
        light_xdir = np.where(ok[:, None], light_xdir, np.array([0, 0, -1], dtype)).astype(dtype)
        rows = ok.reshape(-1, *(1,) * (valid.ndim - 1))
        position = np.where(rows[..., None], position, 0).astype(position.dtype)
        valid = valid & rows
    camera = (cam_xpos, cam_xmat, enclosing_fovy(model, width, height).astype(dtype), dtype.type(width / height),
              light_xdir)
    device = statics.device(model)
    fitted = fitted_projection(*camera, splits, overlap, fit, (size, size), device)
    nenv, ncam, levels = fitted.light_matrix.shape[:3]
    view, projection, near, far = split(fitted.light_matrix.reshape(nenv, ncam * levels, 4, 4))
    maps = depth_maps(model, tri, view, projection, near, far, size, route).reshape(nenv, ncam, levels, size, size)
    values = fitted_shadow(position, valid, *camera, splits, maps, overlap, bias, fit, device,
                           route=None if route is None else (model, route))
    if ok.all():
        return values
    rows = ok.reshape(-1, *(1,) * (values.ndim - 1))
    return np.where(rows, values, np.asarray(fallback, values.dtype))


def _cascade_ok(cam_xpos, cam_xmat, light_xdir):
    """Bool (E,): environments with a finite nonzero light direction and finite poses of every camera."""
    with np.errstate(invalid='ignore', over='ignore'):
        length = np.linalg.norm(light_xdir, axis=-1)
    ok = np.isfinite(light_xdir).all(-1) & np.isfinite(length) & (length > 0)
    ok &= np.isfinite(cam_xpos).all(axis=(-2, -1)) & np.isfinite(cam_xmat).all(axis=(-3, -2, -1))
    return ok


def enclosing_fovy(model, width, height):
    """Per camera, the vertical field of view (degrees) whose frustum of aspect ``width / height`` holds the image.

    That is ``cam_fovy`` for a camera without a sensor size. A calibrated camera's frustum (two focal lengths,
    a principal point off the centre; ``layout_render.pinhole``) is enclosed by the smallest centred one,
    so the cascades cover every pixel the raster draws.
    """
    from neuron_sim.runtime.layout_render import calibrated, pinhole

    fovy = np.array(model.cam_fovy)
    sensor = calibrated(model.cam_sensorsize)
    if sensor.any():
        fx, fy, cx, cy = pinhole(model.cam_fovy, model.cam_resolution, model.cam_intrinsic,
                                 model.cam_sensorsize)[sensor].T
        half = np.maximum(np.maximum(cy, height - cy) / fy, np.maximum(cx, width - cx) / fx * height / width)
        fovy[sensor] = np.rad2deg(2 * np.arctan(half))
    return fovy


def fitted_projection(cam_xpos, cam_xmat, cam_fovy, aspect, light_xdir, splits, overlap=0, fit='frustum',
                      resolution=None, device='reference'):
    """Cascade projections (E,C,K) of one directional light by the fit asked for.

    'frustum' is cascade_projection: each camera slice fitted tightly.
    'stable' fits each slice world-anchored and texel-snapped for maps of
    integer (height,width) resolution (shadow_stable_cascades; no overlap).
    'union' shares one projection per level among the cameras of an
    environment, fitted to the union of their slices (shadow_camera_union).
    shadow_stable_cascades and shadow_camera_union run on ``device``: their NumPy
    references on ``'reference'``, else their kernels (``ops.run``); cascade_projection
    is a NumPy function of cascade_shadow's reference (its kernel fits the slices
    inside the map lookup) and runs on the host.
    """
    projection = ops.reference('cascade_shadow', 'cascade_projection')(cam_xpos, cam_xmat, cam_fovy, aspect,
                                                                      light_xdir, splits, overlap)
    record = type(projection)
    if fit == 'frustum':
        return projection
    if fit == 'stable':
        fitted = ops.run('shadow_stable_cascades', cam_xpos, cam_xmat, cam_fovy, aspect, light_xdir, splits,
                         resolution, device=device)
        return record(fitted.corners, fitted.aligned_bounds, fitted.light_matrix)
    if fit == 'union':
        shared = ops.run('shadow_camera_union', projection.corners, light_xdir, resolution, device=device)
        return record(projection.corners, np.broadcast_to(shared.aligned_bounds[:, None], projection.bounds.shape),
                      np.broadcast_to(shared.light_matrix[:, None], projection.light_matrix.shape))
    raise ValueError(f"fit must be 'frustum', 'stable' or 'union', not {fit!r}")


def fitted_shadow(pnt, valid, cam_xpos, cam_xmat, cam_fovy, aspect, light_xdir, splits, depth, overlap=0, bias=0,
                  fit='frustum', device='reference', *, route=None):
    """Visibility (E,C,...) of world points against cascade maps (E,C,K,H,W) rendered from the ``fit`` projections.

    'frustum' is cascade_shadow's visibility. Otherwise cascade_shadow selects the cascade and its blend weight
    of every point (they do not depend on the projection) and shadow_filter samples each map through the
    fitted projection (``fitted_projection`` on ``device``); the two cascades are blended by that weight.
    cascade_shadow and shadow_filter are their NumPy references with ``route`` None, else ``(model, route)``: their
    kernels in the taps form on tiles of pixels, launched through ``route`` (``shadow_taps.lookup``).
    """
    shadow = _cascade_lookup(pnt, valid, cam_xpos, cam_xmat, cam_fovy, aspect, light_xdir, splits, depth, overlap,
                             bias, route)
    if fit == 'frustum':
        return shadow.visibility
    dtype = pnt.dtype
    projection = fitted_projection(np.asarray(cam_xpos, dtype), np.asarray(cam_xmat, dtype), cam_fovy, aspect,
                                   light_xdir, np.asarray(splits, dtype), np.asarray(overlap, dtype), fit,
                                   depth.shape[-2:], device)
    envs, cameras, levels = depth.shape[:3]
    batch = envs * cameras
    shape = (batch, *valid.shape[2:])
    arguments = (pnt.reshape(*shape, 3), projection.light_matrix.reshape(batch, levels, 4, 4),
                 depth.reshape(batch, levels, *depth.shape[-2:]),
                 np.broadcast_to(bias, depth.shape[:3]).reshape(batch, levels), valid.reshape(shape))
    if route is None:
        samples = ops.reference('shadow_filter')(*arguments)
    else:
        samples = shadow_taps.lookup(route[0], 'shadow_filter', route[1], arguments[-1], *arguments, env=(1, 3),
                                     maps=2)
    values = samples.visibility.reshape(*valid.shape, levels)
    inside = shadow.cascade >= 0
    index = np.where(inside, shadow.cascade, 0)
    current = np.take_along_axis(values, index[..., None], axis=-1)[..., 0]
    following = np.take_along_axis(values, np.minimum(index + 1, levels - 1)[..., None], axis=-1)[..., 0]
    return np.where(inside, (1 - shadow.weight) * current + shadow.weight * following, 0)


def _cascade_lookup(pnt, valid, cam_xpos, cam_xmat, cam_fovy, aspect, light_xdir, splits, depth, overlap, bias,
                    route):
    """cascade_shadow's cascade, weight and visibility (E,C,...): its reference with ``route`` None, else
    ``(model, route)``: its kernel in the taps form, camera by camera on tiles of the camera's pixels."""
    if route is None:
        shadow = ops.reference('cascade_shadow')(pnt, valid, cam_xpos, cam_xmat, cam_fovy, aspect, light_xdir,
                                                 splits, depth, overlap, bias)
        return SimpleNamespace(cascade=shadow.cascade, weight=shadow.weight, visibility=shadow.visibility)
    model, route = route
    envs, cameras = valid.shape[:2]
    fovy = np.broadcast_to(np.asarray(cam_fovy), (cameras,))
    edges = np.broadcast_to(np.asarray(splits), (cameras, np.shape(splits)[-1]))
    result = {name: np.empty(valid.shape, dtype) for name, dtype in
              (('cascade', np.int32), ('weight', np.float32), ('visibility', np.float32))}
    for camera in range(cameras):
        # one camera per call: the kernel's camera parameters are those of its partition's camera
        lane = slice(camera, camera + 1)
        part = shadow_taps.lookup(model, 'cascade_shadow', route, valid[:, lane], pnt[:, lane], valid[:, lane],
                                  cam_xpos[:, lane], cam_xmat[:, lane], fovy[lane], aspect, light_xdir,
                                  edges[lane], depth[:, lane], overlap, bias, env=(2, 3, 6), maps=8, camera=True,
                                  ports=tuple(result))
        for name, values in result.items():
            values[:, lane] = getattr(part, name).reshape(values[:, lane].shape)
    return SimpleNamespace(**result)


def _call(model, name, route, valid, *args, env=(), maps=None, **kwargs):
    """``name`` on the frame: its NumPy reference with ``route`` None, else its kernel in the taps form on tiles of
    the pixels of ``valid`` launched through ``route`` (``shadow_taps.lookup``; ``env`` and ``maps`` name the
    per-environment arguments and the maps)."""
    if route is None:
        return ops.reference(name)(*args, **kwargs)
    return shadow_taps.lookup(model, name, route, valid, *args, env=env, maps=maps, **kwargs)
