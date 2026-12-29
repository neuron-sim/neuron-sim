"""The wavefront stages of the resident path tracer in NumPy, on the host (device "reference").

These are the references of the kernels in ``kernel.py``. They work on ``(nenv, nray, ...)`` batches with boolean
lane flags; every output is zero, ``False``, ``-1`` or ``MISS`` on lanes it does not apply to.

- ``camera``: one camera ray per lane from its pixel ``(column, row, camera)``, jittered inside the pixel, with
  the pinhole and fisheye lenses of ``render.core.camera_lens``; the start of the path state.
- ``intersect``: the nearest hit, ``pathtrace_intersect.reference.intersect``.
- ``hit``: position, found flag, outgoing direction and axial depth of a hit.
- ``shadow``, ``visible``: which lanes trace a shadow ray, and which shadow rays reach their light.
- ``cutout_step``, ``merge``: move the rays whose hit an alpha cutout lets through past that hit, and merge the
  re-traced hit back with the distance measured from the first origin.

Float inputs may be float32 or float64; results have their common dtype. Everything here runs on the host.
"""

import numpy as np

from neuron_sim.render.core.camera_lens.host import cameras
from neuron_sim.render.pathtrace.pathtrace_intersect import reference as _intersect
from neuron_sim.render.pathtrace.pathtrace_scene.static import MISS, Scene

_FLOATS = (np.dtype(np.float32), np.dtype(np.float64))


# Argument checks shared with the kernel entries


def _float(name, value, shape):
    """``value`` as a float32 or float64 array of ``shape``; TypeError or ValueError otherwise."""
    array = np.asarray(value)
    if array.dtype not in _FLOATS:
        raise TypeError(f'pathtrace_wavefront: {name} must be float32 or float64, got {array.dtype}')
    if array.shape != tuple(shape):
        raise ValueError(f'pathtrace_wavefront: {name} must have shape {tuple(shape)}, got {array.shape}')
    return array


def _flag(name, value, shape):
    """``value`` as a boolean array of ``shape``; TypeError or ValueError otherwise."""
    array = np.asarray(value)
    if array.dtype != np.bool_:
        raise TypeError(f'pathtrace_wavefront: {name} must be boolean, got {array.dtype}')
    if array.shape != tuple(shape):
        raise ValueError(f'pathtrace_wavefront: {name} must have shape {tuple(shape)}, got {array.shape}')
    return array


def _ids(name, value, shape):
    """``value`` as an int64 array of ``shape`` (integer dtype); TypeError or ValueError otherwise."""
    array = np.asarray(value)
    if array.dtype == np.bool_ or array.dtype.kind not in 'iu':
        raise TypeError(f'pathtrace_wavefront: {name} must hold integers, got {array.dtype}')
    if array.shape != tuple(shape):
        raise ValueError(f'pathtrace_wavefront: {name} must have shape {tuple(shape)}, got {array.shape}')
    return array.astype(np.int64)


def _lanes(name, value):
    """The ``(nenv, nray)`` shape of a per-ray array whose leading axes are the lanes."""
    array = np.asarray(value)
    if array.ndim < 2:
        raise ValueError(f'pathtrace_wavefront: {name} must have shape (nenv, nray, ...), got {array.shape}')
    return array.shape[:2]


def _dtype(*arrays):
    return np.result_type(*arrays)


def _camera_setup(scene_or_model, lenses, jitter):
    """``(model, lenses, jitter)``: a ``Scene`` gives its model and its settings' lenses and jitter; a model gives
    no lenses (pinholes) and jitter on. Explicit ``lenses`` and ``jitter`` win."""
    if isinstance(scene_or_model, Scene):
        m = scene_or_model.model
        settings = scene_or_model.settings
        lenses = dict(settings.lenses) if lenses is None else lenses
        jitter = settings.jitter if jitter is None else jitter
    else:
        m = scene_or_model
        jitter = True if jitter is None else jitter
    if not isinstance(jitter, (bool, np.bool_)):
        raise TypeError(f'pathtrace_wavefront: jitter must be True or False, got {jitter!r}')
    lenses = dict(lenses) if lenses else None
    return m, lenses, bool(jitter)


def _camera_inputs(m, pixel, valid, u, cam_xpos, cam_xmat):
    """Check the arguments of ``camera``; return them as arrays with the poses as ``(nenv, ncam, 3, 3)``."""
    nenv, nray = _lanes('pixel', pixel)
    ncam = int(m.ncam)
    pixel = np.asarray(pixel)
    if pixel.dtype == np.bool_ or pixel.dtype.kind not in 'fiu':
        raise TypeError(f'pathtrace_wavefront: pixel must hold real (column, row, camera) values, got {pixel.dtype}')
    if pixel.shape != (nenv, nray, 3):
        raise ValueError(f'pathtrace_wavefront: pixel must have shape ({nenv}, {nray}, 3), got {pixel.shape}')
    valid = _flag('valid', valid, (nenv, nray))
    u = _float('u', u, (nenv, nray, 4))
    cam_xpos = _float('cam_xpos', cam_xpos, (nenv, ncam, 3))
    cam_xmat = np.asarray(cam_xmat)
    if cam_xmat.shape == (nenv, ncam, 9):
        cam_xmat = cam_xmat.reshape(nenv, ncam, 3, 3)
    cam_xmat = _float('cam_xmat', cam_xmat, (nenv, ncam, 3, 3))
    return pixel, valid, u, cam_xpos, cam_xmat


# Stages


def camera(scene, pixel, valid, u, cam_xpos, cam_xmat, *, lenses=None, jitter=None):
    """Camera rays of the lanes' pixels and the start of their path state, as a dict keyed by ``CAMERA.writes``.

    scene     a ``pathtrace_scene`` ``Scene`` (its model, lenses and jitter are used) or a model (pinholes, jitter).
    pixel     (nenv, nray, 3) ``(column, row, camera)`` per lane; integer pixel centres, top left (0, 0); the
              camera index is rounded to the nearest integer.
    valid     (nenv, nray) bool.
    u         (nenv, nray, 4) camera uniforms; the sample point is ``(column + u0 - 0.5, row + u1 - 0.5)`` with
              ``jitter``, the pixel centre without.
    cam_xpos  (nenv, ncam, 3) camera positions; cam_xmat (nenv, ncam, 3, 3) or (nenv, ncam, 9) rotations.
    lenses    ``{camera id: Lens}`` overriding the scene's lenses; jitter overrides the scene's jitter.

    The pinhole and fisheye formulas of ``render.core.camera_lens`` (a calibrated pinhole with its two focal
    lengths and principal point): the sample must lie on the sensor (and inside the image circle of a fisheye) and
    the camera pose and the ray must be finite. A lane is ``alive`` when it is valid, names a camera of the model
    and its ray exists. Returns, in the pose dtype:

        origin, direction  (nenv, nray, 3) the camera position and the unit world ray direction.
        alive, delta       (nenv, nray) bool; delta equals alive (a camera ray counts as a delta event).
        throughput         (nenv, nray, 3) 1 on alive lanes; radiance (nenv, nray, 3) and pdf (nenv, nray) 0.
        forward            (nenv, nray, 3) the camera's forward axis ``-cam_xmat[..., :, 2]``.

    Lanes that are not alive hold zeros and False. Runs on the host.
    """
    m, lenses, jitter = _camera_setup(scene, lenses, jitter)
    pixel, valid, u, cam_xpos, cam_xmat = _camera_inputs(m, pixel, valid, u, cam_xpos, cam_xmat)
    dtype = _dtype(cam_xpos, cam_xmat, u)
    nenv, nray = valid.shape
    sample = pixel[..., :2].astype(dtype)
    if jitter:
        sample = sample + (u[..., :2].astype(dtype) - dtype.type(0.5))
    index = pixel[..., 2].astype(np.float64)
    index = np.where(np.isfinite(index), np.rint(index), -1).astype(np.int64)
    origin = np.zeros((nenv, nray, 3), dtype)
    direction = np.zeros((nenv, nray, 3), dtype)
    forward = np.zeros((nenv, nray, 3), dtype)
    alive = np.zeros((nenv, nray), bool)
    env = np.broadcast_to(np.arange(nenv)[:, None], (nenv, nray))
    for number, lens in enumerate(cameras(m, lenses)):
        chosen = valid & (index == number)
        if not chosen.any():
            continue
        size = np.array([lens.width, lens.height], dtype)
        ok = chosen & np.all((sample >= -0.5) & (sample <= size - 0.5), axis=-1)
        delta = sample - np.array(lens.principal, dtype)
        if lens.xi:
            radial = np.sum(delta * delta, axis=-1)
            limit = (min(lens.width, lens.height) / 2) ** 2
            ok &= radial <= limit
        uv = np.where(ok[..., None], delta, 0) / np.array(lens.focals, dtype)
        uv[..., 1] = -uv[..., 1]
        radius = np.sum(uv * uv, axis=-1)
        if lens.xi:
            scale = (lens.xi + np.sqrt(1 + (1 - lens.xi ** 2) * radius)) / (1 + radius)
        else:
            scale = 1 / np.sqrt(1 + radius)
        axial = lens.xi - scale
        if lens.xi:
            axial = np.where(radial < limit, axial, 0)
        axial = np.where(radius > 0, axial, -1)
        local = np.concatenate((uv * scale[..., None], axial[..., None]), axis=-1).astype(dtype)
        rotation = cam_xmat[:, number][env]
        position = np.broadcast_to(cam_xpos[:, number, None], (nenv, nray, 3))
        with np.errstate(invalid='ignore', over='ignore'):
            world = np.einsum('erij,erj->eri', rotation, local)
        ok &= np.all(np.isfinite(position), axis=-1) & np.all(np.isfinite(world), axis=-1)
        origin[ok] = position[ok]
        direction[ok] = world[ok]
        forward[ok] = -rotation[ok][:, :, 2]
        alive |= ok
    lanes = alive[..., None]
    return {
        'origin': origin,
        'direction': direction,
        'alive': alive,
        'throughput': np.where(lanes, np.ones((nenv, nray, 3), dtype), 0).astype(dtype),
        'radiance': np.zeros((nenv, nray, 3), dtype),
        'pdf': np.zeros((nenv, nray), dtype),
        'delta': alive.copy(),
        'forward': forward,
    }


def intersect(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid):
    """The nearest hit of every ray as a ``pathtrace_intersect.static.Hit``: ``pathtrace_intersect.reference
    .intersect``, the reference of the fused intersection kernel. Same arguments and result. Runs on the host."""
    return _intersect.intersect(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid)


def hit(origin, direction, t, geomid, alive, forward):
    """Position, found flag, outgoing direction and axial depth of the hits of a batch.

    origin, direction  (nenv, nray, 3) the rays; t (nenv, nray) hit distances (``MISS`` for none);
    geomid             (nenv, nray) int geom ids (-1 for none); alive (nenv, nray) bool;
    forward            (nenv, nray, 3) the camera's forward axis of each lane.

    Returns a dict keyed by ``HIT.writes``: ``found = alive & geomid >= 0``; ``position = origin + t direction``
    where found (0 elsewhere); ``wo = -direction`` on alive lanes (0 elsewhere); ``depth = t dot(direction,
    forward)`` where found, -1 elsewhere. Float results in the common dtype of the rays, ``t`` and ``forward``.
    Runs on the host.
    """
    shape = _lanes('origin', origin)
    origin = _float('origin', origin, (*shape, 3))
    direction = _float('direction', direction, (*shape, 3))
    t = _float('t', t, shape)
    geomid = _ids('geomid', geomid, shape)
    alive = _flag('alive', alive, shape)
    forward = _float('forward', forward, (*shape, 3))
    dtype = _dtype(origin, direction, t, forward)
    found = alive & (geomid >= 0)
    distance = np.where(found, t, 0).astype(dtype)
    position = np.where(found[..., None], origin + distance[..., None] * direction, 0).astype(dtype)
    wo = np.where(alive[..., None], -direction, 0).astype(dtype)
    depth = np.where(found, distance * np.sum(direction * forward, axis=-1), -1).astype(dtype)
    return {'position': position, 'found': found, 'wo': wo, 'depth': depth}


def shadow(found, castshadow, pdf):
    """Which lanes trace a shadow ray: ``found & castshadow & pdf > 0``, ``(nenv, nray)`` bool.

    ``found`` and ``castshadow`` are ``(nenv, nray)`` bool, ``pdf`` the light sample pdf. Runs on the host.
    """
    shape = _lanes('found', found)
    found = _flag('found', found, shape)
    castshadow = _flag('castshadow', castshadow, shape)
    pdf = _float('pdf', pdf, shape)
    return found & castshadow & (pdf > 0)


def visible(t, distance, castshadow):
    """Which shadow rays reach their light: ``!castshadow | t >= distance``, ``(nenv, nray)`` bool.

    ``t`` is the nearest blocker distance of the shadow ray (``MISS`` for none), ``distance`` the light distance
    (``MISS`` for lights at infinity), ``castshadow`` (nenv, nray) bool. Runs on the host.
    """
    shape = _lanes('t', t)
    t = _float('t', t, shape)
    distance = _float('distance', distance, shape)
    castshadow = _flag('castshadow', castshadow, shape)
    return ~castshadow | (t >= distance)


def cutout_step(origin, direction, t, t_max, travelled, cut, *, epsilon):
    """Move the rays whose hit is cut out past that hit.

    origin, direction  (nenv, nray, 3); t (nenv, nray) the cut hit's distance; t_max (nenv, nray) the ray limit;
    travelled          (nenv, nray) the distance from the first origin to ``origin``; cut (nenv, nray) bool.
    epsilon            the step past the surface (the scene's ``epsilon``), a number >= 0.

    On cut lanes, with ``step = t + epsilon``: ``origin_out = origin + step direction``, ``t_max_out = t_max -
    step``, ``travelled_out = travelled + step``; other lanes are returned unchanged. Returns a dict keyed by
    ``CUTOUT.writes`` in the common dtype. Runs on the host.
    """
    shape = _lanes('origin', origin)
    origin = _float('origin', origin, (*shape, 3))
    direction = _float('direction', direction, (*shape, 3))
    t = _float('t', t, shape)
    t_max = _float('t_max', t_max, shape)
    travelled = _float('travelled', travelled, shape)
    cut = _flag('cut', cut, shape)
    epsilon = _epsilon(epsilon)
    dtype = _dtype(origin, direction, t, t_max, travelled)
    step = np.where(cut, t, 0).astype(dtype) + dtype.type(epsilon)
    moved = origin + step[..., None] * direction
    return {
        'origin_out': np.where(cut[..., None], moved, origin).astype(dtype),
        't_max_out': np.where(cut, t_max - step, t_max).astype(dtype),
        'travelled_out': np.where(cut, travelled + step, travelled).astype(dtype),
    }


def _epsilon(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f'pathtrace_wavefront: epsilon must be a number, got {value!r}')
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f'pathtrace_wavefront: epsilon must be finite and >= 0, got {value}')
    return value


def merge(cut, t, geomid, normal, shading, uv, tangent, travelled, t_new, geomid_new, normal_new, shading_new,
          uv_new, tangent_new):
    """Replace the hit of cut lanes by the hit re-traced from past the cut surface.

    cut          (nenv, nray) bool; t, travelled, t_new (nenv, nray); geomid, geomid_new (nenv, nray) int;
    normal, shading and their ``*_new`` (nenv, nray, 3); uv, uv_new (nenv, nray, 2); tangent, tangent_new
    (nenv, nray, 4), the unit tangent and the texture handedness ``w`` (``pathtrace_intersect.static.Hit``).

    On cut lanes the result is the new hit with ``t = travelled + t_new`` (``MISS`` stays ``MISS``); other lanes
    keep the old hit. Returns a dict keyed by ``MERGE.writes`` (geom ids int32, the rest in the common float
    dtype). Runs on the host.
    """
    shape = _lanes('t', t)
    cut = _flag('cut', cut, shape)
    old = {'t': _float('t', t, shape), 'geomid': _ids('geomid', geomid, shape)}
    new = {'t': _float('t_new', t_new, shape), 'geomid': _ids('geomid_new', geomid_new, shape)}
    for name, value, value_new, width in (('normal', normal, normal_new, 3), ('shading', shading, shading_new, 3),
                                          ('uv', uv, uv_new, 2), ('tangent', tangent, tangent_new, 4)):
        old[name] = _float(name, value, (*shape, width))
        new[name] = _float(f'{name}_new', value_new, (*shape, width))
    travelled = _float('travelled', travelled, shape)
    dtype = _dtype(*(old[name] for name in ('t', 'normal', 'shading', 'uv', 'tangent')),
                   *(new[name] for name in ('t', 'normal', 'shading', 'uv', 'tangent')), travelled)
    found = new['t'] < MISS
    with np.errstate(over='ignore'):
        moved = np.where(found, travelled + np.where(found, new['t'], 0), MISS)
    result = {'t_out': np.where(cut, moved, old['t']).astype(dtype),
              'geomid_out': np.where(cut, new['geomid'], old['geomid']).astype(np.int32)}
    for name in ('normal', 'shading', 'uv', 'tangent'):
        result[f'{name}_out'] = np.where(cut[..., None], new[name], old[name]).astype(dtype)
    return result
