# Copyright 2011-2022 Blender Foundation
# Adapted from https://projects.blender.org/blender/cycles; upstream terms apply to the original portions.
# Upstream files: intern/cycles/kernel/integrator/integrator_*.h (init from camera, intersect closest, shade
#   surface, shade background, intersect shadow), intern/cycles/kernel/integrator/shade_surface.h,
#   intern/cycles/kernel/integrator/path_state.h, intern/cycles/kernel/film/.
# Changes: a NumPy host driver over batches of environments; one wavefront pass per sample with host
#   compaction of the live paths of every environment between bounces (or fixed lanes with masks); stage
#   functions passed in, so the same driver runs the NumPy references or the kernels; one light sample per
#   vertex; counter-based random numbers addressed by (seed, environment, pixel, sample, bounce, block); alpha
#   cutouts by a bounded re-trace loop; first-hit albedo, normal, depth and geom id passes; a box-filtered film
#   resolved by the sample count; temporal blending, edge-avoiding filtering and tone mapping after resolve;
#   textures only on planes and meshes with texture coordinates.
"""The wavefront driver of the path tracer: camera rays, bounces, light sampling, the film and its outputs.

``trace`` renders every camera of a batch of environments. Per sample pass it casts one camera ray per pixel
(jittered inside the pixel), then for each bounce:

1. gathers the live paths of every environment to the front of a padded batch with a lane mask (``compact``),
   or, with ``PathTrace.resident``, keeps every lane in place and masks the dead ones;
2. finds the nearest surface of every ray (``nearest``: the intersection, then up to ``cutout_layers``
   re-traces through surfaces an alpha cutout lets the ray pass);
3. looks up the surface hit (``surface``: textured material, emission, light index, mapped shading normal,
   albedo); at bounce 0 it also records the albedo, normal, depth and geom id of the first hit;
4. adds the emission of the surface hit, or on a miss the light of the environment, the suns or the background
   (``light_miss``), weighted against light sampling;
5. stops at the last bounce; otherwise samples one light, traces the shadow ray (through cutouts) and adds the
   direct light weighted against surface sampling (only when ``light_sampling`` is on and the scene has lights);
6. samples the surface scattering and advances the path (throughput, Russian roulette, next ray);
7. scatters the new state back to the full per-pixel arrays.

After each pass the path radiance is added to the film and, when an output needs them, the first-hit passes to
the AOV sums. ``finish`` resolves the film and the passes, blends the frame with earlier frames (temporal
denoising), filters it (``denoise``), tone maps the display images, encodes sRGB and returns exactly the outputs
of ``PathTrace.outputs``.

What runs where: this module runs on the host on every device. The stage functions in ``Stages`` decide where
the math runs: the NumPy references on the host (device "reference"), or the NKI kernels in the simulator
("simulator") or as standalone launches on a NeuronCore ("trainium"). The host always does the data-dependent
work between the stages: compaction, the bookkeeping of the cutout re-traces, the pass bookkeeping, the
reprojection of earlier frames (``pathtrace_denoise.reference.reproject``), the AOV resolve and the sRGB
encoding. The scene tables come from ``pathtrace_scene.host.scene`` (built once per model and settings, cached
on the model).

Determinism: every random number depends only on (seed, environment id, pixel, sample, bounce, block), with the
sample counter ``first_sample + sample``, so the image of an environment does not depend on the compaction, on
the batch order, on ``resident`` or on which other environments are rendered with it.
"""

from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from neuron_sim.render.core.camera_lens.host import cameras
from neuron_sim.render.pathtrace.pathtrace_denoise.reference import reproject
from neuron_sim.render.pathtrace.pathtrace_film.reference import encode_srgb, resolve_aov
from neuron_sim.render.pathtrace.pathtrace_film.static import AOV_WIDTH
from neuron_sim.render.pathtrace.pathtrace_random.static import BLOCK_BSDF, BLOCK_CAMERA, BLOCK_LIGHT
from neuron_sim.render.pathtrace.pathtrace_scene import host as _scene
from neuron_sim.render.pathtrace.pathtrace_scene.static import MISS, SUN, PathTrace

_FLOATS = (np.dtype(np.float32), np.dtype(np.float64))
_WORD = 2**32 - 1
_GUIDES = ('albedo', 'normal', 'depth')
_DENOISED = ('denoised', 'denoised_srgb')
_HISTORY = ('linear', 'count', 'depth', 'segmentation', 'cam_xpos', 'cam_xmat')


class Stages(NamedTuple):
    """The stage functions ``trace`` and ``finish`` compose; all reference functions or all kernel device entries.

    random          ``(seed, env, pixel, sample, bounce, block, valid) -> (nenv, nray, 4) float32`` uniforms
    intersect       ``(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid) -> Hit``
    surface         ``(scene, geomid, uv, normal, shading, tangent, wo, valid) -> Surface`` (textured material,
                    emission, light index, mapped shading normal, albedo); ``tangent (nenv, nray, 4)`` is the hit's
                    unit tangent and texture handedness, as ``Hit.tangent``
    cutout          ``(scene, geomid, uv, valid) -> (nenv, nray) bool``: hits an alpha cutout lets rays pass
    light_sample    ``(scene, light_pos, light_axes, position, normal, u, valid) -> LightSample``
    light_pdf       ``(scene, light_pos, light_axes, origin, position, normal, light, valid) -> pdf``
    light_miss      ``(scene, light_pos, light_axes, direction, bsdf_pdf, delta, valid, *, mis, camera,
                    background) -> radiance`` of rays that leave the scene
    bsdf_evaluate   ``(material, normal, wo, wi, valid) -> BsdfValue``
    bsdf_sample     ``(material, normal, wo, u, valid) -> BsdfSample``
    emission        ``(throughput, radiance, hit, emitted, background, bsdf_pdf, delta, light_pdf, valid, *, mis,
                    clamp) -> radiance``
    direct          ``(throughput, radiance, unoccluded, light_radiance, light_pdf, light_delta, bsdf_value,
                    bsdf_pdf, valid, *, mis, clamp) -> radiance``
    advance         ``(throughput, position, normal, wi, weight, pdf, delta, hit, rr, bounce, valid, *, rr_depth,
                    epsilon) -> PathUpdate``
    accumulate      ``(total, value, valid) -> total``
    accumulate_aov  ``(total, albedo, normal, depth, hit, valid) -> total`` (``(nenv, nray, 8)`` AOV sums)
    resolve         ``(total, count, exposure) -> linear``
    camera_rays     ``(m, d, pixels, lenses) -> Query`` with ``ray_pnt``, ``ray_vec``, ``valid`` (camera lens rays)
    denoise         ``(color, albedo, normal, depth, *, iterations, sigma_color, sigma_normal, sigma_depth,
                    sigma_albedo, demodulate) -> filtered`` (the edge-avoiding à-trous filter)
    temporal        ``(color, history, count, accept, max_frames) -> (blended, counted)``
    tonemap         ``(linear, curve) -> display``
    """

    random: Callable
    intersect: Callable
    surface: Callable
    cutout: Callable
    light_sample: Callable
    light_pdf: Callable
    light_miss: Callable
    bsdf_evaluate: Callable
    bsdf_sample: Callable
    emission: Callable
    direct: Callable
    advance: Callable
    accumulate: Callable
    accumulate_aov: Callable
    resolve: Callable
    camera_rays: Callable
    denoise: Callable
    temporal: Callable
    tonemap: Callable


def _float(name, value):
    """A float32 or float64 array; TypeError otherwise."""
    array = np.asarray(value)
    if array.dtype not in _FLOATS:
        raise TypeError(f'pathtrace: {name} must be float32 or float64, got {array.dtype}')
    return array


def _vectors(name, value, nenv, count):
    """A float array of shape ``(nenv, count, 3)``."""
    array = _float(name, value)
    if array.shape != (nenv, count, 3):
        raise ValueError(f'pathtrace: {name} must have shape ({nenv}, {count}, 3), got {array.shape}')
    return array


def _matrices(name, value, nenv, count):
    """A float array of shape ``(nenv, count, 3, 3)`` or ``(nenv, count, 9)``, returned as ``(nenv, count, 3, 3)``."""
    array = _float(name, value)
    if array.shape not in ((nenv, count, 3, 3), (nenv, count, 9)):
        raise ValueError(f'pathtrace: {name} must have shape ({nenv}, {count}, 3, 3), got {array.shape}')
    return array.reshape(nenv, count, 3, 3)


def _poses(m, geom_xpos, geom_xmat, cam_xpos, cam_xmat, light_xpos, light_xdir):
    """Check the pose arrays of one batch; return ``(dtype, nenv, poses)`` with the poses in their common dtype."""
    geom_xpos = _float('geom_xpos', geom_xpos)
    if geom_xpos.ndim != 3:
        raise ValueError(f'pathtrace: geom_xpos must have shape (nenv, {m.ngeom}, 3), got {geom_xpos.shape}')
    nenv = geom_xpos.shape[0]
    ngeom, ncam, nlight = int(m.ngeom), int(m.ncam), int(getattr(m, 'nlight', 0) or 0)
    poses = (_vectors('geom_xpos', geom_xpos, nenv, ngeom), _matrices('geom_xmat', geom_xmat, nenv, ngeom),
             _vectors('cam_xpos', cam_xpos, nenv, ncam), _matrices('cam_xmat', cam_xmat, nenv, ncam),
             _vectors('light_xpos', light_xpos, nenv, nlight), _vectors('light_xdir', light_xdir, nenv, nlight))
    dtype = np.result_type(*poses)
    return dtype, nenv, tuple(np.ascontiguousarray(pose, dtype=dtype) for pose in poses)


def _environments(env, nenv):
    """The stable environment ids that key the random numbers: ``(nenv,)`` uint32, default ``arange(nenv)``."""
    if env is None:
        return np.arange(nenv, dtype=np.uint32)
    env = np.asarray(env)
    if env.dtype == np.bool_ or env.dtype.kind not in 'iu':
        raise TypeError(f'pathtrace: env must hold integer environment ids, got {env.dtype}')
    if env.shape != (nenv,):
        raise ValueError(f'pathtrace: env must have shape ({nenv},), got {env.shape}')
    if env.size and (int(env.min()) < 0 or int(env.max()) > _WORD):
        raise ValueError('pathtrace: env ids must lie in [0, 2**32)')
    return env.astype(np.uint32)


def _first_sample(value):
    """The first sample counter of a call: an integer >= 0 (the counters wrap modulo 2**32)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f'pathtrace: first_sample must be an integer, got {type(value).__name__}')
    if int(value) < 0:
        raise ValueError(f'pathtrace: first_sample must be >= 0, got {value}')
    return int(value)


def _settings(settings):
    """``settings`` as a ``PathTrace`` (None: ``PathTrace()``); TypeError for anything else."""
    if settings is None:
        return PathTrace()
    if not isinstance(settings, PathTrace):
        raise TypeError(f'pathtrace: settings must be a PathTrace, not {type(settings).__name__}')
    return settings


def _needs(settings):
    """Which first-hit passes a render must record for ``settings``: ``(aov, segmentation)`` flags.

    The albedo, normal and depth sums are needed by the ``albedo``, ``normal`` and ``depth`` outputs and by the
    denoiser (its guides); the geom ids of the first hits by the ``segmentation`` output and by temporal
    blending (its reprojection test).
    """
    denoise = settings.denoise
    temporal = denoise is not None and denoise.temporal
    aov = denoise is not None or any(name in settings.outputs for name in _GUIDES)
    return aov, 'segmentation' in settings.outputs or temporal


def _pixel_centres(nenv, ncam, width, height, dtype):
    """Integer pixel centres ``(column, row)`` of every camera, ``(nenv, ncam, height * width, 2)``, row major."""
    column, row = np.meshgrid(np.arange(width), np.arange(height))
    centre = np.stack((column.reshape(-1), row.reshape(-1)), axis=-1).astype(dtype)
    return np.ascontiguousarray(np.broadcast_to(centre, (nenv, ncam, height * width, 2)))


def _empty(settings, image):
    """The outputs of a call with no environment: empty arrays of the right shapes and dtypes."""
    shapes = {'srgb': ((*image, 3), np.uint8), 'denoised_srgb': ((*image, 3), np.uint8),
              'depth': (image, np.float32), 'segmentation': (image, np.int32)}
    result = {}
    for name in settings.outputs:
        shape, dtype = shapes.get(name, ((*image, 3), np.float32))
        result[name] = np.zeros(shape, dtype)
    denoise = settings.denoise
    if denoise is not None and denoise.temporal:
        result['history'] = {'linear': np.zeros((*image, 3), np.float32), 'count': np.zeros(image, np.int32),
                             'depth': np.zeros(image, np.float32), 'segmentation': np.zeros(image, np.int32),
                             'cam_xpos': np.zeros((*image[:2], 3), np.float32),
                             'cam_xmat': np.zeros((*image[:2], 3, 3), np.float32)}
    return result


def trace(stages, m, geom_xpos, geom_xmat, cam_xpos, cam_xmat, light_xpos, light_xdir, settings=None, env=None, *,
          first_sample=0, history=None):
    """Path trace every camera of every environment; return the outputs named by ``settings.outputs``.

    stages        a ``Stages`` of stage functions (all references or all kernel entries).
    m             the model; every camera must have the same resolution ``(width, height)``.
    geom_xpos     (nenv, ngeom, 3) geom positions; geom_xmat (nenv, ngeom, 3, 3) or (nenv, ngeom, 9) rotations.
    cam_xpos      (nenv, ncam, 3) camera positions; cam_xmat (nenv, ncam, 3, 3) or (nenv, ncam, 9) rotations.
    light_xpos    (nenv, nlight, 3) light positions; light_xdir (nenv, nlight, 3) light directions.
    settings      a ``PathTrace`` (default ``PathTrace()``).
    env           (nenv,) stable integer environment ids that key the random numbers (default ``arange(nenv)``).
    first_sample  integer >= 0: the random sample counter of the first sample pass; pass ``s`` uses
                  ``first_sample + s`` (modulo 2**32). Frames of a sequence that start where the last one ended
                  draw new random numbers. Default 0.
    history       the ``'history'`` of the previous frame of the same cameras, used when
                  ``settings.denoise.temporal`` is on (see ``finish``); None starts a new sequence.

    Returns a dict with exactly the names of ``settings.outputs`` (by default ``linear`` float32 radiance and
    ``srgb`` its uint8 sRGB encoding, both ``(nenv, ncam, height, width, 3)``) plus ``'history'`` when temporal
    denoising is on; ``finish`` lists every output. With ``settings.resident`` the paths keep their lanes (dead
    lanes are masked, nothing is compacted); the image is the same. Pose arrays are float32 or float64 (one
    common dtype is used for the path state). Raises TypeError for wrong dtypes and ValueError for wrong shapes,
    cameras of different resolutions and the scene errors of ``pathtrace_scene.host.scene``. Runs on the host;
    the stages run where they run.
    """
    scene = _scene.scene(m, settings)
    settings = scene.settings
    width, height = _scene.resolution(m)
    dtype, nenv, poses = _poses(m, geom_xpos, geom_xmat, cam_xpos, cam_xmat, light_xpos, light_xdir)
    geom_xpos, geom_xmat, cam_xpos, cam_xmat, light_xpos, light_xdir = poses
    env = _environments(env, nenv)
    first_sample = _first_sample(first_sample)
    ncam = int(m.ncam)
    if not nenv:
        return _empty(settings, (0, ncam, height, width))

    # Scene and light frames: once per call.
    light_pos, light_axes = _scene.light_frames(scene, geom_xpos, geom_xmat, light_xpos, light_xdir)
    lights = SimpleNamespace(pos=np.asarray(light_pos, dtype=dtype), axes=np.asarray(light_axes, dtype=dtype))
    camera = SimpleNamespace(nenv=nenv, dtype=dtype, cam_xpos=cam_xpos, cam_xmat=cam_xmat)
    lenses = dict(settings.lenses) or None
    count = ncam * height * width
    pixel = np.ascontiguousarray(np.broadcast_to(np.arange(count, dtype=np.int64), (nenv, count)))
    everywhere = np.ones((nenv, count), dtype=bool)
    centres = _pixel_centres(nenv, ncam, width, height, dtype)
    total = np.zeros((nenv, count, 3), dtype)
    need_aov, need_segmentation = _needs(settings)
    aov = np.zeros((nenv, count, AOV_WIDTH), dtype) if need_aov else None
    segmentation = None
    # The forward axis of every pixel's camera (the camera looks along -z of cam_xmat), for the depth pass.
    passes = need_aov or need_segmentation
    forward = np.repeat(-cam_xmat[:, :, :, 2], height * width, axis=1) if passes else None

    for index in range(settings.spp):
        sample = (first_sample + index) & _WORD
        pixels = centres
        if settings.jitter:
            draws = np.asarray(stages.random(settings.seed, env, pixel, sample, 0, BLOCK_CAMERA, everywhere))
            pixels = centres + (draws[..., :2] - np.float32(0.5)).reshape(centres.shape).astype(dtype)
        query = stages.camera_rays(m, camera, pixels, lenses)
        valid = np.asarray(query.valid, dtype=bool).reshape(nenv, count)
        origin = np.asarray(query.ray_pnt, dtype=dtype).reshape(nenv, count, 3)
        direction = np.asarray(query.ray_vec, dtype=dtype).reshape(nenv, count, 3)
        record = need_aov or (need_segmentation and index == 0)
        radiance, first = _paths(stages, scene, env, sample, (geom_xpos, geom_xmat), lights, valid, origin,
                                 direction, forward if record else None)
        total = np.asarray(stages.accumulate(total, radiance, valid), dtype=dtype)
        if need_aov:
            aov = np.asarray(stages.accumulate_aov(aov, first.albedo, first.normal, first.depth, first.found, valid),
                             dtype=dtype)
        if need_segmentation and index == 0:
            segmentation = first.geomid

    return finish(stages, m, settings, total, settings.spp, aov, segmentation, cam_xpos, cam_xmat, history)


def _miss_lights(scene):
    """True when rays that leave the scene find more than the constant background: an environment or a sun."""
    return scene.environment is not None or bool(np.any(np.asarray(scene.lights.kind) == SUN))


def _paths(stages, scene, env, sample, poses, lights, valid, origin, direction, forward=None):
    """Follow the camera rays of one sample pass through every bounce.

    Returns ``(radiance (nenv, P, 3), first)``. ``first`` is None unless ``forward`` (the camera forward axis per
    pixel, ``(nenv, P, 3)``) is given; then it holds the first-hit passes of every pixel: ``albedo``, ``normal``
    (the shading normal), ``depth`` (axial distance, 0 without a hit), ``found`` (bool) and ``geomid`` (int32,
    -1 for a miss).
    """
    settings = scene.settings
    geom_xpos, geom_xmat = poses
    dtype = origin.dtype
    nenv, count = valid.shape
    nlight = len(scene.lights.kind)
    sample_lights = settings.light_sampling and nlight > 0
    miss_lights = _miss_lights(scene)
    throughput = np.where(valid[..., None], np.ones((nenv, count, 3), dtype), 0).astype(dtype)
    radiance = np.zeros((nenv, count, 3), dtype)
    origin, direction = origin.copy(), direction.copy()
    pdf = np.zeros((nenv, count), dtype)
    delta = np.ones((nenv, count), dtype=bool)
    alive = valid.copy()
    rows = np.arange(nenv)[:, None]
    lanes = np.ascontiguousarray(np.broadcast_to(np.arange(count, dtype=np.int64), (nenv, count)))
    first = None
    if forward is not None:
        first = SimpleNamespace(albedo=np.zeros((nenv, count, 3), dtype), normal=np.zeros((nenv, count, 3), dtype),
                                depth=np.zeros((nenv, count), dtype), found=np.zeros((nenv, count), bool),
                                geomid=np.full((nenv, count), -1, np.int32))

    for bounce in range(settings.bounces + 1):
        if settings.resident:
            index, mask = lanes, alive.copy()
        else:
            index, mask = compact(alive)
        if not mask.any():
            break
        env_of = np.broadcast_to(rows, index.shape)
        live = (env_of[mask], index[mask])
        ray_pnt, ray_vec = origin[rows, index], direction[rows, index]
        path_throughput, path_radiance = throughput[rows, index], radiance[rows, index]
        path_pdf, path_delta = pdf[rows, index], delta[rows, index]
        path_delta = path_delta | (bounce == 0)

        hit = nearest(stages, scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, np.full(mask.shape, MISS, dtype=dtype),
                      mask)
        geomid = np.asarray(hit.geomid)
        found = mask & (geomid >= 0)
        t = np.where(found, np.asarray(hit.t, dtype=dtype), 0)
        position = np.where(found[..., None], ray_pnt + t[..., None] * ray_vec, 0).astype(dtype)
        normal = np.asarray(hit.normal, dtype=dtype)
        wo = -ray_vec
        surface = stages.surface(scene, np.where(found, geomid, -1).astype(np.int32), np.asarray(hit.uv, dtype=dtype),
                                 normal, np.asarray(hit.shading, dtype=dtype), np.asarray(hit.tangent, dtype=dtype),
                                 wo, found)
        material = np.asarray(surface.material, dtype=dtype)
        shading = np.asarray(surface.shading, dtype=dtype)
        emitted = np.asarray(surface.emitted, dtype=dtype)

        if first is not None and bounce == 0:
            depth = np.where(found, t * np.sum(ray_vec * forward[rows, index], axis=-1), 0).astype(dtype)
            first.albedo[live] = np.asarray(surface.albedo, dtype=dtype)[mask]
            first.normal[live] = shading[mask]
            first.depth[live] = depth[mask]
            first.found[live] = found[mask]
            first.geomid[live] = np.where(found, geomid, -1).astype(np.int32)[mask]

        light_pdf = np.zeros(mask.shape, dtype)
        if sample_lights and bounce > 0:
            light = np.where(found, np.asarray(surface.light), -1).astype(np.int32)
            if (light >= 0).any():
                light_pdf = np.asarray(stages.light_pdf(scene, lights.pos, lights.axes, ray_pnt, position, normal,
                                                        light, mask), dtype=dtype)
        background = settings.background
        if miss_lights:
            # The environment and the suns are found by rays that leave the scene; their light arrives already
            # weighted against light sampling, as the per-ray background of the emission step.
            missed = mask & ~found
            background = np.zeros((*mask.shape, 3), dtype)
            if missed.any():
                background = np.asarray(stages.light_miss(
                    scene, lights.pos, lights.axes, ray_vec, path_pdf, path_delta, missed,
                    mis=settings.light_sampling, camera=bounce == 0, background=settings.background), dtype=dtype)
        path_radiance = np.asarray(stages.emission(
            path_throughput, path_radiance, found, emitted, background, path_pdf, path_delta, light_pdf, mask,
            mis=settings.light_sampling, clamp=settings.clamp), dtype=dtype)
        if bounce == settings.bounces:
            radiance[live] = path_radiance[mask]
            break

        if sample_lights:
            draws = stages.random(settings.seed, env, index, sample, bounce, BLOCK_LIGHT, found)
            light_sample = stages.light_sample(scene, lights.pos, lights.axes, position, normal, draws, found)
            castshadow = np.asarray(light_sample.castshadow, dtype=bool)
            distance = np.asarray(light_sample.distance)
            shadow = found & castshadow & (np.asarray(light_sample.pdf) > 0)
            unoccluded = np.ones(mask.shape, dtype=bool)
            if shadow.any():
                blocker = nearest(stages, scene, geom_xpos, geom_xmat, light_sample.origin, light_sample.direction,
                                  distance, shadow)
                unoccluded = ~castshadow | (np.asarray(blocker.t) >= distance)
            value = stages.bsdf_evaluate(material, shading, wo, np.asarray(light_sample.direction, dtype=dtype),
                                         found)
            # The lane mask is every live path, not only the hits: a path that missed keeps the radiance it has
            # (its light sample has pdf 0, so nothing is added).
            path_radiance = np.asarray(stages.direct(
                path_throughput, path_radiance, unoccluded, np.asarray(light_sample.radiance, dtype=dtype),
                np.asarray(light_sample.pdf, dtype=dtype), np.asarray(light_sample.delta, dtype=bool),
                np.asarray(value.value, dtype=dtype), np.asarray(value.pdf, dtype=dtype), mask,
                mis=True, clamp=settings.clamp), dtype=dtype)

        draws = np.asarray(stages.random(settings.seed, env, index, sample, bounce, BLOCK_BSDF, found))
        scatter = stages.bsdf_sample(material, shading, wo, draws.astype(dtype), found)
        update = stages.advance(path_throughput, position, normal, np.asarray(scatter.wi, dtype=dtype),
                                np.asarray(scatter.weight, dtype=dtype), np.asarray(scatter.pdf, dtype=dtype),
                                np.asarray(scatter.delta, dtype=bool), found, draws[..., 3].astype(dtype), bounce,
                                mask, rr_depth=settings.rr_depth, epsilon=scene.epsilon)

        radiance[live] = path_radiance[mask]
        throughput[live] = np.asarray(update.throughput, dtype=dtype)[mask]
        origin[live] = np.asarray(update.origin, dtype=dtype)[mask]
        direction[live] = np.asarray(update.direction, dtype=dtype)[mask]
        pdf[live] = np.asarray(update.pdf, dtype=dtype)[mask]
        delta[live] = np.asarray(update.delta, dtype=bool)[mask]
        alive[live] = np.asarray(update.alive, dtype=bool)[mask]
    return radiance, first


def _image(name, value, shape, dtype):
    """``value`` as an array of ``shape`` in ``dtype``; ValueError naming ``name`` for another size."""
    array = np.asarray(value)
    if array.size != int(np.prod(shape)):
        raise ValueError(f'pathtrace: {name} must hold {shape} values, got shape {array.shape}')
    return np.ascontiguousarray(array.reshape(shape), dtype=dtype)


def _focal(m, settings):
    """Per camera what ``reproject`` takes: None for a lens camera, the focal length in pixels of a fovy pinhole,
    ``(fx, fy, column, row)`` of a calibrated one."""
    return tuple(None if camera.xi else camera.focal if camera.centre is None else (*camera.focals, *camera.centre)
                 for camera in cameras(m, dict(settings.lenses) or None))


def _previous(history, image):
    """Check the ``history`` mapping of the previous frame against this frame's image shape ``(n, ncam, H, W)``."""
    if not isinstance(history, Mapping):
        raise TypeError(f'pathtrace: history must be the mapping a temporal render returned, got '
                        f'{type(history).__name__}')
    missing = [name for name in _HISTORY if name not in history]
    if missing:
        raise ValueError(f'pathtrace: history lacks {", ".join(missing)}')
    previous = dict(history)
    previous['linear'] = _image('history linear', history['linear'], (*image, 3), np.float32)
    previous['count'] = _image('history count', history['count'], image, np.int32)
    return previous


def _blend(stages, m, settings, linear, depth, segmentation, cam_xpos, cam_xmat, history):
    """Blend this frame into the reprojected running mean of earlier frames; return ``(blended, counted)``."""
    denoise = settings.denoise
    image = depth.shape
    nenv, ncam, height, width = image
    if history is None:
        return linear, np.ones(image, np.int32)
    previous = _previous(history, image)
    index = reproject(depth, segmentation, previous, cam_xpos, cam_xmat, _focal(m, settings),
                      tolerance=denoise.depth_tolerance)
    accept = index >= 0
    where = np.where(accept, index, 0)
    envs = np.arange(nenv)[:, None, None, None]
    cams = np.arange(ncam)[None, :, None, None]
    moved = previous['linear'].reshape(nenv, ncam, height * width, 3)[envs, cams, where]
    moved = np.where(accept[..., None], moved, 0).astype(np.float32)
    counts = np.where(accept, previous['count'].reshape(nenv, ncam, height * width)[envs, cams, where], 0)
    blended, counted = stages.temporal(linear, moved, counts.astype(np.int32), accept, denoise.max_frames)
    return np.asarray(blended, np.float32), np.asarray(counted).astype(np.int32)


def finish(stages, m, settings, total, count, aov, segmentation, cam_xpos, cam_xmat, history=None):
    """Turn the film sums of one render into the outputs of ``settings.outputs``; return them as a dict.

    stages        a ``Stages`` (``resolve``, ``tonemap``, ``temporal`` and ``denoise`` are used).
    m             the model (camera resolution and lenses).
    settings      the ``PathTrace`` of the render (None: ``PathTrace()``).
    total         (nenv, P, 3) radiance sums of every pixel, ``P = ncam * height * width`` (row major per camera).
    count         the number of samples summed per pixel (``spp``).
    aov           (nenv, P, 8) AOV sums (``pathtrace_film`` ``accumulate_aov``), or None when the settings need
                  no albedo, normal or depth (no such output and no ``denoise``).
    segmentation  (nenv, P) integer geom ids of the first hits of sample 0 (-1 misses), or None when the
                  settings need none (no ``segmentation`` output and no temporal denoising).
    cam_xpos      (nenv, ncam, 3) and cam_xmat (nenv, ncam, 3, 3) or (nenv, ncam, 9): the camera poses of this
                  frame (temporal reprojection and the history).
    history       the ``'history'`` of the previous frame, or None.

    Steps: ``linear = resolve(total, count, exposure)``; the passes from ``resolve_aov`` (mean albedo, unit mean
    normal, mean axial depth, -1 where no sample hit); with ``denoise.temporal`` and a history, the frame is
    blended into the history moved to this frame's pixels (``reproject``; pixels without accepted history restart
    at a count of 1), else the frame alone is the running mean; ``denoised = denoise(running mean, albedo,
    normal, depth)``; ``srgb = encode_srgb(tonemap(linear))`` and ``denoised_srgb`` likewise.

    Returns exactly the names of ``settings.outputs``, in that order: ``linear``, ``albedo``, ``normal`` and
    ``denoised`` float32 ``(nenv, ncam, height, width, 3)``; ``srgb`` and ``denoised_srgb`` uint8 of that shape;
    ``depth`` float32 ``(nenv, ncam, height, width)`` (-1 where no sample hit); ``segmentation`` int32 of that
    shape. With ``denoise.temporal`` it adds ``'history'``: a dict of the running mean ``linear``, its per-pixel
    frame ``count``, this frame's ``depth`` and ``segmentation`` and the camera poses ``cam_xpos``,
    ``cam_xmat``, to pass to the next frame. ``linear`` is always the frame itself (raw); only the denoised
    images use the running mean. Raises ValueError when a needed pass is None or a shape is wrong. Runs on the
    host; the stages run where they run (``resolve_aov``, ``reproject`` and the sRGB encoding are host NumPy on
    every device).
    """
    settings = _settings(settings)
    width, height = _scene.resolution(m)
    ncam = int(m.ncam)
    total = _float('total', total)
    if total.ndim != 3 or total.shape[1:] != (ncam * height * width, 3):
        raise ValueError(f'pathtrace: total must have shape (nenv, {ncam * height * width}, 3), got {total.shape}')
    nenv = total.shape[0]
    image = (nenv, ncam, height, width)
    if not nenv:
        return _empty(settings, image)
    outputs = settings.outputs
    denoise = settings.denoise
    temporal = denoise is not None and denoise.temporal
    need_aov, need_segmentation = _needs(settings)

    linear = np.asarray(stages.resolve(total, count, settings.exposure), dtype=np.float32).reshape(*image, 3)
    albedo = normal = depth = labels = None
    if need_aov:
        if aov is None:
            raise ValueError('pathtrace: these settings need the AOV sums (aov), got None')
        aov = _float('aov', aov)
        if aov.shape != (nenv, ncam * height * width, AOV_WIDTH):
            raise ValueError(f'pathtrace: aov must have shape {(nenv, ncam * height * width, AOV_WIDTH)}, '
                             f'got {aov.shape}')
        albedo, normal, depth = (np.asarray(part, np.float32) for part in resolve_aov(aov))
        albedo, normal, depth = albedo.reshape(*image, 3), normal.reshape(*image, 3), depth.reshape(image)
    if need_segmentation:
        if segmentation is None:
            raise ValueError('pathtrace: these settings need the first-hit geom ids (segmentation), got None')
        labels = _image('segmentation', segmentation, image, np.int32)

    running, counted = linear, None
    if temporal:
        cam_xpos = np.array(_vectors('cam_xpos', cam_xpos, nenv, ncam))
        cam_xmat = np.array(_matrices('cam_xmat', cam_xmat, nenv, ncam))
        running, counted = _blend(stages, m, settings, linear, depth, labels, cam_xpos, cam_xmat, history)

    images = {'linear': linear, 'albedo': albedo, 'normal': normal, 'depth': depth, 'segmentation': labels}
    if any(name in outputs for name in _DENOISED):
        images['denoised'] = np.asarray(stages.denoise(
            running, albedo, normal, depth, iterations=denoise.iterations, sigma_color=denoise.sigma_color,
            sigma_normal=denoise.sigma_normal, sigma_depth=denoise.sigma_depth, sigma_albedo=denoise.sigma_albedo,
            demodulate=denoise.demodulate), dtype=np.float32).reshape(*image, 3)
    if 'srgb' in outputs:
        images['srgb'] = encode_srgb(stages.tonemap(linear, settings.tonemap))
    if 'denoised_srgb' in outputs:
        images['denoised_srgb'] = encode_srgb(stages.tonemap(images['denoised'], settings.tonemap))

    result = {name: images[name] for name in outputs}
    if temporal:
        result['history'] = {'linear': running, 'count': counted, 'depth': depth, 'segmentation': labels,
                             'cam_xpos': cam_xpos, 'cam_xmat': cam_xmat}
    return result


def compact(alive):
    """Gather the live lanes of every environment to the front of a padded batch.

    alive  (nenv, nlane) bool.

    Returns ``(index, mask)``, both ``(nenv, n)`` with ``n`` the largest number of live lanes in any environment:
    ``index`` (int64) holds the live lane indices of each environment in ascending order, then 0 as padding;
    ``mask`` is True on the live entries. Host, every device.
    """
    alive = np.asarray(alive)
    if alive.dtype != np.bool_:
        raise TypeError(f'pathtrace: alive must be boolean, got {alive.dtype}')
    if alive.ndim != 2:
        raise ValueError(f'pathtrace: alive must have shape (nenv, nlane), got {alive.shape}')
    live = alive.sum(axis=1)
    width = int(live.max()) if live.size else 0
    order = np.argsort(~alive, axis=1, kind='stable')[:, :width]
    mask = np.arange(width)[None, :] < live[:, None]
    return np.where(mask, order, 0).astype(np.int64), mask


def nearest(stages, scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid):
    """The nearest surface of every ray that is not cut away by an alpha cutout, as a ``Hit``.

    stages     a ``Stages`` (``intersect`` and ``cutout`` are used).
    scene      the path tracing ``Scene``; its settings give ``cutout_layers``.
    geom_xpos  (nenv, ngeom, 3) geom positions; geom_xmat (nenv, ngeom, 3, 3) or (nenv, ngeom, 9) rotations.
    ray_pnt    (nenv, nray, 3) origins; ray_vec (nenv, nray, 3) unit directions.
    t_max      (nenv, nray) exclusive limit of the hit distance (``MISS``: unbounded).
    valid      (nenv, nray) bool.

    First ``intersect``. When the scene has cutout geoms (``Scene.cutout``) and ``cutout_layers > 0``, then up
    to ``cutout_layers`` times: the hits that ``cutout`` lets pass are traced again from just behind the hit
    (``scene.epsilon`` past it) with the remaining limit, and their hit is replaced by the new one. ``t`` is
    always measured from the original origin (a miss stays ``MISS``). A lane still cut after the last layer
    keeps its last hit as an opaque surface. Without cutout geoms this is ``intersect`` alone. Runs on the host;
    the stages run where they run.
    """
    hit = stages.intersect(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid)
    layers = scene.settings.cutout_layers
    if not layers or not np.asarray(scene.cutout, dtype=bool).any():
        return hit
    fields = {name: np.array(value) for name, value in zip(hit._fields, hit, strict=True)}
    t = fields['t']
    origin = np.array(ray_pnt)
    direction = np.asarray(ray_vec)
    dtype = np.result_type(origin, direction)
    origin = origin.astype(dtype, copy=False)
    limit = np.broadcast_to(np.asarray(t_max), t.shape).astype(dtype)
    travelled = np.zeros(t.shape, dtype)
    step = t.astype(dtype)                    # distance of the latest hit from the latest origin
    active = np.asarray(valid, dtype=bool) & (fields['geomid'] >= 0)
    epsilon = dtype.type(scene.epsilon)
    for _ in range(layers):
        if not active.any():
            break
        geomid = np.where(active, fields['geomid'], -1).astype(np.int32)
        cut = active & np.asarray(stages.cutout(scene, geomid, fields['uv'], active), dtype=bool)
        if not cut.any():
            break
        advance = np.where(cut, step + epsilon, 0).astype(dtype)
        origin = np.where(cut[..., None], origin + advance[..., None] * direction, origin).astype(dtype)
        travelled = (travelled + advance).astype(dtype)
        limit = np.where(cut, np.maximum(limit - advance, 0), limit).astype(dtype)
        again = stages.intersect(scene, geom_xpos, geom_xmat, origin, direction, limit, cut)
        again = {name: np.asarray(value) for name, value in zip(again._fields, again, strict=True)}
        found = cut & (again['geomid'] >= 0)
        step = np.where(cut, again['t'], step).astype(dtype)
        for name, value in again.items():
            lanes = cut.reshape(cut.shape + (1,) * (value.ndim - cut.ndim))
            fields[name] = np.where(lanes, value, fields[name]).astype(fields[name].dtype)
        # Misses keep MISS; adding the travelled distance to MISS would overflow float32.
        reached = travelled + np.where(found, again['t'], 0).astype(dtype)
        fields['t'] = np.where(cut, np.where(found, reached, MISS), t).astype(t.dtype)
        t = fields['t']
        active = found
    return type(hit)(**fields)
