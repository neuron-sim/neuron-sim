"""Denoising of path-traced images in NumPy (device "reference", on the host).

``atrous`` is an edge-avoiding à-trous wavelet filter after Dammertz et al. 2010. Each pass averages a 5 x 5
grid of taps ``step`` pixels apart, weighted by the B3 spline and by how much each tap differs from the centre
pixel in colour, normal, depth and albedo, so edges between surfaces stay sharp. Passes double the step, so a few
passes reach far. ``atrous_step`` is one pass.

``temporal`` blends a new frame into the running mean of earlier frames, and ``reproject`` finds where each
pixel was in the previous frame of the same camera, so that only pixels that still show the same surface keep
their history.

Image arguments are ``(..., H, W, 3)`` float32 or float64 arrays with any leading axes, for example
``(nenv, ncam, H, W, 3)``; depth is ``(..., H, W)`` (axial distance, ``-1`` or any negative value where nothing
was hit). The filters compute in float64 and return the dtype of ``color``. ``atrous_step``, ``atrous`` and
``temporal`` have kernels; ``reproject`` is host math on every device.
"""

from collections.abc import Mapping
from math import isfinite

import numpy as np

from neuron_sim.render.pathtrace.pathtrace_denoise.static import EPSILON, WEIGHTS
from neuron_sim.render.pathtrace.pathtrace_math import reference as _math

_FLOATS = (np.dtype(np.float32), np.dtype(np.float64))
_SIGMAS = ('sigma_color', 'sigma_normal', 'sigma_depth', 'sigma_albedo')
# Smallest edge-stopping width: keeps 1 / sigma^2 finite in float32.
_SIGMA_MIN = 1e-15


def _real(value, name, function):
    """``value`` as a Python float after checking it is a real number (not a bool)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f'{function}: {name} must be a real number, got {type(value).__name__}')
    return float(value)


def _whole(value, name, function, low):
    """``value`` as a Python int after checking it is an integer >= ``low``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f'{function}: {name} must be an integer, got {type(value).__name__}')
    if value < low:
        raise ValueError(f'{function}: {name} must be >= {low}, got {value}')
    return int(value)


def _float_array(value, name, function):
    array = np.asarray(value)
    if array.dtype not in _FLOATS:
        raise TypeError(f'{function}: {name} must be float32 or float64, got {array.dtype}')
    return array


def _images(color, albedo, normal, depth, function):
    """Checked image arguments, unchanged; ``color`` is ``(..., H, W, 3)`` and the guides match it."""
    color = _float_array(color, 'color', function)
    if color.ndim < 3 or color.shape[-1] != 3:
        raise ValueError(f'{function}: color must have shape (..., H, W, 3), got {color.shape}')
    albedo = _float_array(albedo, 'albedo', function)
    normal = _float_array(normal, 'normal', function)
    depth = _float_array(depth, 'depth', function)
    for array, name in ((albedo, 'albedo'), (normal, 'normal')):
        if array.shape != color.shape:
            raise ValueError(f'{function}: {name} must have shape {color.shape}, got {array.shape}')
    if depth.shape != color.shape[:-1]:
        raise ValueError(f'{function}: depth must have shape {color.shape[:-1]}, got {depth.shape}')
    return color, albedo, normal, depth


def _sigmas(sigmas, function):
    """The four edge-stopping widths as Python floats, each >= 1e-15 (``inf`` turns its term off)."""
    values = []
    for name in _SIGMAS:
        value = _real(sigmas[name], name, function)
        if not value >= _SIGMA_MIN:
            raise ValueError(f'{function}: {name} must be >= {_SIGMA_MIN} (or inf), got {sigmas[name]}')
        values.append(value)
    return tuple(values)


def _hits(depth):
    """``(hit, z)``: which pixels hit a surface (depth >= 0) and their depth, 0 elsewhere (float64)."""
    depth = np.asarray(depth, np.float64)
    hit = depth >= 0
    return hit, np.where(hit, depth, 0.)


def _pad(array, reach, value):
    """``array`` padded by ``reach`` pixels on both image axes with ``value``; image axes are -3, -2 or -2, -1."""
    widths = [(0, 0)] * array.ndim
    axes = (-3, -2) if array.ndim == 4 else (-2, -1)
    for axis in axes:
        widths[axis] = (reach, reach)
    return np.pad(array, widths, constant_values=value)


def _squared(a, b):
    """Squared distance over the last axis."""
    difference = a - b
    return np.sum(difference * difference, axis=-1)


def _filter(color, albedo, normal, depth, step, sigma_color, sigma_normal, sigma_depth, sigma_albedo):
    """One à-trous pass on float64 ``(B, H, W, 3)`` images; returns float64 ``(B, H, W, 3)``."""
    height, width = depth.shape[-2:]
    reach = 2 * step
    hit, z = _hits(depth)
    inside = _pad(np.ones(depth.shape, bool), reach, False)
    padded_hit = _pad(hit, reach, False)
    padded_z = _pad(z, reach, 0.)
    padded = tuple(_pad(image, reach, 0.) for image in (color, albedo, normal))
    k_color, k_normal, k_depth, k_albedo = (1. / (sigma * sigma) for sigma in
                                            (sigma_color, sigma_normal, sigma_depth, sigma_albedo))
    scale = np.maximum(z, EPSILON)
    total = np.zeros(color.shape, np.float64)
    weight = np.zeros(depth.shape, np.float64)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        for dy in range(-2, 3):
            rows = slice(reach + dy * step, reach + dy * step + height)
            for dx in range(-2, 3):
                cols = slice(reach + dx * step, reach + dx * step + width)
                tap = (slice(None), rows, cols)
                color_q, albedo_q, normal_q = (image[tap] for image in padded)
                hit_q = padded_hit[tap]
                exponent = k_color * _squared(color_q, color)
                relative = (z - padded_z[tap]) / scale
                guides = (k_normal * _squared(normal_q, normal) + k_depth * relative * relative
                          + k_albedo * _squared(albedo_q, albedo))
                exponent = exponent + np.where(hit & hit_q, guides, 0.)
                same = inside[tap] & (hit_q == hit)
                value = np.where(same, WEIGHTS[dy + 2] * WEIGHTS[dx + 2] * np.exp(-exponent), 0.)
                total += value[..., None] * color_q
                weight += value
        return total / weight[..., None]


def _flat(color, albedo, normal, depth):
    """The images as float64 arrays with the leading axes merged into one: ``(B, H, W, 3)`` and ``(B, H, W)``."""
    height, width = depth.shape[-2:]
    return (tuple(np.asarray(image, np.float64).reshape(-1, height, width, 3) for image in (color, albedo, normal))
            + (np.asarray(depth, np.float64).reshape(-1, height, width),))


def _schedule(iterations, sigma_color):
    """``(step, sigma_color)`` of each pass: pass i uses step ``2^i`` and ``sigma_color * 2^(-i/2)``."""
    return tuple((1 << index, sigma_color * 2. ** (-index / 2.)) for index in range(iterations))


def _demodulation(albedo, depth):
    """The per-pixel divisor of demodulation as float64 ``(..., 3)``.

    ``max(albedo, EPSILON)`` on hit pixels whose albedo luminance exceeds ``EPSILON``, else 1 (unchanged).
    """
    albedo = np.asarray(albedo, np.float64)
    hit, _ = _hits(depth)
    use = hit & (_math.luminance(albedo) > EPSILON)
    return np.where(use[..., None], np.maximum(albedo, EPSILON), 1.)


def atrous_step(color, albedo, normal, depth, step, *, sigma_color, sigma_normal, sigma_depth, sigma_albedo):
    """One pass of the edge-avoiding à-trous filter (Dammertz et al. 2010); returns the dtype of ``color``.

    color, albedo, normal ``(..., H, W, 3)`` and depth ``(..., H, W)`` (negative = no hit), float32 or float64.
    step: integer >= 1, the distance in pixels between taps. For pixel p and tap q = p + step (dx, dy) with dx,
    dy in -2..2 the weight is ``WEIGHTS[dx+2] WEIGHTS[dy+2] exp(-|c_p - c_q|^2 / sigma_color^2)`` times, when
    both pixels hit a surface, ``exp(-|n_p - n_q|^2 / sigma_normal^2) exp(-((z_p - z_q) / max(z_p,
    EPSILON))^2 / sigma_depth^2) exp(-|a_p - a_q|^2 / sigma_albedo^2)``. Taps outside the image and taps whose
    hit class differs from p weigh 0; two misses use the colour term only. The result is ``sum w c_q / sum w``;
    the centre tap keeps the sum above 0. Every sigma is a real number >= 1e-15 (``inf`` turns its term off).
    Runs on the host in float64.
    """
    color, albedo, normal, depth = _images(color, albedo, normal, depth, 'atrous_step')
    step = _whole(step, 'step', 'atrous_step', 1)
    sigmas = _sigmas(dict(sigma_color=sigma_color, sigma_normal=sigma_normal, sigma_depth=sigma_depth,
                          sigma_albedo=sigma_albedo), 'atrous_step')
    result = _filter(*_flat(color, albedo, normal, depth), step, *sigmas)
    return result.reshape(color.shape).astype(color.dtype)


def atrous(color, albedo, normal, depth, *, iterations, sigma_color, sigma_normal, sigma_depth, sigma_albedo,
           demodulate):
    """The edge-avoiding à-trous filter over ``iterations`` passes; returns the dtype of ``color``.

    Arguments as ``atrous_step``. Pass i (from 0) uses step ``2^i`` and ``sigma_color * 2^(-i/2)``; the guides
    stay the same in every pass. iterations: integer >= 0 (0 returns a copy of ``color``). demodulate: bool;
    when True the colour is divided by ``max(albedo, EPSILON)`` on hit pixels whose albedo luminance exceeds
    ``EPSILON`` before filtering and multiplied back after, so texture detail in the albedo is not blurred.
    Runs on the host in float64.
    """
    color, albedo, normal, depth = _images(color, albedo, normal, depth, 'atrous')
    iterations = _whole(iterations, 'iterations', 'atrous', 0)
    sigma_color, *guides = _sigmas(dict(sigma_color=sigma_color, sigma_normal=sigma_normal, sigma_depth=sigma_depth,
                                        sigma_albedo=sigma_albedo), 'atrous')
    if not isinstance(demodulate, (bool, np.bool_)):
        raise TypeError(f'atrous: demodulate must be True or False, got {type(demodulate).__name__}')
    image, flat_albedo, flat_normal, flat_depth = _flat(color, albedo, normal, depth)
    divisor = _demodulation(flat_albedo, flat_depth) if demodulate else None
    if divisor is not None:
        image = image / divisor
    for step, sigma in _schedule(iterations, sigma_color):
        image = _filter(image, flat_albedo, flat_normal, flat_depth, step, sigma, *guides)
    if divisor is not None:
        image = image * divisor
    return image.reshape(color.shape).astype(color.dtype)


def _temporal_inputs(color, history, count, accept, max_frames):
    """Checked temporal arguments: the arrays unchanged and ``max_frames`` as an int."""
    color = _float_array(color, 'color', 'temporal')
    history = _float_array(history, 'history', 'temporal')
    if color.ndim < 1 or color.shape[-1] != 3:
        raise ValueError(f'temporal: color must have shape (..., 3), got {color.shape}')
    if history.shape != color.shape:
        raise ValueError(f'temporal: history must have shape {color.shape}, got {history.shape}')
    count = np.asarray(count)
    if count.dtype == np.bool_ or count.dtype.kind not in 'iuf':
        raise TypeError(f'temporal: count must hold whole numbers, got {count.dtype}')
    if count.shape != color.shape[:-1]:
        raise ValueError(f'temporal: count must have shape {color.shape[:-1]}, got {count.shape}')
    if count.size and (not np.all(np.isfinite(count)) or np.any(count < 0) or np.any(count != np.floor(count))):
        raise ValueError('temporal: count must hold whole numbers >= 0')
    accept = np.asarray(accept)
    if accept.dtype != np.bool_:
        raise TypeError(f'temporal: accept must be boolean, got {accept.dtype}')
    if accept.shape != color.shape[:-1]:
        raise ValueError(f'temporal: accept must have shape {color.shape[:-1]}, got {accept.shape}')
    max_frames = _whole(max_frames, 'max_frames', 'temporal', 1)
    return color, history, count, accept, max_frames


def temporal(color, history, count, accept, max_frames):
    """Blend a new frame into the running mean of earlier frames; returns ``(blended, counted)``.

    color, history ``(..., 3)`` float32 or float64: the new frame and the mean of the earlier frames, already
    moved to the new frame's pixels. count ``(...)`` whole numbers >= 0 (integer or float dtype): how many frames
    ``history`` averages. accept ``(...)`` bool: which pixels keep their history. max_frames: integer >= 1.
    ``counted = where(accept, min(count + 1, max_frames), 1)`` with the dtype of ``count`` and
    ``blended = where(accept, history + (color - history) / counted, color)`` with the common dtype of
    ``color`` and ``history``: an exact running mean until ``max_frames`` frames, then an exponential average.
    Runs on the host.
    """
    color, history, count, accept, max_frames = _temporal_inputs(color, history, count, accept, max_frames)
    wide = count.astype(np.float64 if count.dtype.kind == 'f' else np.int64)
    counted = np.where(accept, np.minimum(wide + 1, max_frames), 1).astype(count.dtype)
    dtype = np.result_type(color, history)
    color, history = color.astype(dtype, copy=False), history.astype(dtype, copy=False)
    divisor = counted.astype(dtype)[..., None]
    blended = np.where(accept[..., None], history + (color - history) / divisor, color)
    return blended.astype(dtype, copy=False), counted


def _focal(focal, ncam):
    """Per camera None (a lens camera), a focal length (> 0, finite) or a checked ``(fx, fy, column, row)``."""
    if isinstance(focal, (str, bytes)) or not hasattr(focal, '__len__'):
        raise TypeError(f'reproject: focal must be a sequence of {ncam} numbers or None, got {type(focal).__name__}')
    if len(focal) != ncam:
        raise ValueError(f'reproject: focal must have {ncam} entries, got {len(focal)}')
    values = []
    for value in focal:
        if value is None:
            values.append(None)
            continue
        if not isinstance(value, (str, bytes)) and hasattr(value, '__len__'):
            if len(value) != 4:
                raise ValueError(f'reproject: a calibrated camera is (fx, fy, column, row), got {len(value)} values')
            lens = tuple(_real(item, 'focal', 'reproject') for item in value)
            if not (all(isfinite(item) for item in lens) and lens[0] > 0 and lens[1] > 0):
                raise ValueError(f'reproject: focal lengths must be finite and > 0 and the axis finite, got {lens}')
            values.append(lens)
            continue
        value = _real(value, 'focal', 'reproject')
        if not (isfinite(value) and value > 0):
            raise ValueError(f'reproject: focal lengths must be finite and > 0, got {value}')
        values.append(value)
    return tuple(values)


def _frame(depth, segmentation, cam_xpos, cam_xmat, name):
    """Checked ``(depth, segmentation, cam_xpos, cam_xmat)`` of one frame, as float64 / int64 arrays."""
    depth = _float_array(depth, f'{name}depth', 'reproject')
    if depth.ndim != 4:
        raise ValueError(f'reproject: {name}depth must have shape (n, ncam, H, W), got {depth.shape}')
    segmentation = np.asarray(segmentation)
    if segmentation.dtype == np.bool_ or segmentation.dtype.kind not in 'iu':
        raise TypeError(f'reproject: {name}segmentation must hold integers, got {segmentation.dtype}')
    if segmentation.shape != depth.shape:
        raise ValueError(f'reproject: {name}segmentation must have shape {depth.shape}, got {segmentation.shape}')
    cam_xpos = _float_array(cam_xpos, f'{name}cam_xpos', 'reproject')
    cam_xmat = _float_array(cam_xmat, f'{name}cam_xmat', 'reproject')
    if cam_xpos.shape != (*depth.shape[:2], 3):
        raise ValueError(f'reproject: {name}cam_xpos must have shape {(*depth.shape[:2], 3)}, got {cam_xpos.shape}')
    if cam_xmat.shape != (*depth.shape[:2], 3, 3):
        raise ValueError(f'reproject: {name}cam_xmat must have shape {(*depth.shape[:2], 3, 3)}, '
                         f'got {cam_xmat.shape}')
    return (np.asarray(depth, np.float64), segmentation.astype(np.int64), np.asarray(cam_xpos, np.float64),
            np.asarray(cam_xmat, np.float64))


def _previous(previous, shape):
    """The checked arrays of the previous frame from the mapping ``previous``."""
    if not isinstance(previous, Mapping):
        raise TypeError(f'reproject: previous must be a mapping, got {type(previous).__name__}')
    missing = [name for name in ('depth', 'segmentation', 'cam_xpos', 'cam_xmat') if name not in previous]
    if missing:
        raise ValueError(f'reproject: previous lacks {", ".join(missing)}')
    frame = _frame(previous['depth'], previous['segmentation'], previous['cam_xpos'], previous['cam_xmat'],
                   'previous ')
    if frame[0].shape != shape:
        raise ValueError(f'reproject: previous depth must have shape {shape}, got {frame[0].shape}')
    return frame


def _same_surface(z_previous, segmentation_previous, z_expected, segmentation, tolerance):
    """True where the previous pixel shows the same geom at the expected depth (hits only)."""
    return ((segmentation_previous == segmentation) & (z_previous >= 0) & (z_expected > 0)
            & (np.abs(z_previous - z_expected) <= tolerance * z_expected))


def _identity(depth, segmentation, previous_depth, previous_segmentation, tolerance):
    """Acceptance of the same pixel: same geom id and, on hits, depth within the tolerance; misses stay misses."""
    hit = depth >= 0
    misses = ~hit & ~(previous_depth >= 0) & (previous_segmentation == segmentation)
    with np.errstate(invalid='ignore'):
        hits = hit & _same_surface(previous_depth, previous_segmentation, depth, segmentation, tolerance)
    return misses | hits


def _project(depth, segmentation, previous_depth, previous_segmentation, xpos, xmat, previous_xpos, previous_xmat,
             focal, tolerance):
    """Pinhole reprojection of one camera's hit pixels ``(n, H, W)``; returns flat indices, -1 rejected.

    ``focal`` is a focal length (square pixels, axis at the image centre) or ``(fx, fy, column, row)``."""
    height, width = depth.shape[-2:]
    fx, fy, centre_x, centre_y = (focal, focal, (width - 1) / 2., (height - 1) / 2.) if np.ndim(focal) == 0 else focal
    u = (np.arange(width) - centre_x) / fx
    v = -(np.arange(height) - centre_y) / fy
    hit = depth >= 0
    z = np.where(hit, depth, 0.)
    local = np.stack(np.broadcast_arrays(u[None, None, :] * z, v[None, :, None] * z, -z), axis=-1)
    world = xpos[:, None, None, :] + np.einsum('nij,nhwj->nhwi', xmat, local)
    seen = np.einsum('nji,nhwj->nhwi', previous_xmat, world - previous_xpos[:, None, None, :])
    expected = -seen[..., 2]
    front = expected > 0
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        safe = np.where(front, expected, 1.)
        col = np.rint(seen[..., 0] * fx / safe + centre_x)
        row = np.rint(-seen[..., 1] * fy / safe + centre_y)
        inside = hit & front & (col >= 0) & (col <= width - 1) & (row >= 0) & (row <= height - 1)
    col = np.where(inside, col, 0).astype(np.int64)
    row = np.where(inside, row, 0).astype(np.int64)
    env = np.arange(depth.shape[0])[:, None, None]
    with np.errstate(invalid='ignore'):
        accept = inside & _same_surface(previous_depth[env, row, col], previous_segmentation[env, row, col],
                                        expected, segmentation, tolerance)
    return np.where(accept, row * width + col, -1)


def reproject(depth, segmentation, previous, cam_xpos, cam_xmat, focal, *, tolerance):
    """Where each pixel of this frame was in the previous frame of the same camera; ``(n, ncam, H, W)`` int64.

    depth ``(n, ncam, H, W)`` float32 or float64 (axial distance, negative = no hit), segmentation ``(n, ncam,
    H, W)`` integer geom ids (-1 misses). previous: a mapping with the previous frame's ``depth``,
    ``segmentation``, ``cam_xpos (n, ncam, 3)`` and ``cam_xmat (n, ncam, 3, 3)``. cam_xpos, cam_xmat: this
    frame's camera poses. focal: per camera the pinhole focal length in pixels (``H / (2 tan(fovy / 2))``), or
    for a calibrated camera ``(fx, fy, column, row)``: its two focal lengths and the pixel-centre coordinates of
    its optical axis (``camera_lens.Camera``); None for a lens camera. tolerance: relative depth tolerance > 0.

    Returns flat indices into the previous ``(H, W)`` image, -1 where the history is rejected. A camera whose
    pose did not change maps every pixel to itself, accepted when the geom id is the same and, on hits, the
    depth agrees within ``tolerance``. A moved pinhole camera projects each hit pixel's world point into the
    previous camera (camera looking along -z of ``cam_xmat``, optical axis at the pixel centre ``(W - 1) / 2``,
    ``(H - 1) / 2`` or the calibrated camera's, rounded to the nearest pixel) and accepts it when it lands inside the image on the same geom id and
    ``|z_previous - z_expected| <= tolerance * z_expected``; its misses are rejected. A moved lens camera
    rejects all its pixels. Host math in float64 on every device.
    """
    depth, segmentation, cam_xpos, cam_xmat = _frame(depth, segmentation, cam_xpos, cam_xmat, '')
    previous_depth, previous_segmentation, previous_xpos, previous_xmat = _previous(previous, depth.shape)
    nenv, ncam, height, width = depth.shape
    focal = _focal(focal, ncam)
    tolerance = _real(tolerance, 'tolerance', 'reproject')
    if not (isfinite(tolerance) and tolerance > 0):
        raise ValueError(f'reproject: tolerance must be finite and > 0, got {tolerance}')
    pixels = np.arange(height * width, dtype=np.int64).reshape(height, width)
    index = np.full(depth.shape, -1, np.int64)
    for cam in range(ncam):
        still = (np.all(cam_xpos[:, cam] == previous_xpos[:, cam], axis=-1)
                 & np.all(cam_xmat[:, cam] == previous_xmat[:, cam], axis=(-2, -1)))
        same = _identity(depth[:, cam], segmentation[:, cam], previous_depth[:, cam], previous_segmentation[:, cam],
                         tolerance)
        mapped = np.where(same, pixels, -1)
        if focal[cam] is not None:
            moved = _project(depth[:, cam], segmentation[:, cam], previous_depth[:, cam],
                             previous_segmentation[:, cam], cam_xpos[:, cam], cam_xmat[:, cam],
                             previous_xpos[:, cam], previous_xmat[:, cam], focal[cam], tolerance)
        else:
            moved = np.full(mapped.shape, -1, np.int64)
        index[:, cam] = np.where(still[:, None, None], mapped, moved)
    return index
