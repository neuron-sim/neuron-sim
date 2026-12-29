"""Opt-in tiled rasterisation with inclusive camera-space -Z clipping."""

import numpy as np

from neuron_sim.runtime.layout_render import BIN_CAPACITY
from neuron_sim.render.core.raster.static import candidates, check_supported, pixels
from neuron_sim.render.core.raster_clip.static import make_raster_clip
from neuron_sim.render.core.raster_setup.static import drawn_primitives, make_raster_tiles
from neuron_sim.render.core.render_mesh import make_render_mesh
from neuron_sim.render.core.raster_setup import reference as _raster_setup
from neuron_sim.render.core.raster import reference as raster


def _inside(depth, clip):
    near, far = clip.T.reshape(2, 1, len(clip), *([1] * (depth.ndim - 2)))
    return (depth >= near) & (depth <= far)


def _setup(model, data, clip):
    check_supported(model)
    vertices = _raster_setup.transform(model, data)
    coef, mask = _raster_setup.coefficients(vertices)
    axial = -vertices.tri_vert[..., 2]
    lower, upper = axial.min(axis=-1), axial.max(axis=-1)
    overlap = (upper >= clip[None, :, 0, None]) & (lower <= clip[None, :, 1, None])
    normal = vertices.plane_normal
    parallel = np.all(normal[..., :2] == 0, axis=-1)
    plane = -vertices.plane_offset / np.where(parallel, normal[..., 2], 1)
    mask &= np.concatenate((overlap, ~parallel | _inside(plane, clip)), axis=-1) & drawn_primitives(model)
    constant = np.concatenate((np.where(lower == upper, lower, np.nan), np.where(parallel, plane, np.nan)), axis=-1)
    buckets = _raster_setup.bin(coef, mask, make_raster_tiles(model))
    return coef, mask, constant, buckets


def bin(model, data, intervals):
    """Return the clipped BinResult in the original primitive numbering."""
    model = model.cast(data.dtype)
    return _setup(model, data, make_raster_clip(model, intervals))[-1]


def _batches(buckets, tile, count):
    yield buckets.indices[..., tile, :min(count, BIN_CAPACITY)]
    replay = buckets.overflow[..., tile, None] > 0
    if np.any(replay):
        for start in range(0, count, BIN_CAPACITY):
            ids = np.arange(start, min(start + BIN_CAPACITY, count), dtype=np.int32)
            yield np.where(replay, ids, -1)


def _flat_tile(setup, tile, rays, clip, order, rank, flat):
    coef, mask, constant, buckets = setup
    shape = (*mask.shape[:2], rays.shape[1])
    best = np.full(shape, np.inf, dtype=coef.dtype)
    sentinel = np.iinfo(np.int32).max
    winner = np.full(shape, sentinel, dtype=np.int32)
    for ids in _batches(buckets, tile, len(order)):
        safe = np.maximum(ids, 0)
        valid = (ids >= 0) & flat[safe] & np.take_along_axis(mask, safe, axis=2)
        rows = np.take_along_axis(coef, safe[..., None, None], axis=2)
        values = np.einsum('eckij,cpj->ecpki', rows, rays)
        hit = valid[:, :, None] & np.all(values[..., :3] >= 0, axis=-1) & (values[..., 3] > 0)
        depth = np.full(hit.shape, np.inf, dtype=coef.dtype)
        np.divide(1, values[..., 3], out=depth, where=hit)
        fixed = np.take_along_axis(constant, safe, axis=2)[:, :, None]
        depth = np.where(np.isfinite(fixed), fixed, depth)
        hit &= _inside(depth, clip)
        nearest = np.min(np.where(hit, depth, np.inf), axis=-1)
        tied = hit & (depth == nearest[..., None])
        index = np.min(np.where(tied, rank[safe][:, :, None], sentinel), axis=-1)
        update = (nearest < best) | ((nearest == best) & (index < winner))
        best, winner = np.minimum(best, nearest), np.where(update, index, winner)
    return np.where(winner == sentinel, -1, best), order[np.where(winner == sentinel, 0, winner)]


def _intervals(model):
    """The clip table ``Options(clip=...)`` stored in the model statics, else None."""
    from neuron_sim.render.wiring import statics

    return statics.selected(model, 'clip')


def run(model, data, intervals=None):
    """Render with a camera table: explicit (ncam, 2) ``intervals``, e.g. make_raster_clip(mjm).

    Without ``intervals``: the table ``Options(clip=...)`` stored in the model statics; a model without it
    raises ValueError (provide intervals).
    """
    model = model.cast(data.dtype)
    clip = make_raster_clip(model, _intervals(model) if intervals is None else intervals)
    setup = _setup(model, data, clip)
    result = _raster_setup.record_overflow(data, setup[-1])
    tiles, directions = pixels(model)
    mesh = make_render_mesh(model)
    geom = np.concatenate((mesh.tri_geom, mesh.plane_geom))
    order, rank, flat, curved = candidates(model)
    faces = np.einsum('etij,tj->eti', data.geom_xmat[:, mesh.tri_geom], mesh.tri_normal)
    normals = np.concatenate((faces, data.geom_xmat[:, mesh.plane_geom][..., 2]), axis=1)
    light = -data.light_xdir[:, :1] if model.nlight else data.cam_xmat[..., :, 2]
    image = data.raster_depth.shape
    shape = (*image[:2], image[2] * image[3])
    depth = np.full(shape, -1, dtype=data.dtype)
    geomid = np.full(shape, -1, dtype=np.int32)
    normal = np.zeros((*shape, 3), dtype=data.dtype)
    rgb = np.zeros_like(normal)
    for tile in range(len(tiles.indices) if len(geom) else 0):
        rays = directions[:, tile]
        best, primitive = _flat_tile(setup, tile, rays, clip, order, rank, flat)
        gid = geom[primitive]
        face = normals[np.arange(data.nenv)[:, None, None], primitive]
        if curved:
            world = np.einsum('ecij,cpj->ecpi', data.cam_xmat, rays)
            empty = np.full_like(best, -1)
            for kind, group in curved:
                for index in range(len(group)):
                    candidate, obj, direction = raster._curved(
                        model, data, kind, group[index:index + 1], world, empty, gid, face)
                    accept = _inside(candidate, clip) & (
                        (best < 0) | (candidate < best) | ((candidate == best) & (obj < gid)))
                    best = np.where(accept, candidate, best)
                    gid = np.where(accept, obj, gid)
                    face = np.where(accept[..., None], direction, face)
        hit = best >= 0
        shade = .3 + .7 * np.maximum(0, np.sum(face * light[..., None, :], axis=-1))
        color = model.geom_rgba[gid, :3] * shade[..., None]
        valid = tiles.valid[tile]
        dest = tiles.indices[tile, valid]
        depth[..., dest] = best[..., valid]
        geomid[..., dest] = np.where(hit, gid, -1)[..., valid]
        normal[..., dest, :] = np.where(hit[..., None], face, 0)[..., valid, :]
        rgb[..., dest, :] = np.where(hit[..., None], color, 0)[..., valid, :]
    return result.replace(raster_depth=depth.reshape(image), raster_geomid=geomid.reshape(image),
                          raster_normal=normal.reshape(*image, 3), raster_rgb=rgb.reshape(*image, 3))
