"""Tiled homogeneous rasterisation with bounded overflow replay.

References: _raster_setup's coefficients, layout_render's -Z convention and
MuJoCo Warp compute_lighting's Lambert cosine. No source is copied.
"""

import numpy as np

from neuron_sim.runtime.layout_render import BIN_CAPACITY, _hw
from neuron_sim.render.core.raster.static import BINDING as BINDING
from neuron_sim.render.core.raster.static import candidates, check_supported, pixels
from neuron_sim.render.core.raster_setup.static import drawn_primitives, make_raster_tiles
from neuron_sim.render.core.render_mesh import make_render_mesh
from neuron_sim.render.core.raster_setup import reference as _raster_setup
from neuron_sim.primitives.ray_extra.reference import ray_cylinder
from neuron_sim.primitives.ray_prim.reference import ray_capsule, ray_ellipsoid, ray_sphere
from neuron_sim.render.wiring import raster_clip as wiring_raster_clip
from neuron_sim.render.wiring import statics
from neuron_sim.types import GeomType

_INTERSECT = {GeomType.SPHERE: ray_sphere, GeomType.ELLIPSOID: ray_ellipsoid,
              GeomType.CAPSULE: ray_capsule, GeomType.CYLINDER: ray_cylinder}


def _curved(m, d, kind, ids, direction, depth, geom, normal):
    """Intersect one same-shape batch. Camera-space ray Z is -1, so t is axial depth."""
    rotation = d.geom_xmat[:, ids]
    origin = np.einsum('ecgi,egij->ecgj', d.cam_xpos[:, :, None] - d.geom_xpos[:, None, ids], rotation)
    origin = origin[:, :, None]
    vec = np.einsum('ecpi,egij->ecpgj', direction, rotation)
    size = m.geom_size[ids]
    speed = np.linalg.norm(vec, axis=-1)
    projection = -np.sum(origin * vec, axis=-1) / speed
    padding = 8 * np.finfo(vec.dtype).eps * (np.abs(projection) + m.geom_rbound[ids])
    shift = np.maximum(projection - m.geom_rbound[ids] - padding, 0) / speed
    start = origin + shift[..., None] * vec
    dist = _INTERSECT[kind](size, start, vec)
    axial = np.where(dist >= 0, shift + dist, np.inf)
    index = np.argmin(axial, axis=-1)[..., None]
    nearest = np.take_along_axis(axial, index, axis=-1)[..., 0]
    gid = ids[index[..., 0]]
    update = np.isfinite(nearest) & ((depth < 0) | (nearest < depth) | ((nearest == depth) & (gid < geom)))
    point = start + np.where(np.isfinite(dist), dist, 0)[..., None] * vec
    if kind == GeomType.ELLIPSOID:
        point /= size ** 2
    elif kind == GeomType.CAPSULE:
        point[..., 2] -= np.clip(point[..., 2], -size[:, 1], size[:, 1])
    elif kind == GeomType.CYLINDER:
        denominator = np.where(vec[..., 2] != 0, vec[..., 2], 1)
        upper = (size[:, 1] - start[..., 2]) / denominator
        lower = (-size[:, 1] - start[..., 2]) / denominator
        cap = (np.abs(vec[..., 2]) > 1e-15) & ((dist == upper) | (dist == lower))
        point[..., :2] = np.where(cap[..., None], 0, point[..., :2])
        point[..., 2] = np.where(cap, np.sign(point[..., 2]), 0)
    face = np.take_along_axis(point, index[..., None], axis=-2)[..., 0, :]
    length = np.linalg.norm(face, axis=-1, keepdims=True)
    face /= np.where(length > 0, length, 1)
    world = np.einsum('...ij,...j->...i', d.geom_xmat[np.arange(d.nenv)[:, None, None], gid], face)
    return np.where(update, nearest, depth), np.where(update, gid, geom), np.where(update[..., None], world, normal)


def _winner(coef, mask, ids, directions, best, winner):
    """Reduce one bounded candidate batch, independent of its ordering."""
    values = np.einsum('...kij,...pj->...pki', coef, directions)
    hit = mask[..., None, :] & np.all(values[..., :3] >= 0, axis=-1) & (values[..., 3] > 0)
    inverse = np.where(hit, values[..., 3], 0)
    nearest = np.max(inverse, axis=-1)
    sentinel = np.iinfo(np.int32).max
    primitive = np.min(np.where(hit & (inverse == nearest[..., None]), ids[..., None, :], sentinel), axis=-1)
    update = (nearest > best) | ((nearest == best) & (primitive < winner))
    return np.where(update, nearest, best), np.where(update, primitive, winner)


def run(m, d):
    """Render all frames; replay overflowing tiles in original primitive order.

    Only tile and bounded primitive-batch loops are used. Working intersections
    never span more than one tile and BIN_CAPACITY primitives per frame.
    With camera clip planes selected (model statics), raster_clip renders the frame.
    """
    clip = statics.selected(m, 'clip')
    if clip is not None:
        return wiring_raster_clip.run(m, d, clip)
    return _render(m, d)


def _render(m, d):
    """The frame without the step's raster variants: model statics such as clip are not read.

    The batch camera query renders through this, so it gives the same image on every device.
    """
    m = m.cast(d.dtype)
    check_supported(m)
    mesh = make_render_mesh(m)
    coef, mask = _raster_setup.coefficients(_raster_setup.transform(m, d))
    mask = mask & drawn_primitives(m)
    buckets = _raster_setup.bin(coef, mask, make_raster_tiles(m))
    result = _raster_setup.record_overflow(d, buckets)
    tiles, directions = pixels(m)
    height, width = _hw(m)
    shape = (d.nenv, m.ncam, height * width)
    depth = np.full(shape, -1, dtype=d.dtype)
    geomid = np.full(shape, -1, dtype=np.int32)
    normal = np.zeros((*shape, 3), dtype=d.dtype)
    rgb = np.zeros_like(normal)
    primitive_geom = np.concatenate((mesh.tri_geom, mesh.plane_geom))
    if len(primitive_geom):
        order, rank, flat, curved = candidates(m)
        mask = mask & flat
        tri_normal = np.einsum('etij,tj->eti', d.geom_xmat[:, mesh.tri_geom], mesh.tri_normal)
        normals = np.concatenate((tri_normal, d.geom_xmat[:, mesh.plane_geom][..., 2]), axis=1)
        light = -d.light_xdir[:, :1] if m.nlight else d.cam_xmat[..., :, 2]
        for tile in range(len(tiles.indices)):
            ids = buckets.indices[..., tile, :]
            safe = np.maximum(ids, 0)
            batch_coef = np.take_along_axis(coef, safe[..., None, None], axis=2)
            batch_mask = np.take_along_axis(mask, safe, axis=2) & (ids >= 0)
            best = np.zeros((*shape[:2], directions.shape[2]), dtype=d.dtype)
            winner = np.full(best.shape, np.iinfo(np.int32).max, dtype=np.int32)
            best, winner = _winner(batch_coef, batch_mask, rank[safe], directions[None, :, tile], best, winner)
            overflow = buckets.overflow[..., tile] > 0
            if np.any(overflow):
                replay_best = best[overflow]
                replay_winner = winner[overflow]
                replay_dirs = np.broadcast_to(directions[None, :, tile], (*shape[:2], *directions.shape[2:]))
                for start in range(0, len(primitive_geom), BIN_CAPACITY):
                    stop = min(start + BIN_CAPACITY, len(primitive_geom))
                    replay_best, replay_winner = _winner(
                        coef[overflow, start:stop], mask[overflow, start:stop],
                        rank[start:stop], replay_dirs[overflow], replay_best, replay_winner)
                best[overflow], winner[overflow] = replay_best, replay_winner
            hit = best > 0
            safe_winner = order[np.where(hit, winner, 0)]
            pixel_normal = normals[np.arange(d.nenv)[:, None, None], safe_winner]
            pixel_geom = primitive_geom[safe_winner]
            pixel_depth = np.full(best.shape, -1, dtype=d.dtype)
            np.divide(1, best, out=pixel_depth, where=hit)
            if curved:
                world = np.einsum('ecij,cpj->ecpi', d.cam_xmat, directions[:, tile])
                for kind, group in curved:
                    pixel_depth, pixel_geom, pixel_normal = _curved(
                        m, d, kind, group, world, pixel_depth, pixel_geom, pixel_normal)
                hit = pixel_depth >= 0
            shade = .3 + .7 * np.maximum(0, np.sum(pixel_normal * light[..., None, :], axis=-1))
            valid = tiles.valid[tile]
            indices = tiles.indices[tile, valid]
            depth[..., indices] = pixel_depth[..., valid]
            geomid[..., indices] = np.where(hit, pixel_geom, -1)[..., valid]
            normal[..., indices, :] = np.where(hit[..., None], pixel_normal, 0)[..., valid, :]
            pixel_rgb = m.geom_rgba[pixel_geom, :3] * shade[..., None]
            rgb[..., indices, :] = np.where(hit[..., None], pixel_rgb, 0)[..., valid, :]
    image = (*shape[:2], height, width)
    return result.replace(raster_depth=depth.reshape(image), raster_geomid=geomid.reshape(image),
                          raster_normal=normal.reshape(*image, 3), raster_rgb=rgb.reshape(*image, 3))
