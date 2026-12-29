"""Homogeneous raster front end, not a pixel renderer or a complete segment.

References: homogeneous barycentric coordinates; layout_render / reference
camera_rays and MuJoCo Warp render.py cast_ray / _render_megakernel for camera
and axial-depth conventions. This implementation is independently written.
"""

from typing import NamedTuple

import numpy as np

from neuron_sim.runtime.flags import counter_index
from neuron_sim.runtime.layout_render import BIN_CAPACITY, FLAG_BITS
from neuron_sim.render.core.render_mesh import make_render_mesh


class CameraVertices(NamedTuple):
    tri_vert: np.ndarray
    plane_normal: np.ndarray
    plane_offset: np.ndarray


class BinResult(NamedTuple):
    indices: np.ndarray
    overflow: np.ndarray
    flags: np.ndarray


def transform(m, d):
    """Return camera-space triangles (E,C,T,vertex,xyz) and infinite planes.

    Precision follows Data. Original mesh order and camera Z are unchanged. Plane equation is
    normal dot camera_point = offset, with the geom's outward +Z normal.
    """
    mesh = make_render_mesh(m)
    world = np.einsum('etij,tvj->etvi', d.geom_xmat[:, mesh.tri_geom], mesh.tri_vert.astype(d.dtype, copy=False))
    world += d.geom_xpos[:, mesh.tri_geom, None, :]
    relative = world[:, None] - d.cam_xpos[:, :, None, None, :]
    vertices = np.einsum('ecji,ectvj->ectvi', d.cam_xmat, relative)
    normal = d.geom_xmat[:, mesh.plane_geom][..., 2]
    normal = np.einsum('ecji,epj->ecpi', d.cam_xmat, normal)
    position = d.geom_xpos[:, None, mesh.plane_geom] - d.cam_xpos[:, :, None]
    position = np.einsum('ecji,ecpj->ecpi', d.cam_xmat, position)
    return CameraVertices(vertices, normal, np.sum(normal * position, axis=-1))


def coefficients(verts):
    """Return (coef,mask): (...,T,4,3) and (...,T).

    Accept either transform's CameraVertices or a triangle ndarray. V has the
    three vertices as columns; rows 0:3 are V inverse, row 3 their sum (1/t).
    det(V) <= -tiny alone selects nondegenerate front faces, without near
    clipping; a subnormal det(V) or plane offset counts as degenerate.
    Infinite planes follow triangles, in RenderMesh.plane_geom order. Their
    three edges evaluate to 1 on (x,y,-1), and row 3 is normal / offset.

    In float32 each cross component rounds two products then subtracts.
    Sum the first-vertex/cofactor products left to right. Replace invalid
    denominators by one before a single Vector reciprocal (not LUT/Newton),
    multiply each cofactor by that rounded reciprocal, then sum the three
    rounded rows left to right. All operations round separately, no FMA.
    """
    triangles = verts.tri_vert if isinstance(verts, CameraVertices) else verts
    first, second, third = np.moveaxis(triangles, -2, 0)
    adjugate = np.stack((np.cross(second, third), np.cross(third, first),
                         np.cross(first, second)), axis=-2)
    products = first * adjugate[..., 0, :]
    narrow = triangles.dtype == np.float32
    determinant = (products[..., 0] + products[..., 1] + products[..., 2] if narrow
                   else np.sum(products, axis=-1))
    tiny = np.finfo(triangles.dtype).tiny
    mask = (determinant <= -tiny) & np.isfinite(determinant)
    coef = np.zeros((*triangles.shape[:-2], 4, 3), dtype=triangles.dtype)
    if narrow:
        inverse = np.reciprocal(np.where(mask, determinant, np.float32(1)))
        np.multiply(adjugate, inverse[..., None, None], out=coef[..., :3, :], where=mask[..., None, None])
        coef[..., 3, :] = coef[..., 0, :] + coef[..., 1, :] + coef[..., 2, :]
    else:
        np.divide(adjugate, determinant[..., None, None], out=coef[..., :3, :], where=mask[..., None, None])
        coef[..., 3, :] = np.sum(coef[..., :3, :], axis=-2)
    if isinstance(verts, CameraVertices):
        offset = verts.plane_offset
        plane_mask = (offset <= -tiny) & np.isfinite(offset)
        planes = np.zeros((*offset.shape, 4, 3), dtype=triangles.dtype)
        planes[..., :3, 2] = -1
        if narrow:
            inverse = np.reciprocal(np.where(plane_mask, offset, np.float32(1)))
            np.multiply(verts.plane_normal, inverse[..., None], out=planes[..., 3, :], where=plane_mask[..., None])
        else:
            np.divide(verts.plane_normal, offset[..., None], out=planes[..., 3, :], where=plane_mask[..., None])
        coef = np.concatenate((coef, planes), axis=-3)
        mask = np.concatenate((mask, plane_mask), axis=-1)
    return coef, mask


def _center_key(depth_row, origin, center):
    """Translate the affine depth row to tile corner 0. Each op rounds to f32.

    For ray (x,y,-1), local constant = (a*x0 + b*y0) - c. Evaluate
    (constant + a*(xc-x0)) + b*(yc-y0), without contracting products.
    """
    origin = origin.astype(np.float32, copy=False)
    center = center.astype(np.float32, copy=False)
    slope_x, slope_y, intercept = np.moveaxis(depth_row, -1, 0)
    origin_x, origin_y = origin[:, 0:1], origin[:, 1:2]
    local = (slope_x * origin_x + slope_y * origin_y) - intercept
    return (local + slope_x * (center[:, 0:1] - origin_x)) + slope_y * (center[:, 1:2] - origin_y)


def bin(coef, mask, tiles):
    """Conservatively bin all frames together; only tiles/slots have loops.

    ``mask`` selects the primitives to bin: the raster passes ``coefficients``' mask and
    ``static.drawn_primitives``, so curved geoms' tessellation neither takes slots nor overflows.

    Return int32 indices (E,C,ntile,BIN_CAPACITY), discarded candidate counts
    (E,C,ntile), and per-environment RASTER_OVERFLOW bits. Padding is -1.
    Keep largest centre inverse depths, ties by lowest primitive index; no
    sorting. A primitive whose centre key is not finite is not kept. Use record_overflow to merge diagnostics into immutable Data.
    """
    nenv, ncam, ntri = mask.shape
    ntile = tiles.centers.shape[1]
    indices = np.full((nenv, ncam, ntile, BIN_CAPACITY), -1, dtype=np.int32)
    overflow = np.zeros((nenv, ncam, ntile), dtype=np.int32)
    for tile in range(ntile):
        values = np.einsum('ectij,ckj->ectik', coef, tiles.corners[:, tile])
        keep = mask & ~np.any(np.all(values[..., :3, :] < 0, axis=-1), axis=-1)
        keep &= ~np.all(values[..., 3, :] <= 0, axis=-1)
        if coef.dtype == np.float32:
            score = _center_key(coef[..., 3, :], tiles.corners[:, tile, 0], tiles.centers[:, tile])
        else:
            score = np.einsum('ectj,cj->ect', coef[..., 3, :], tiles.centers[:, tile])
        keep &= np.isfinite(score)
        overflow[..., tile] = np.maximum(np.sum(keep, axis=-1) - BIN_CAPACITY, 0)
        score = np.where(keep, score, -np.inf)
        for slot in range(min(BIN_CAPACITY, ntri)):
            nearest = np.argmax(score, axis=-1)
            active = np.any(keep, axis=-1)
            indices[..., tile, slot] = np.where(active, nearest, -1)
            np.put_along_axis(score, nearest[..., None], -np.inf, axis=-1)
            np.put_along_axis(keep, nearest[..., None], False, axis=-1)
    flags = np.any(overflow > 0, axis=(1, 2)).astype(np.int32) << FLAG_BITS['RASTER_OVERFLOW']
    return BinResult(indices, overflow, flags)


def record_overflow(d, result):
    """Accumulate dropped entries over cameras/tiles, preserving existing bits."""
    counts = d.overflow_count.copy()
    counts[:, counter_index('raster_overflow')] += np.sum(result.overflow, axis=(1, 2), dtype=counts.dtype)
    return d.replace(flags=d.flags | result.flags, overflow_count=counts)
