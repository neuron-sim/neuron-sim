"""Joint camlight, raster and world-space hard-shadow reference."""

import numpy as np

from neuron_sim.render.core.raster.static import pixels
from neuron_sim.render.lighting.render_shadow_step.static import BINDING as BINDING
from neuron_sim.render.lighting.render_shadow_step.static import DIRECTIONAL, ShadowFrame, light_ids
from neuron_sim.rigid.core.camlight import reference as camlight
from neuron_sim.render.core.raster import reference as raster
from neuron_sim.render.lighting.shadow_visibility.reference import shadow_visibility


def run(m, d, *, light_id=None):
    """Start from current body, subtree COM and geom transforms, never old images.

    Pixel centres run right and down from top left; camera rays (x,y,-1)
    are NOT normalized. cam_xmat maps camera columns to world. Directional
    light_xdir is propagation, negated by shadow_visibility. Spot and point
    queries end at light_xpos; cone, attenuation and shading are separate.
    """
    m = m.cast(d.dtype)
    ids = light_ids(m, light_id)
    frame = raster.run(m, camlight.run(m, d))
    depth, owner = frame.raster_depth, frame.raster_geomid
    valid = (owner >= 0) & (owner < m.ngeom) & np.isfinite(depth) & (depth > 0)
    position = np.zeros((*depth.shape, 3), dtype=d.dtype)
    shape = (*depth.shape, len(ids))
    visibility = np.zeros(shape, dtype=bool)
    distance = np.full(shape, -1, dtype=d.dtype)
    blocker = np.full(shape, -1, dtype=np.int32)
    tiles, directions = pixels(m)
    pieces = []
    for tile, lanes in enumerate(tiles.valid):
        row, col = np.divmod(tiles.indices[tile, lanes], depth.shape[-1])
        index = (slice(None), slice(None), row, col)
        world = np.einsum('ecij,cpj->ecpi', frame.cam_xmat, directions[:, tile, lanes])
        points = frame.cam_xpos[:, :, None] + world * depth[index][..., None]
        mask = valid[index]
        position[index] = np.where(mask[..., None], points, 0)
        pieces.append((index, mask.shape, points.reshape(d.nenv, -1, 3), owner[index].reshape(d.nenv, -1),
                       mask.reshape(d.nenv, -1)))
    if not pieces:
        return ShadowFrame(frame, ids, position, valid, visibility, distance, blocker)
    # every tile's samples in one query per light: each sample is traced on its own
    points, owners, masks = (np.concatenate([piece[2 + part] for piece in pieces], axis=1) for part in range(3))
    starts = np.cumsum([0, *(piece[3].shape[1] for piece in pieces)])
    for slot, light in enumerate(ids):
        if not m.light_active[light]:
            continue
        if not m.light_castshadow[light]:
            for index, *_ in pieces:
                visibility[(*index, slot)] = valid[index]
            continue
        directional = m.light_type[light] == DIRECTIONAL
        query = shadow_visibility(
            m, frame, points, owners, masks,
            light_xdir=frame.light_xdir[:, light] if directional else None,
            light_xpos=None if directional else frame.light_xpos[:, light],
        )
        for (index, tile, *_), start, stop in zip(pieces, starts[:-1], starts[1:], strict=True):
            output = (*index, slot)
            visibility[output] = query.visible[:, start:stop].reshape(tile)
            distance[output] = query.ray_dist[:, start:stop].reshape(tile)
            blocker[output] = query.ray_geomid[:, start:stop].reshape(tile)
    return ShadowFrame(frame, ids, position, valid, visibility, distance, blocker)
