"""Binds the published raster depth to render_occlusion_hierarchy: occlusion culling of external-renderer instances."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring.render_visibility import world_to_clip


def run(raster_depth, raster_geomid, cam_xpos, cam_xmat, cam_fovy, cam_resolution, cam_projection, device, *,
        world_aabb, visible, instance_id, near=None, far=None, clip=None, cam_intrinsic=None, cam_sensorsize=None):
    """``render_occlusion_hierarchy`` of ``render_visibility`` survivors against the published depth images.

    ``world_aabb``, ``visible`` and ``instance_id`` are a ``render_visibility`` result's bounds, mask and the
    original instance ids. The depth is the published ``raster_depth`` (axial, as the operator takes it); a
    pixel is valid where ``raster_geomid`` names a geom. ``clip`` is the ``world_to_clip`` the visibility
    used; without it the simulation's cameras give it from ``near`` and ``far``. The render topic must publish
    the images (``Options(lighting=True)``, or texture with them). On a device the outputs are returned as the
    reference's ``RenderOcclusion``.
    """
    bounds = np.asarray(world_aabb)
    if clip is None:
        if near is None or far is None:
            raise ValueError('render_occlusion_hierarchy: give clip, or near and far for the simulation cameras')
        clip = world_to_clip(cam_xpos, cam_xmat, cam_fovy, cam_resolution, cam_projection, device, near, far,
                             cam_intrinsic, cam_sensorsize)
    result = ops.run('render_occlusion_hierarchy', bounds, visible, instance_id, np.asarray(clip, bounds.dtype),
                     np.asarray(raster_depth, bounds.dtype), raster_geomid >= 0, device=device)
    if device == 'reference':
        return result
    record = ops.reference('render_occlusion_hierarchy', 'RenderOcclusion')
    return record(**{name: result[name] for name in record._fields})
