"""Binds the simulation's cameras to render_instance_lod: screen-size detail levels of external-renderer instances."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring.render_visibility import world_to_clip


def run(cam_xpos, cam_xmat, cam_fovy, cam_resolution, cam_projection, device, *, world_aabb, visible,
        instance_id, thresholds, hysteresis=0., previous=None, reset=False, near=None, far=None, clip=None,
        cam_intrinsic=None, cam_sensorsize=None):
    """``render_instance_lod`` of ``render_visibility`` survivors for every camera of every environment.

    ``world_aabb``, ``visible`` and ``instance_id`` are a ``render_visibility`` result's bounds, mask and the
    original instance ids. Camera ids are the model's camera indices and the resolution is ``cam_resolution``.
    ``clip`` is the ``world_to_clip`` the visibility used; without it the simulation's cameras give it from
    ``near`` and ``far``. ``previous`` is the ``history`` of the last call. Returns the operator's
    ``RenderInstanceLod``.
    """
    bounds = np.asarray(world_aabb)
    if clip is None:
        if near is None or far is None:
            raise ValueError('render_instance_lod: give clip, or near and far for the simulation cameras')
        clip = world_to_clip(cam_xpos, cam_xmat, cam_fovy, cam_resolution, cam_projection, device, near, far,
                             cam_intrinsic, cam_sensorsize)
    views = cam_xpos.shape[:2]
    cameras = np.broadcast_to(np.arange(views[1], dtype=np.int32), views)
    resolution = np.broadcast_to(np.asarray(cam_resolution, bounds.dtype), (*views, 2))
    return ops.run('render_instance_lod', bounds, visible, instance_id, np.asarray(clip, bounds.dtype), cameras,
                   resolution, thresholds, hysteresis, previous, reset, device=device)
