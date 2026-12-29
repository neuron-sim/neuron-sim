"""Binds the simulation's cameras to render_visibility: per-camera culling of external-renderer instances."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import external_camera_packet as camera_packet


def world_to_clip(cam_xpos, cam_xmat, cam_fovy, cam_resolution, cam_projection, device, near, far,
                  cam_intrinsic=None, cam_sensorsize=None):
    """Column-vector world-to-clip matrices ``(nenv, ncam, 4, 4)`` of the simulation's cameras."""
    return camera_packet.run(cam_xpos, cam_xmat, cam_fovy, cam_resolution, cam_projection, device,
                             near=near, far=far, cam_intrinsic=cam_intrinsic,
                             cam_sensorsize=cam_sensorsize).view_projection


def run(cam_xpos, cam_xmat, cam_fovy, cam_resolution, cam_projection, device, *, local_aabb, transform=None,
        instance_id=None, enabled=None, instances=None, instance_layer=1, camera_layer=1, near=None, far=None,
        clip=None, cam_intrinsic=None, cam_sensorsize=None):
    """``render_visibility`` of instance boxes against every camera of every environment.

    The instances are ``transform`` and ``instance_id`` as the operator takes them, or ``instances``, a
    ``render_instances`` result (its ``world``, ``instance_id`` and ``visible``; ``enabled`` then defaults to
    its ``visible``). ``clip`` is the operator's ``world_to_clip``; without it the simulation's cameras give
    it from ``near`` and ``far`` through ``external_camera_packet``. Layers default to one shared bit.
    Returns the operator's ``RenderVisibility``.
    """
    if instances is not None:
        transform = instances.world if transform is None else transform
        instance_id = instances.instance_id if instance_id is None else instance_id
        enabled = instances.visible if enabled is None else enabled
    if transform is None or instance_id is None:
        raise ValueError('render_visibility: give transform and instance_id, or instances')
    transform = np.asarray(transform)
    if clip is None:
        if near is None or far is None:
            raise ValueError('render_visibility: give clip, or near and far for the simulation cameras')
        clip = world_to_clip(cam_xpos, cam_xmat, cam_fovy, cam_resolution, cam_projection, device, near, far,
                             cam_intrinsic, cam_sensorsize)
    return ops.run('render_visibility', transform, np.asarray(local_aabb, transform.dtype),
                   np.asarray(clip, transform.dtype), instance_id, instance_layer, camera_layer,
                   True if enabled is None else enabled, device=device)
