"""Temporal resolve of the frame after the step.

The resolved previous frame is reprojected by the motion of the surface under each pixel: every hit pixel
is packed as one ``render_motion`` instance (the pixel index is its identity) that carries the pose of its
geom in this frame and in the previous one, and its surface point in that geom's frame. The cameras of
both frames come from ``external_camera_packet``. ``temporal_resolve`` then blends the accepted history.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.export.render_motion.reference import MotionFrame
from neuron_sim.render.texture.temporal_resolve.reference import TemporalFrame
from neuron_sim.render.wiring import frame

NEAR, FAR = 1e-6, 1e6   # clip distances of the motion cameras, in units of the model extent


def _clip(cam_xpos, cam_xmat, model, shape, extent, device):
    height, width = shape[2:]
    dtype = cam_xpos.dtype
    lens = np.broadcast_to(frame.intrinsics(model.cam_fovy, height, width, dtype, model.cam_intrinsic,
                                            model.cam_sensorsize), (*shape[:2], 4))
    viewport = np.broadcast_to(np.array((0, 0, width, height), dtype), (*shape[:2], 4))
    packet = ops.run('external_camera_packet', cam_xpos, cam_xmat, lens, viewport, dtype.type(NEAR * extent),
                     dtype.type(FAR * extent), device=device)
    return packet.view_projection


def _transform(xpos, xmat, env, geom):
    return np.concatenate((xmat[env, geom], xpos[env, geom][..., None]), axis=-1)


def motion(model, depth, geomid, reset, current_poses, previous_poses, extent, device):
    """Per-pixel ``(displacement, motion_valid)`` (E,C,H,W,2), (E,C,H,W) between the two poses of each surface.

    ``current_poses`` and ``previous_poses`` are ``(geom_xpos, geom_xmat, cam_xpos, cam_xmat)``.
    """
    shape = depth.shape
    nenv, ncam, height, width = shape
    dtype = depth.dtype
    geom_xpos, geom_xmat, cam_xpos, cam_xmat = current_poses
    lit = frame.surface(model, depth, geomid, cam_xpos, cam_xmat)
    hit = lit.valid.reshape(nenv, ncam, height * width)
    order = np.argsort(~hit, axis=-1, kind='stable').astype(np.int32)
    count = hit.sum(axis=-1).astype(np.int32)
    env = np.arange(nenv)[:, None, None]
    geom = np.maximum(np.take_along_axis(geomid.reshape(hit.shape), order, axis=-1), 0)
    point = np.take_along_axis(lit.position.reshape(*hit.shape, 3), order[..., None], axis=-2)
    local = np.einsum('ecikj,ecik->ecij', geom_xmat[env, geom], point - geom_xpos[env, geom])
    camera_id = np.broadcast_to(np.arange(ncam, dtype=np.int32), (nenv, ncam))
    current = MotionFrame(order, _transform(geom_xpos, geom_xmat, env, geom), count,
                          _clip(cam_xpos, cam_xmat, model, shape, extent, device), camera_id)
    old_xpos, old_xmat, old_cam_xpos, old_cam_xmat = previous_poses
    previous = MotionFrame(order, _transform(old_xpos, old_xmat, env, geom), count,
                           _clip(old_cam_xpos, old_cam_xmat, model, shape, extent, device), camera_id)
    result = ops.run('render_motion', current, previous, local[..., None, :], reset=reset, device=device)
    displacement = np.zeros((*hit.shape, 2), dtype)
    valid = np.zeros(hit.shape, bool)
    slot_env, slot_cam, slot = np.nonzero(np.arange(hit.shape[-1]) < count[..., None])
    pixel = order[slot_env, slot_cam, slot]
    displacement[slot_env, slot_cam, pixel] = result.displacement[slot_env, slot_cam, slot, 0]
    valid[slot_env, slot_cam, pixel] = result.history_valid[slot_env, slot_cam, slot, 0]
    return displacement.reshape(*shape, 2), valid.reshape(shape)


def run(raster_rgb, raster_depth, raster_geomid, render_rgb, render_depth, render_geomid, history_rgb,
        history_depth, history_geomid, history_time, previous_geom_xpos, previous_geom_xmat, previous_cam_xpos,
        previous_cam_xmat, geom_xpos, geom_xmat, cam_xpos, cam_xmat, time, stat, sim, device, depth_tolerance,
        history_weight):
    """Resolve the frame against the history; the resolved frame becomes the frame and the next history."""
    rgb, depth, geomid = frame.base('temporal_resolve', stat, (raster_rgb, raster_depth, raster_geomid),
                                    (render_rgb, render_depth, render_geomid))
    reset = frame.times(time, history_time)
    displacement, motion_valid = motion(
        sim._model, depth, geomid, reset, (geom_xpos, geom_xmat, cam_xpos, cam_xmat),
        (previous_geom_xpos, previous_geom_xmat, previous_cam_xpos, previous_cam_xmat), stat['extent'], device)
    camera_id = np.broadcast_to(np.arange(depth.shape[1], dtype=np.int32), depth.shape[:2])
    current = TemporalFrame(rgb, depth, geomid, geomid >= 0, camera_id)
    previous = TemporalFrame(history_rgb, history_depth, history_geomid.astype(np.int32, copy=False),
                             history_geomid >= 0, camera_id)
    result = ops.run('temporal_resolve', current, previous, displacement, motion_valid, reset,
                     depth_tolerance=depth_tolerance, history_weight=history_weight, device=device)
    resolved = result.history
    rgb, depth = resolved.rgb.astype(rgb.dtype, copy=False), resolved.depth.astype(rgb.dtype, copy=False)
    geomid = resolved.instance_id.astype(np.int32, copy=False)
    return {'rgb': rgb, 'depth': depth, 'geomid': geomid, 'history_rgb': rgb, 'history_depth': depth,
            'history_geomid': geomid, 'history_time': time, 'previous_geom_xpos': geom_xpos,
            'previous_geom_xmat': geom_xmat, 'previous_cam_xpos': cam_xpos, 'previous_cam_xmat': cam_xmat}
