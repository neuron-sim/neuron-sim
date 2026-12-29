"""Binds two timed reads of the camera and body poses to rolling_shutter_view: markers seen at chosen exposure rows."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring.depth_point_view import camera_intrinsics, image_size
from neuron_sim.sensors.wiring.rolling_camera_projection import frame_poses


def run(cam_xpos, cam_xmat, xpos, xquat, time, cam_fovy, cam_resolution, cam_projection, device, *, start, bodies,
        local_points, rows, exposure_start, line_delay, exposure=0., direction=1, near=0., intrinsics=None,
        height=None, sim=None, cam_intrinsic=None, cam_sensorsize=None):
    """Observe ``local_points`` fixed on ``bodies`` from every camera at image ``rows``, on the simulation clock.

    The two frames are ``start`` (``sim.read('cam_xpos', 'cam_xmat', 'xpos', 'xquat', 'time')`` taken
    before the steps) and the current poses and ``time``; the shutter settings (``exposure_start``,
    ``line_delay``, ``exposure``) are times on the same clock. ``intrinsics`` and ``height`` default to
    the model's cameras. Returns ``RollingShutterView``; nothing is written.
    """
    if 'time' not in start:
        raise ValueError("start lacks time; pass sim.read('cam_xpos', 'cam_xmat', 'xpos', 'xquat', 'time')")
    current = dict(cam_xpos=cam_xpos, cam_xmat=cam_xmat, xpos=xpos, xquat=xquat)
    cameras, objects = frame_poses(start, current, bodies, None if sim is None else sim._model)
    dtype = xpos.dtype
    if intrinsics is None:
        lens, _, size = camera_intrinsics(cam_fovy, cam_resolution, cam_projection, dtype, cam_intrinsic,
                                          cam_sensorsize)
    else:
        lens, size = np.asarray(intrinsics, dtype), image_size(cam_resolution)[1]
    size = size if height is None else int(height)
    frame_times = np.stack((np.asarray(start['time'], dtype), time), axis=-1)
    return ops.run('rolling_shutter_view', cameras, objects, np.asarray(local_points, dtype), lens, frame_times, size,
                   np.asarray(rows), exposure_start=exposure_start, line_delay=line_delay, exposure=exposure,
                   direction=direction, near=near, device=device)
