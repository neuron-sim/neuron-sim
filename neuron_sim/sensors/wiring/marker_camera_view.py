"""Binds the current body and camera poses to marker_camera_view: body-fixed markers seen by the model's cameras."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring.depth_point_view import camera_intrinsics, image_size


def run(xpos, xmat, cam_xpos, cam_xmat, raster_depth, cam_fovy, cam_resolution, cam_projection, device, *,
        bodyid, camid, local_points, intrinsics=None, near=0., far=np.inf, occlusion=False, cam_intrinsic=None,
        cam_sensorsize=None):
    """Project markers ``local_points`` ``(M, 3)`` or ``(nenv, M, 3)`` on bodies ``bodyid`` into cameras ``camid``.

    Poses are the current ``xpos``, ``xmat``, ``cam_xpos`` and ``cam_xmat``. ``intrinsics`` and the
    image size default to the model's cameras (``depth_point_view.camera_intrinsics``). With
    ``occlusion=True`` the markers are tested against ``raster_depth``, the depth image the render
    topic published in the last step from the same poses. Returns ``MarkerCameraView``; nothing is
    written.
    """
    dtype = xpos.dtype
    if intrinsics is None:
        lens, width, height = camera_intrinsics(cam_fovy, cam_resolution, cam_projection, dtype, cam_intrinsic,
                                                cam_sensorsize)
    else:
        lens, (width, height) = np.asarray(intrinsics, dtype), image_size(cam_resolution)
    return ops.run('marker_camera_view', xpos, xmat, cam_xpos, cam_xmat, np.asarray(bodyid), np.asarray(camid),
                   np.asarray(local_points, dtype), lens, width, height, near=near, far=far,
                   raster_depth=raster_depth if occlusion else None, device=device)
