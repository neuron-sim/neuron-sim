"""Screen-space ambient occlusion of the published frame after the step."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.core.raster_setup.static import require_square


def run(raster_depth, raster_normal, cam_fovy, cam_xmat, device, radius, bias, cam_intrinsic=None,
        cam_sensorsize=None):
    """Filtered occluded fraction per pixel (E,C,H,W) of the published depth and world normals.

    The view positions are rebuilt from ``cam_fovy``: a calibrated camera with two focal lengths or an
    off-centre principal point is refused (``UnsupportedModelError``).
    """
    if cam_intrinsic is not None and cam_sensorsize is not None:
        height, width = raster_depth.shape[-2:]
        resolution = np.broadcast_to(np.asarray((width, height)), (len(np.asarray(cam_fovy).reshape(-1)), 2))
        require_square('screen_occlusion', cam_fovy, resolution, cam_intrinsic, cam_sensorsize)
    result = ops.run('screen_occlusion', raster_depth, raster_normal, cam_fovy, cam_xmat, radius=radius, bias=bias,
                     device=device)
    return result.filtered.astype(raster_depth.dtype, copy=False)
