"""Brown-Conrady lens warp of the frame after the step: pinhole intrinsics of the raster's cameras."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import frame


def run(raster_rgb, raster_depth, raster_geomid, render_rgb, render_depth, render_geomid, stat, cam_fovy, device,
        coefficients, cam_intrinsic=None, cam_sensorsize=None):
    """Warp the frame with (k1, k2, p1, p2, k3) ``coefficients``: (5,), (C,5) or (E,C,5)."""
    rgb, depth, geomid = frame.base('camera_distortion', stat, (raster_rgb, raster_depth, raster_geomid),
                                    (render_rgb, render_depth, render_geomid))
    shape = depth.shape
    lens = frame.intrinsics(cam_fovy, *shape[2:], rgb.dtype, cam_intrinsic, cam_sensorsize)
    coefficients = np.asarray(coefficients, rgb.dtype)
    if coefficients.shape == (5,):
        coefficients = np.broadcast_to(coefficients, (shape[1], 5))
    result = ops.run('camera_distortion', rgb, depth, geomid, geomid >= 0, lens, coefficients, device=device)
    return {'rgb': result.rgb.astype(rgb.dtype, copy=False), 'depth': result.depth.astype(rgb.dtype, copy=False),
            'geomid': result.geomid.astype(np.int32, copy=False)}
