"""Screen-space ambient occlusion of the published frame after the step."""

import numpy as np

from neuron_sim import ops


def run(raster_depth, raster_normal, cam_fovy, cam_xmat, device, radius, bias, cam_intrinsic=None,
        cam_sensorsize=None):
    """Filtered occluded fraction per pixel (E,C,H,W) of the published depth and world normals.

    The view positions are rebuilt with the raster's camera: square pixels from ``cam_fovy`` and the image centre,
    or for a calibrated camera (``cam_sensorsize``) its two focal lengths and principal point
    (``layout_render.pinhole``).
    """
    lens = None
    if cam_intrinsic is not None and cam_sensorsize is not None:
        from neuron_sim.runtime.layout_render import calibrated, pinhole

        sensor = calibrated(cam_sensorsize)
        if sensor.any():
            height, width = raster_depth.shape[-2:]
            resolution = np.broadcast_to(np.asarray((width, height)), (len(sensor), 2))
            table = pinhole(cam_fovy, resolution, cam_intrinsic, cam_sensorsize)
            lens = tuple(tuple(map(float, row)) if flag else None for row, flag in zip(table, sensor, strict=True))
    extra = {} if lens is None else {'lens': lens}
    result = ops.run('screen_occlusion', raster_depth, raster_normal, cam_fovy, cam_xmat, radius=radius, bias=bias,
                     device=device, **extra)
    return result.filtered.astype(raster_depth.dtype, copy=False)
