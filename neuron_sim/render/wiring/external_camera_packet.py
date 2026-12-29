"""Binds the simulation's cameras to external_camera_packet: view and projection matrices for an external renderer."""

import numpy as np

from neuron_sim import ops


def camera_optics(cam_fovy, cam_resolution, cam_projection, dtype, cam_intrinsic=None, cam_sensorsize=None):
    """Per-camera intrinsics ``(fx, fy, cx, cy)``, viewport ``(0, 0, width, height)`` and orthographic flags.

    A perspective camera has the raster's pinhole (``layout_render.pinhole``): focal length
    ``height / (2 tan(fovy / 2))`` pixels with the principal point at the image centre, or, with
    ``cam_intrinsic`` and ``cam_sensorsize`` given, a calibrated camera's focal lengths and principal point.
    An orthographic camera has ``height / fovy`` pixels per world unit and the principal point at the image
    centre. The viewport is the whole raster image.
    """
    from neuron_sim.runtime.layout_render import pinhole

    fovy = np.asarray(cam_fovy, np.float64)
    width, height = np.asarray(cam_resolution, np.float64).T
    orthographic = np.asarray(cam_projection) != 0
    if cam_intrinsic is None or cam_sensorsize is None:
        cam_intrinsic, cam_sensorsize = np.zeros((len(fovy), 4)), np.zeros((len(fovy), 2))
    lens = pinhole(fovy, cam_resolution, cam_intrinsic, cam_sensorsize)
    focal = height / np.where(orthographic, fovy, 1)
    lens = np.where(orthographic[:, None], np.stack((focal, focal, width / 2, height / 2), axis=-1), lens)
    lens = lens.astype(dtype)
    viewport = np.stack((np.zeros_like(width), np.zeros_like(height), width, height), axis=-1).astype(dtype)
    return lens, viewport, orthographic


def run(cam_xpos, cam_xmat, cam_fovy, cam_resolution, cam_projection, device, *, near, far, intrinsics=None,
        viewport=None, orthographic=None, reverse_z=False, cam_intrinsic=None, cam_sensorsize=None):
    """``external_camera_packet`` of every camera of every environment at the current poses.

    ``intrinsics``, ``viewport`` and ``orthographic`` default to the model's cameras (``cam_fovy``,
    ``cam_resolution``, ``cam_projection``, ``cam_intrinsic``, ``cam_sensorsize``, see :func:`camera_optics`); ``near`` and ``far`` are the clip
    distances, broadcast to ``(nenv, ncam)``. Returns the operator's ``CameraPacket``.
    """
    dtype = cam_xpos.dtype
    shape = cam_xpos.shape[:2]
    lens, window, flags = camera_optics(cam_fovy, cam_resolution, cam_projection, dtype, cam_intrinsic,
                                        cam_sensorsize)
    if intrinsics is not None:
        lens = np.asarray(intrinsics, dtype)
    if viewport is not None:
        window = np.asarray(viewport, dtype)
    if orthographic is not None:
        flags = np.asarray(orthographic, bool)
    return ops.run('external_camera_packet', cam_xpos, cam_xmat, np.broadcast_to(lens, (*shape, 4)),
                   np.broadcast_to(window, (*shape, 4)), near, far, device=device,
                   orthographic=np.broadcast_to(flags, shape), reverse_z=np.asarray(reverse_z, bool))
