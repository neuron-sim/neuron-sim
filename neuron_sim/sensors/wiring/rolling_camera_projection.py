"""Binds two reads of the camera and body poses to rolling_camera_projection: points imaged row by row over a frame."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames
from neuron_sim.sensors.wiring.depth_point_view import camera_intrinsics, image_size

POSES = ('cam_xpos', 'cam_xmat', 'xpos', 'xquat')


def matrix_quat(matrix):
    """Unit wxyz quaternions ``(..., 4)``, scalar part nonnegative, of rotation matrices ``(..., 3, 3)``."""
    m = np.asarray(matrix)
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    candidates = np.stack((
        np.stack((1 + trace, m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0],
                  m[..., 1, 0] - m[..., 0, 1]), -1),
        np.stack((m[..., 2, 1] - m[..., 1, 2], 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
                  m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0]), -1),
        np.stack((m[..., 0, 2] - m[..., 2, 0], m[..., 0, 1] + m[..., 1, 0],
                  1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], m[..., 1, 2] + m[..., 2, 1]), -1),
        np.stack((m[..., 1, 0] - m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1],
                  1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]), -1),
    ), axis=-2)
    largest = np.argmax(np.stack((trace, m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]), -1), axis=-1)
    quat = np.take_along_axis(candidates, largest[..., None, None], axis=-2)[..., 0, :]
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    return np.where(quat[..., :1] < 0, -quat, quat).astype(m.dtype)


def frame_poses(start, end, bodies, model=None):
    """Pose pairs of every camera ``(nenv, ncam, 2, 7)`` and of ``bodies`` ``(nenv, I, 2, 7)``, xyz then wxyz.

    ``start`` and ``end`` hold ``cam_xpos``, ``cam_xmat``, ``xpos`` and ``xquat`` as ``sim.read``
    returns them; camera orientations are the quaternions of ``cam_xmat``. ``bodies`` are ids, or names
    when ``model`` is given; an id outside ``[0, nbody)`` raises OutOfRangeError.
    """
    missing = [name for name in POSES if name not in start]
    if missing:
        raise ValueError(f'start lacks {", ".join(missing)}; pass sim.read{POSES} taken at the frame start')
    dtype = end['xpos'].dtype
    if np.ndim(bodies) != 1:
        raise ValueError('bodies is a vector of body IDs')
    ids = _frames.element_ids('body', bodies, np.shape(end['xpos'])[1], model)
    frames = [{name: np.asarray(read[name], dtype) for name in POSES} for read in (start, end)]
    cameras = np.stack([np.concatenate((frame['cam_xpos'], matrix_quat(frame['cam_xmat'])), axis=-1)
                        for frame in frames], axis=-2)
    objects = np.stack([np.concatenate((frame['xpos'][:, ids], frame['xquat'][:, ids]), axis=-1)
                        for frame in frames], axis=-2)
    return cameras, objects


def run(cam_xpos, cam_xmat, xpos, xquat, cam_fovy, cam_resolution, cam_projection, device, *, start, bodies,
        local_points, intrinsics=None, height=None, offset=0., span=1., direction=1, near=0., sim=None,
        cam_intrinsic=None, cam_sensorsize=None):
    """Project ``local_points`` fixed on ``bodies`` through every camera at each image row's sample time.

    The frame runs from ``start`` (``sim.read('cam_xpos', 'cam_xmat', 'xpos', 'xquat')`` taken before
    the steps) to the current poses; ``offset``, ``span`` and ``direction`` place the rows in it.
    ``intrinsics`` and ``height`` default to the model's cameras. Returns ``RollingProjection``;
    nothing is written.
    """
    current = dict(cam_xpos=cam_xpos, cam_xmat=cam_xmat, xpos=xpos, xquat=xquat)
    cameras, objects = frame_poses(start, current, bodies, None if sim is None else sim._model)
    dtype = xpos.dtype
    if intrinsics is None:
        lens, _, rows = camera_intrinsics(cam_fovy, cam_resolution, cam_projection, dtype, cam_intrinsic,
                                          cam_sensorsize)
    else:
        lens, rows = np.asarray(intrinsics, dtype), image_size(cam_resolution)[1]
    rows = rows if height is None else int(height)
    return ops.run('rolling_camera_projection', cameras, objects, np.asarray(local_points, dtype), lens, rows,
                   offset=offset, span=span, direction=direction, near=near, device=device)
