"""Binds the simulation's cameras to render_basis_exchange: an external-renderer frame in another unit and axis basis."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import external_camera_packet as camera_packet


def run(cam_xpos, cam_xmat, cam_fovy, cam_resolution, cam_projection, device, *, instances, linear_velocity,
        angular_velocity, basis, length_scale, view=None, camera_id=None, camera_active=None, near=None,
        far=None, cam_intrinsic=None, cam_sensorsize=None):
    """``render_basis_exchange`` of a ``render_instances`` result and the simulation's cameras.

    ``view`` defaults to the cameras' world-to-camera matrices from ``external_camera_packet`` (with ``near``
    and ``far``), ``camera_active`` then to that packet's ``valid``; ``camera_id`` defaults to the camera
    index. Velocities are the instances' world velocities ``(nenv, ninstance, 3)``. Returns the operator's
    ``RenderBasisExchange``.
    """
    dtype = instances.world.dtype
    if view is None:
        if near is None or far is None:
            raise ValueError('render_basis_exchange: give view, or near and far for the simulation cameras')
        packet = camera_packet.run(cam_xpos, cam_xmat, cam_fovy, cam_resolution, cam_projection, device,
                                   near=near, far=far, cam_intrinsic=cam_intrinsic, cam_sensorsize=cam_sensorsize)
        view = packet.view
        if camera_active is None:
            camera_active = packet.valid
    view = np.asarray(view, dtype)
    if camera_id is None:
        camera_id = np.broadcast_to(np.arange(view.shape[1], dtype=np.int64), view.shape[:2])
    return ops.run('render_basis_exchange', instances, view, camera_id, np.asarray(linear_velocity, dtype),
                   np.asarray(angular_velocity, dtype), basis, length_scale,
                   True if camera_active is None else camera_active, device=device)
