"""Binds the bodies of the sleep advance to sleep_mass_change and writes the edited bodies back.

The operator runs on the Sim's device: on ``"cpu"`` its NumPy reference, on ``"simulator"`` its kernel
(``ops.run``: its ``bind``, then ``build``, then the launch).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.solver.sleep.sleep_mass_change.reference import MassChangeResult


def _quaternion(matrix):
    """Unit wxyz quaternions of proper rotation matrices ``(..., 3, 3)``."""
    m = matrix
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    diagonal = np.stack((trace, m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]), axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        w = np.sqrt(np.maximum(1 + trace, 0)) / 2
        x = np.sqrt(np.maximum(1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], 0)) / 2
        y = np.sqrt(np.maximum(1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], 0)) / 2
        z = np.sqrt(np.maximum(1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2], 0)) / 2
        candidates = np.stack((
            np.stack((w, (m[..., 2, 1] - m[..., 1, 2]) / (4 * w), (m[..., 0, 2] - m[..., 2, 0]) / (4 * w),
                      (m[..., 1, 0] - m[..., 0, 1]) / (4 * w)), axis=-1),
            np.stack(((m[..., 2, 1] - m[..., 1, 2]) / (4 * x), x, (m[..., 0, 1] + m[..., 1, 0]) / (4 * x),
                      (m[..., 0, 2] + m[..., 2, 0]) / (4 * x)), axis=-1),
            np.stack(((m[..., 0, 2] - m[..., 2, 0]) / (4 * y), (m[..., 0, 1] + m[..., 1, 0]) / (4 * y), y,
                      (m[..., 1, 2] + m[..., 2, 1]) / (4 * y)), axis=-1),
            np.stack(((m[..., 1, 0] - m[..., 0, 1]) / (4 * z), (m[..., 0, 2] + m[..., 2, 0]) / (4 * z),
                      (m[..., 1, 2] + m[..., 2, 1]) / (4 * z), z), axis=-1),
        ), axis=-2)
    pick = np.argmax(diagonal, axis=-1)[..., None, None]
    return _math.normalize(np.take_along_axis(candidates, pick, axis=-2)[..., 0, :])


def _principal(xquat, inv_inertia):
    """Principal moments (ascending) and principal axes in the body frame of world inverse inertias."""
    rotation = _math.quat_to_mat(xquat)
    local = rotation.swapaxes(-1, -2) @ inv_inertia @ rotation
    values, axes = np.linalg.eigh((local + local.swapaxes(-1, -2)) / 2)
    values, axes = values[..., ::-1], axes[..., ::-1].copy()
    axes[..., :, 2] *= np.where(np.linalg.det(axes) < 0, -1, 1).astype(axes.dtype)[..., None]
    moments = np.divide(1, values, out=np.zeros_like(values), where=values > 0)
    return moments, _quaternion(axes)


def run(sim, body_island, fixed, quiet_time, sleeping, xpos, xquat, qvel, inv_mass, inv_inertia, *,
        selected, new_mass=None, new_ipos=None, new_inertia=None, preserve_momentum=True):
    """Edit the mass properties of the selected sleep bodies, wake their islands, write the bodies back.

    The sleep advance keeps world centre-of-mass positions, world twists (linear then angular),
    inverse masses and world inverse inertias. The operator's body frame is the current centre of mass
    with the current principal axes: ``new_ipos`` (default zero) moves the centre of mass in body axes,
    ``new_inertia`` (default unchanged) gives the three principal moments in the order the result's
    ``body_inertia`` reports them (ascending for the current inertia), ``new_mass`` defaults to the
    current mass. ``selected`` is ``(nenv, nbody)``; ``preserve_momentum`` is a bool or such a mask.
    Bodies with zero inverse mass are left as they are. Writes ``inv_mass``, ``inv_inertia``, ``xpos``,
    ``qvel``, ``quiet_time`` and ``sleeping`` of the whole batch and returns the operator's
    ``MassChangeResult``.
    """
    shape = body_island.shape
    mass = np.divide(1, inv_mass, out=np.zeros_like(inv_mass), where=inv_mass > 0)
    moments, axes = _principal(xquat, inv_inertia)
    ipos = np.zeros_like(xpos)
    new_mass = mass.copy() if new_mass is None else np.broadcast_to(np.asarray(new_mass, mass.dtype), shape).copy()
    new_ipos = ipos.copy() if new_ipos is None else np.broadcast_to(np.asarray(new_ipos, xpos.dtype), xpos.shape).copy()
    new_inertia = moments.copy() if new_inertia is None else np.broadcast_to(
        np.asarray(new_inertia, xpos.dtype), xpos.shape).copy()
    selected = np.broadcast_to(np.asarray(selected, bool), shape).copy()
    preserve = np.broadcast_to(np.asarray(preserve_momentum, bool), shape).copy()
    result = ops.run(
        'sleep_mass_change', body_island, ~fixed, quiet_time, sleeping, xpos, xquat, qvel[..., :3].copy(),
        qvel[..., 3:].copy(), mass, ipos, moments, selected=selected, new_mass=new_mass, new_ipos=new_ipos,
        new_inertia=new_inertia, preserve_momentum=preserve, body_iquat=axes, device=sim._device)
    if isinstance(result, dict):          # the kernel's outputs by port
        result = MassChangeResult(**{name: result[name] for name in MassChangeResult._fields})
    changed = result.changed
    edited_inertia = inv_inertia.copy()
    if changed.any():
        edited_inertia[changed] = np.linalg.inv(result.inertia[changed])
    sim.solver('solver').write(
        inv_mass=np.where(changed, np.divide(1, result.body_mass, out=np.zeros_like(mass),
                                             where=result.body_mass > 0), inv_mass),
        inv_inertia=edited_inertia, xpos=result.xpos,
        qvel=np.concatenate((result.velocity, result.omega), axis=-1),
        quiet_time=result.quiet_time, sleeping=result.asleep)
    return result
