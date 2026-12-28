"""sleep_moving_frame before each step: sleeping bodies carried by the support they rest on.

Needs ``Sleep(supports=...)``, the support of each sleep body (an index into the advance's
``support_xpos`` / ``support_xquat`` inputs, which hold each support's previous and current pose; -1:
none). Before the step, sleep_moving_frame rebuilds the sleeping bodies of every island from their
support's current pose and their pose and twist kept in the support's axes, and wakes an island
whose support is missing, switched or not shared, whose relative motion or support acceleration
exceeds the limits, or whose bodies carry a wrench. A body's pose in its support's axes is taken when
it is first seen asleep, against its support's previous pose (the pose of the frame it fell asleep
in), with zero relative twist. The support twist of the previous interval, which the acceleration test
needs, is the operator's own rebuild of a resting body at each support origin, kept from the last
call. Extra state: ``sleep_frame_support`` (writable), ``sleep_frame_previous``, ``sleep_frame_pose``
(position, wxyz), ``sleep_frame_twist`` (writable), ``sleep_frame_captured``, ``sleep_frame_support_twist``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.runtime.layout import FieldSpec


def fields(nbody, nsupport):
    """The extra state of ``nbody`` sleep bodies on ``nsupport`` supports."""
    return (FieldSpec('sleep_frame_support', (nbody,), 'int', 'sleep_step', 'sleep_frame_support', zero=-1),
            FieldSpec('sleep_frame_previous', (nbody,), 'int', 'sleep_step', 'sleep_frame_previous', zero=-1),
            FieldSpec('sleep_frame_pose', (nbody, 7), 'real', 'sleep_step', 'sleep_frame_pose'),
            FieldSpec('sleep_frame_twist', (nbody, 6), 'real', 'sleep_step', 'sleep_frame_twist'),
            FieldSpec('sleep_frame_captured', (nbody,), 'bool', 'sleep_step', 'sleep_frame_captured'),
            FieldSpec('sleep_frame_support_twist', (nsupport, 6), 'real', 'sleep_step', 'sleep_frame_support_twist'))


def entry(xpos, xquat, qvel, qacc_warmstart, sleeping, body_island, support_xpos, support_xquat, xfrc_applied,
          wake_request, support, previous, pose, twist, captured, support_twist, opt, device, *, linear_limit,
          angular_limit, acceleration_limit, angular_acceleration_limit):
    """Before-step glue: the rebuilt sleep bodies, wake requests and the kept frames.

    The operator runs on the Sim's ``device``: its NumPy reference on ``"cpu"``, its kernel on
    ``"simulator"``. ``SleepState`` is the field container both take (the same fields in the kernel role).
    """
    nenv, nbody = sleeping.shape
    nsupport = support_xpos.shape[1]
    dtype = xpos.dtype
    env = np.arange(nenv)[:, None]
    held = (support >= 0) & (support < nsupport)
    reference = np.where(held, support, 0)
    new = sleeping & ~captured & held
    origin, turn = support_xpos[env, reference, 0], support_xquat[env, reference, 0]
    inverse = _math.quat_inv(turn)
    pose = pose.copy()
    twist = twist.copy()
    pose[new, :3] = _math.rotate(xpos - origin, inverse)[new]
    pose[new, 3:] = _math.quat_mul(inverse, xquat)[new]
    twist[new] = 0

    probes = np.arange(nsupport, dtype=support.dtype)
    ids = np.concatenate((support, np.broadcast_to(probes, (nenv, nsupport))), axis=1)
    before = np.concatenate((previous, np.broadcast_to(probes, (nenv, nsupport))), axis=1)
    labels = np.concatenate((body_island, np.broadcast_to(nbody + probes, (nenv, nsupport))), axis=1)
    total = nbody + nsupport
    members = labels[:, None, :] == np.arange(total)[None, :, None]

    def extend(value, fill=0):
        extra = np.full((nenv, nsupport, *value.shape[2:]), fill, value.dtype)
        return np.concatenate((value, extra), axis=1)

    unit = np.zeros(4, dtype)
    unit[0] = 1
    state = ops.reference('sleep_commit', 'SleepState')(
        extend(xpos), np.concatenate((xquat, np.broadcast_to(unit, (nenv, nsupport, 4))), axis=1), extend(qvel),
        extend(qacc_warmstart), extend(sleeping, True))
    local_quat = np.concatenate((pose[..., 3:], np.broadcast_to(unit, (nenv, nsupport, 4))), axis=1)
    result = ops.run(
        'sleep_moving_frame', state, members, np.ones((nenv, total), bool), before, ids, support_xpos, support_xquat, support_twist,
        extend(pose[..., :3]), local_quat, extend(twist), extend(xfrc_applied), dtype.type(opt.timestep),
        linear_limit=linear_limit, angular_limit=angular_limit, acceleration_limit=acceleration_limit,
        angular_acceleration_limit=angular_acceleration_limit, device=device)
    body = np.s_[:, :nbody]
    kept = result.state
    return dict(xpos=kept.xpos[body], xquat=kept.xquat[body], qvel=kept.qvel[body],
                qacc_warmstart=kept.qacc_warmstart[body], sleeping=kept.sleeping[body],
                wake_request=wake_request | result.wake[body], previous=support.copy(), pose=pose, twist=twist,
                captured=kept.sleeping[body] & (captured | new), support_twist=kept.qvel[:, nbody:])
