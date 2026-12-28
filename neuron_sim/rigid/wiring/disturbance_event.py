"""``disturbance_event`` before every step: scheduled world wrenches added to ``xfrc_applied``."""

from functools import lru_cache

import numpy as np

from neuron_sim import ops
from neuron_sim.rigid.wiring.term_state import per_env, step_count

NAME = 'disturbance_event'
_INT32 = np.iinfo(np.int32)


@lru_cache(maxsize=32)
def _kernel(nbody, capacity):
    return ops.build(NAME, nbody, capacity)


def entry(*, step, xpos, xquat, xipos, xfrc_applied, user, load, device,
          start, stop, body_id, local_pos, force, torque):
    """Add the events live at this step to ``xfrc_applied``; return the total, the event mask and the history.

    ``step`` is the term's step counter ``disturbance_event_step`` (steps since attach or the last reset
    of the environment): it is the step index of this step, and the result holds it plus one. Event tables are
    ``(N, ...)`` (the same in every environment) or ``(nenv, N, ...)``. ``user`` and ``load`` are the
    term's history: the user's own load and the load the term added at the previous step. The operator runs
    on the simulation's ``device``: on ``"cpu"`` its NumPy reference, on ``"simulator"`` and ``"trainium"`` its
    kernel, built once per body count and event count and launched on its ports (``(user, load)`` as the
    previous history, every event of the table live, no reset).
    """
    nenv, dtype = xfrc_applied.shape[0], xfrc_applied.dtype
    index, step = step_count(step)
    tables = (per_env(start, nenv, 1), per_env(stop, nenv, 1), per_env(body_id, nenv, 1),
              per_env(local_pos, nenv, 2, dtype), per_env(force, nenv, 2, dtype), per_env(torque, nenv, 2, dtype))
    if device == 'reference':
        history = ops.reference(NAME, 'DisturbanceHistory')(user, load)
        total, active, history = ops.run(NAME, index, *tables, xpos, xquat, xipos, xfrc_applied, history,
                                         device=device)
        return {'xfrc_applied': total, 'active': active, 'user': history.user, 'load': history.disturbance,
                'step': step}
    total, active, user, load = _launch(index, *tables, xpos, xquat, xipos, xfrc_applied, user, load, device)
    return {'xfrc_applied': total, 'active': active, 'user': user, 'load': load, 'step': step}


def _launch(index, start, stop, body_id, local_pos, force, torque, xpos, xquat, xipos, xfrc_applied, user, load,
            device):
    """The kernel's ``(total, active, user, disturbance)`` for one step of the event tables."""
    nenv, nbody = xfrc_applied.shape[:2]
    nevent = body_id.shape[1]
    integers = (index, start, stop, body_id)
    if any(value.dtype.kind not in 'iu' for value in integers):
        raise ValueError(f'{NAME}: expected integer steps, intervals and body ids')
    if any(value.size and (value.min() < _INT32.min or value.max() > _INT32.max) for value in integers):
        raise ValueError(f'{NAME}: on the device steps, intervals and body ids are int32; a value is outside it')
    capacity = max(nevent, 1)

    def table(value, tail):
        padded = np.zeros((nenv, capacity, *tail), value.dtype)
        padded[:, :nevent] = value.reshape(nenv, nevent, *tail)
        return padded

    ports = dict(step=index.reshape(nenv, 1), start=table(start, (1,)), stop=table(stop, (1,)),
                 body_id=table(body_id, (1,)), count=np.full((nenv, 1), nevent, np.int32),
                 reset=np.zeros((nenv, 1), np.int32), local_pos=table(local_pos, (3,)), force=table(force, (3,)),
                 torque=table(torque, (3,)), xpos=xpos, xquat=xquat, xipos=xipos, xfrc_applied=xfrc_applied,
                 prev_user=user, prev_disturbance=load)
    tiles = ops.launch(_kernel(int(nbody), capacity), device=device,
                       **{name: np.ascontiguousarray(value) for name, value in ports.items()})
    real = xfrc_applied.dtype
    total, user, load = (np.asarray(tiles[name], real).reshape(xfrc_applied.shape)
                         for name in ('total', 'user', 'disturbance'))
    active = np.asarray(tiles['active']).reshape(nenv, capacity)[:, :nevent].astype(bool)
    return total, active, user, load
