"""Binds the bodies of the sleep advance to sleep_reset_history and writes the committed history back.

The operator runs on the Sim's device: on ``"cpu"`` its NumPy reference, on ``"simulator"`` its kernel, built
once per body and edge count and launched port by port (state packed as position, orientation, twist, warm
start and quiet time; target as its first three; edges as (left, right, valid) rows).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.flags import bit
from neuron_sim.solver.sleep.sleep_commit.reference import SleepState
from neuron_sim.solver.sleep.sleep_reset_history.reference import ResetHistory
from neuron_sim.solver.wiring import _kernel_ports


def reset_on(device, state, target, body_island, quiet_time, wake, edges, valid, *, env_reset, body_reset, frozen):
    """sleep_reset_history on ``device``: the NumPy reference on ``'reference'``, else its kernel launched port by
    port; the operator's ``ResetHistory`` either way."""
    if device == 'reference':
        return ops.reference('sleep_reset_history')(
            state, target, body_island, quiet_time, wake, edges, valid, env_reset=env_reset,
            body_reset=body_reset, frozen=frozen)
    nenv, nbody = body_island.shape
    dtype = state.xpos.dtype
    slots = np.concatenate((edges, valid[..., None]), axis=2)
    if not slots.shape[1]:
        slots = np.zeros((nenv, 1, 3), np.int32)
    tiles = _kernel_ports.tiles(
        'sleep_reset_history', {'nbody': nbody, 'nedge': edges.shape[1]}, device,
        state=np.concatenate((*state[:4], quiet_time[..., None]), axis=2), target=np.concatenate(target[:3], axis=2),
        body_island=body_island, sleeping=state.sleeping, wake=wake, edges=slots, env_reset=env_reset,
        body_reset=body_reset, frozen=frozen)
    packed = tiles['state'].reshape(nenv, nbody, 20).astype(dtype)
    committed = SleepState(packed[..., :3], packed[..., 3:7], packed[..., 7:13], packed[..., 13:19],
                           tiles['sleeping'].reshape(nenv, nbody).astype(bool))
    return ResetHistory(tiles['body_island'].reshape(nenv, nbody), tiles['affected'].reshape(nenv, nbody).astype(bool),
                        packed[..., 19], tiles['wake'].reshape(nenv, nbody).astype(bool), committed)


def run(sim, xpos, xquat, qvel, qacc_warmstart, sleeping, body_island, quiet_time, wake_request, edges, valid,
        flags, *, env_ids=None, body_reset=None, target_xpos=None, target_xquat=None, target_qvel=None):
    """Reset the sleep history of the environments ``env_ids`` and of the bodies in ``body_reset``.

    ``body_reset`` is an ``(nenv, nbody)`` mask. Directly selected bodies take the target pose and
    twist (``target_*``, default the current values); every island the reset touches loses its quiet
    time, sleep flag and warm start. Environments held by a bad-state flag keep their history. The
    pending wake requests are the operator's stored wake history. Writes the pose, twist, warm start,
    sleep flag, island labels, quiet time and wake requests of the whole batch and returns the
    operator's ``ResetHistory``.
    """
    nenv, nbody = body_island.shape
    env_reset = np.zeros(nenv, bool)
    if env_ids is not None:
        env_reset[sim._env_ids(env_ids)] = True
    body_reset = np.zeros((nenv, nbody), bool) if body_reset is None else np.broadcast_to(
        np.asarray(body_reset, bool), (nenv, nbody)).copy()
    state = SleepState(xpos, xquat, qvel, qacc_warmstart, sleeping)
    target = SleepState(xpos if target_xpos is None else np.asarray(target_xpos, xpos.dtype),
                        xquat if target_xquat is None else np.asarray(target_xquat, xquat.dtype),
                        qvel if target_qvel is None else np.asarray(target_qvel, qvel.dtype),
                        qacc_warmstart, sleeping)
    frozen = (flags & (1 << bit('BAD_STATE'))) != 0
    result = reset_on(sim._device, state, target, body_island, quiet_time, wake_request, edges, valid,
                      env_reset=env_reset, body_reset=body_reset, frozen=frozen)
    committed = result.state
    sim.solver('solver').write(
        xpos=committed.xpos, xquat=committed.xquat, qvel=committed.qvel, qacc_warmstart=committed.qacc_warmstart,
        sleeping=committed.sleeping, body_island=result.body_island.astype(body_island.dtype),
        quiet_time=result.quiet_time, wake_request=result.wake)
    return result
