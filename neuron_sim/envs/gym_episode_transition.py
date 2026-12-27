"""One explicit GymBatch step/reset boundary, without driving the simulator."""

from copy import deepcopy
from typing import NamedTuple

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="gym_episode_transition",
    summary="One captured GymBatch step joined with its explicit reset into the next state and final observations.",
    reference=(),
    kernel=(),
    static=(),
    host=("EpisodeResult", "GymEpisodeTransition"),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)


class EpisodeResult(NamedTuple):
    step: tuple
    next_state: tuple
    final_env_ids: np.ndarray
    final_observation: np.ndarray


def _vector(values, nenv, dtype, name):
    if values.shape != (nenv,) or values.dtype != dtype:
        raise ValueError(f"{name} must be a ({nenv},) vector of {np.dtype(dtype)}")
    return values


class GymEpisodeTransition:
    """Capture one GymBatch.step result before any explicit reset.

    finish returns the original five fields, a full (obs, info) for the next
    action, and one final observation per ended row in ascending ID order.
    End flags are independent of the caller's explicit reset selection.
    """

    def __init__(self, step):
        obs, reward, terminated, truncated, info = step
        if not obs.ndim:
            raise ValueError("observation requires an environment axis")
        nenv = len(obs)
        self._step = (
            deepcopy(obs),
            _vector(reward, nenv, np.float32, "reward").copy(),
            _vector(terminated, nenv, bool, "terminated").copy(),
            _vector(truncated, nenv, bool, "truncated").copy(),
            {"elapsed_steps": _vector(info["elapsed_steps"], nenv, np.int64, "elapsed_steps").copy()},
        )

    def finish(self, env_ids=(), reset=None):
        """Consume once. Pass the IDs and full GymBatch.reset result, or neither.

        None selects all rows. Repeated IDs already have their winning values
        in the reset snapshot. Invalid requests leave the capture available.
        """
        if self._step is None:
            raise RuntimeError("step already consumed")
        obs, _, terminated, truncated, info = self._step
        nenv = len(obs)
        ids = np.arange(nenv) if env_ids is None else np.asarray(env_ids)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
            raise TypeError("env_ids must be a one-dimensional integer sequence")
        if np.any(ids < 0) or np.any(ids >= nenv):
            raise IndexError("env_ids out of range")
        if ids.size and reset is None:
            raise ValueError("selected rows require a reset snapshot")

        next_obs = obs.copy()
        elapsed = info["elapsed_steps"].copy()
        if reset is not None:
            reset_obs, reset_info = reset
            if reset_obs.shape != obs.shape or reset_obs.dtype != obs.dtype:
                raise ValueError("reset observation must match the full step batch")
            steps = _vector(reset_info["elapsed_steps"], nenv, np.int64, "elapsed_steps")
            rows = ids.astype(np.intp, copy=False)
            if np.any(steps[rows] != 0):
                raise ValueError("selected rows must have zero elapsed_steps after reset")
            next_obs[rows] = reset_obs[rows]
            elapsed[rows] = steps[rows]
        if obs.dtype.hasobject:
            next_obs = deepcopy(next_obs)
        final_ids = np.flatnonzero(terminated | truncated)
        final_obs = obs[final_ids]
        if obs.dtype.hasobject:
            final_obs = deepcopy(final_obs)
        result = EpisodeResult(self._step, (next_obs, {"elapsed_steps": elapsed}), final_ids, final_obs)
        self._step = None
        return result
