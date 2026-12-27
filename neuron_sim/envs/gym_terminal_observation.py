"""Publish completed GymBatch observations and compact reset rows without stepping."""

from copy import deepcopy
from typing import NamedTuple

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.io.state.state_branch.reference import _ids

OPERATOR = Operator(
    name="gym_terminal_observation",
    summary="Final, reset and published observation rows selected from one completed GymBatch step.",
    reference=(),
    kernel=(),
    static=(),
    host=("TerminalObservations", "publish_terminal_observations"),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)


class TerminalObservations(NamedTuple):
    env_ids: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    final_env_ids: np.ndarray
    final_observation: np.ndarray
    reset_env_ids: np.ndarray
    reset_observation: np.ndarray
    request_index: np.ndarray
    observation: np.ndarray


def publish_terminal_observations(observation, terminated, truncated, reset_ids=(), reset_observation=None,
                                  *, env_ids=None) -> TerminalObservations:
    """Select a view of one completed step and its explicit resets.

    None selects all environments; empty IDs select none. The output follows
    env_ids order, including repeats. Final rows come only from the step,
    even for delayed resets. Reset rows are the winning initial observations
    in view order. Each published row uses the last matching compact reset
    request (request_index), or the completed step when that index is -1.
    """
    if not isinstance(observation, np.ndarray) or not observation.ndim:
        raise ValueError("observation requires an environment axis")
    nenv = len(observation)
    terminated, truncated = np.asarray(terminated), np.asarray(truncated)
    for flags in (terminated, truncated):
        if flags.shape != (nenv,) or flags.dtype != np.bool_:
            raise ValueError("expected one boolean flag per environment")

    requests = np.arange(nenv) if reset_ids is None else _ids(reset_ids, nenv)
    rows = np.arange(nenv) if env_ids is None else _ids(env_ids, nenv).copy()
    if reset_observation is None and not requests.size:
        reset_observation = observation[:0]
    if (not isinstance(reset_observation, np.ndarray) or reset_observation.dtype != observation.dtype
            or reset_observation.shape != (len(requests), *observation.shape[1:])):
        raise ValueError("expected one matching observation per reset request")

    winner = np.full(nenv, -1, dtype=np.intp)
    np.maximum.at(winner, requests, np.arange(len(requests)))
    request_index = winner[rows]
    selected = request_index >= 0
    final_ids = rows[terminated[rows] | truncated[rows]]
    initial = reset_observation[request_index[selected]]
    final = observation[final_ids]
    published = observation[rows]
    published[selected] = initial
    if observation.dtype.hasobject:
        initial, final, published = deepcopy(initial), deepcopy(final), deepcopy(published)
    return TerminalObservations(rows, terminated[rows], truncated[rows], final_ids, final,
                                rows[selected], initial, request_index, published)
