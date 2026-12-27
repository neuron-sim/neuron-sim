"""One-shot episode ends for GymBatch, independent of observation delivery."""

from numbers import Integral
from typing import NamedTuple

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.io.state.state_branch.reference import _ids

OPERATOR = Operator(
    name="gym_episode_events",
    summary="One episode-end record per generation with pending reset tracking for a fixed batch.",
    reference=(),
    kernel=(),
    static=(),
    host=("EpisodeEnd", "GymEvents", "GymEpisodeEvents"),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)


class EpisodeEnd(NamedTuple):
    env_id: int
    generation: int
    elapsed_steps: int
    terminated: bool
    truncated: bool
    explicit_reset: bool

    @property
    def reason(self):
        if self.terminated:
            return "terminated"
        return "truncated" if self.truncated else "explicit_reset"


class GymEvents(NamedTuple):
    generation: np.ndarray
    accepted: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    ends: tuple[EpisodeEnd, ...]
    reset_ids: np.ndarray


class GymEpisodeEvents:
    """Track a fixed batch from generation zero, just after initialization.

    Capture generation before stepping. Pass the full vector and GymBatch's
    elapsed_steps to step. Commit reset IDs only after the actual reset succeeds,
    using the generation returned with the selection. None selects all rows;
    an empty sequence selects none. Results are detached from live state.
    """

    def __init__(self, nenv):
        if isinstance(nenv, bool) or not isinstance(nenv, Integral) or nenv <= 0:
            raise ValueError("nenv must be a positive integer")
        self._generation = np.zeros(nenv, np.int64)
        self._elapsed = np.zeros(nenv, np.int64)
        self._pending = np.zeros(nenv, bool)

    @property
    def generation(self):
        return self._generation.copy()

    def _selection(self, env_ids):
        selected = np.zeros_like(self._pending)
        selected[slice(None) if env_ids is None else _ids(env_ids, selected.size)] = True
        return selected

    def _counter(self, values):
        values = np.asarray(values)
        if values.shape != self._generation.shape or values.dtype.kind not in "iu":
            raise ValueError("expected an integer counter per environment")
        if np.any(values < 0) or np.any(values > np.iinfo(np.int64).max):
            raise ValueError("counter outside nonnegative int64 range")
        return values.astype(np.int64, copy=False)

    def step(self, generation, elapsed_steps, terminated, truncated, *, reset_ids=()):
        """Accept consecutive steps only, including steps while reset is delayed.

        Raw flags are returned even on replay; accepted identifies fresh rows.
        Only the first end per generation emits a record. A simultaneous reset
        request never synthesizes or masks a Gymnasium flag.
        """
        elapsed = self._counter(elapsed_steps)
        accepted = (self._counter(generation) == self._generation) & (elapsed - 1 == self._elapsed)
        terminated, truncated = np.asarray(terminated), np.asarray(truncated)
        for flags in (terminated, truncated):
            if flags.shape != accepted.shape or flags.dtype != np.bool_:
                raise ValueError("expected one boolean flag per environment")
        explicit = self._selection(reset_ids)
        self._elapsed[accepted] = elapsed[accepted]
        return self._settle(accepted, terminated.copy(), truncated.copy(), explicit)

    def request_reset(self, generation, env_ids=None):
        """End selected current episodes between steps, without advancing time."""
        selected = self._selection(env_ids)
        accepted = selected & (self._counter(generation) == self._generation)
        return self._settle(accepted, np.zeros_like(selected), np.zeros_like(selected), selected)

    def _settle(self, accepted, terminated, truncated, explicit):
        fresh = accepted & ~self._pending & (terminated | truncated | explicit)
        ends = tuple(
            EpisodeEnd(int(row), int(self._generation[row]), int(self._elapsed[row]),
                       bool(terminated[row]), bool(truncated[row]), bool(explicit[row]))
            for row in np.flatnonzero(fresh)
        )
        self._pending |= fresh
        return GymEvents(self.generation, accepted, terminated, truncated, ends, np.flatnonzero(self._pending))

    def commit_reset(self, generation, env_ids=None):
        """Acknowledge successful pending resets once; return the committed mask."""
        committed = self._selection(env_ids) & self._pending & (self._counter(generation) == self._generation)
        if np.any(self._generation[committed] == np.iinfo(np.int64).max):
            raise OverflowError("generation exhausted")
        self._generation[committed] += 1
        self._elapsed[committed] = 0
        self._pending[committed] = False
        return committed
