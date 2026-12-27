"""Per-environment action ownership around a caller-executed physics tick."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="control_episode_boundary",
    summary="Per-environment action sampling and unused-action cancellation around one caller-executed physics step.",
    reference=(),
    kernel=(),
    static=(),
    host=("ControlStep", "ControlBoundary", "ControlEpisodeBoundary"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class ControlStep:
    """Zero-based episode and lifetime action indices; substep is one-based."""

    episode: np.ndarray
    action_index: np.ndarray
    sample: np.ndarray
    substep: np.ndarray


@dataclass(frozen=True)
class ControlBoundary:
    """Counts include the finished tick, before any explicit reset."""

    physics_steps: int
    elapsed_steps: np.ndarray
    consumed: np.ndarray
    remaining: np.ndarray
    cancelled: np.ndarray
    reset_ids: np.ndarray


class ControlEpisodeBoundary:
    """Bracket each full-batch physical step with begin() and finish().

    Pass one positive integer period per environment. Sample only flagged
    rows, retaining the others when submitting a full control batch. Pass
    GymBatch's two end vectors to finish, or determine termination from Scene
    joint state or the refreshed JointBackend frame. The caller must reset
    reset_ids before the next begin; this ledger never steps or resets a sim.
    """

    def __init__(self, periods):
        periods = np.asarray(periods)
        if periods.ndim != 1 or not periods.size or periods.dtype.kind not in 'iu':
            raise ValueError('periods must be a nonempty integer vector')
        self._periods = periods.astype(np.int64)
        if np.any(self._periods <= 0):
            raise ValueError('periods must be positive int64 values')
        self._episode = np.zeros_like(self._periods)
        self._elapsed = np.zeros_like(self._periods)
        self._consumed = np.zeros_like(self._periods)
        self._steps = 0
        self._pending = False

    def begin(self) -> ControlStep:
        """Select an action at the left boundary without counting a physics step."""
        if self._pending:
            raise RuntimeError('previous step not finished')
        offset = self._elapsed % self._periods
        sample = offset == 0
        self._consumed += sample
        self._pending = True
        return ControlStep(self._episode.copy(), self._consumed - 1, sample, offset + 1)

    def _flags(self, values, name):
        flags = np.asarray(values)
        if flags.shape != self._periods.shape or flags.dtype != np.bool_:
            raise ValueError(f'{name} must be a boolean vector matching periods')
        return flags

    def finish(self, terminated, truncated=None) -> ControlBoundary:
        """Credit the old episode, then discard only its unused action suffix."""
        if not self._pending:
            raise RuntimeError('no step in progress')
        ended = self._flags(terminated, 'terminated')
        if truncated is not None:
            ended = ended | self._flags(truncated, 'truncated')
        self._steps += 1
        elapsed = self._elapsed + 1
        unused = (-elapsed) % self._periods
        self._elapsed = np.where(ended, 0, elapsed)
        self._episode += ended
        self._pending = False
        return ControlBoundary(
            self._steps, elapsed, self._consumed.copy(), np.where(ended, 0, unused),
            np.where(ended, unused, 0), np.flatnonzero(ended),
        )
