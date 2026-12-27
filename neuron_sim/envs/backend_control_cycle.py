"""Per-environment control scheduling, independent of physics and frame storage."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="backend_control_cycle",
    summary="Per-environment decimation countdown that selects action rows and published frames.",
    reference=(),
    kernel=(),
    static=(),
    host=("CycleState", "Submission", "ObservationSelection", "BackendControlCycle"),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class CycleState:
    periods: np.ndarray
    remaining: np.ndarray
    held: np.ndarray
    consumed: np.ndarray


@dataclass(frozen=True)
class Submission:
    submit: np.ndarray
    action_ids: np.ndarray


@dataclass(frozen=True)
class ObservationSelection:
    completed: np.ndarray
    terminal: np.ndarray

    @property
    def publish(self):
        return self.completed | self.terminal


def _integers(values, name):
    if isinstance(values, (list, tuple)):
        if not values:
            return np.empty(0, dtype=np.int64)
        if any(isinstance(value, (bool, np.bool_)) for value in values):
            raise ValueError(f'{name} cannot contain booleans')
    array = np.asarray(values)
    if array.dtype.kind not in 'iu' or np.any(array > np.iinfo(np.int64).max):
        raise ValueError(f'{name} must contain integers representable as int64')
    return array.astype(np.int64, copy=True)


class BackendControlCycle:
    """Pair begin_step and finish_step around each external physics tick.

    Periods are positive integer tick counts, scalar or one per environment.
    Action IDs address caller-owned actions. Consumption counts span episodes;
    only the active action and its countdown belong to the current episode.
    """

    def __init__(self, nenv, decimation):
        if isinstance(nenv, bool) or not isinstance(nenv, (int, np.integer)) or nenv < 1:
            raise ValueError('nenv must be a positive integer')
        periods = _integers(decimation, 'decimation')
        if periods.ndim == 0:
            periods = np.full(int(nenv), periods.item(), dtype=np.int64)
        if periods.shape != (nenv,) or np.any(periods <= 0):
            raise ValueError('expected a positive period per environment')
        self._periods = periods
        self._remaining = np.zeros_like(periods)
        self._held = np.full_like(periods, -1)
        self._consumed = np.zeros_like(periods)
        self._pending = False

    def _require_boundary(self):
        if self._pending:
            raise RuntimeError('finish the pending physics tick first')

    @property
    def due(self):
        """Rows needing an action, in the order required by begin_step."""
        self._require_boundary()
        return np.flatnonzero(self._remaining == 0)

    def begin_step(self, action_ids=()):
        """Accept exactly the due IDs and return a mask plus the full held batch."""
        rows = self.due
        actions = _integers(action_ids, 'action_ids')
        if actions.shape != rows.shape or np.any(actions < 0):
            raise ValueError('expected one nonnegative action ID per due row')
        if np.any(self._consumed[rows] == np.iinfo(np.int64).max):
            raise OverflowError('action counter exhausted')
        submit = self._remaining == 0
        self._held[rows] = actions
        self._remaining[rows] = self._periods[rows]
        self._consumed[rows] += 1
        self._pending = True
        return Submission(submit, self._held.copy())

    def finish_step(self, terminal=None):
        """Select post-step frames before external reset; ended rows restart next tick."""
        if not self._pending:
            raise RuntimeError('no pending physics tick')
        ended = np.zeros(self._periods.shape, bool) if terminal is None else np.asarray(terminal)
        if ended.shape != self._periods.shape or ended.dtype != np.bool_:
            raise ValueError('expected a boolean terminal mask per environment')
        self._remaining -= 1
        selection = ObservationSelection(self._remaining == 0, ended.copy())
        self._invalidate(selection.publish)
        self._pending = False
        return selection

    def _invalidate(self, selected):
        self._remaining[selected] = 0
        self._held[selected] = -1

    def reset(self, env_ids=None):
        """Cancel selected cycles between ticks; return the reset-frame mask."""
        self._require_boundary()
        selected = np.full(self._periods.shape, env_ids is None, dtype=bool)
        if env_ids is not None:
            rows = _integers(env_ids, 'env_ids')
            if rows.ndim != 1 or np.any((rows < 0) | (rows >= selected.size)):
                raise ValueError('expected valid environment rows')
            selected[rows] = True
        self._invalidate(selected)
        return selected

    def export_state(self):
        """Snapshot between physics ticks, before the next action is consumed."""
        self._require_boundary()
        return CycleState(self._periods.copy(), self._remaining.copy(), self._held.copy(), self._consumed.copy())

    def restore_state(self, state: CycleState):
        """Restore a detached snapshot in the same environment order."""
        self._require_boundary()
        periods = _integers(state.periods, 'periods')
        remaining = _integers(state.remaining, 'remaining')
        held = _integers(state.held, 'held')
        consumed = _integers(state.consumed, 'consumed')
        if not np.array_equal(periods, self._periods) or any(
            field.shape != periods.shape for field in (remaining, held, consumed)
        ):
            raise ValueError('incompatible control cycle layout')
        if (np.any((remaining < 0) | (remaining >= periods)) or np.any(consumed < 0)
                or np.any(held < -1) or np.any((remaining == 0) != (held == -1))
                or np.any((remaining > 0) & (consumed == 0))):
            raise ValueError('inconsistent control cycle state')
        self._remaining, self._held, self._consumed = remaining, held, consumed
