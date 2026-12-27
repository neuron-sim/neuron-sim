"""Bounded backend control windows driven by external physics completions."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.envs.backend_control_cycle import ObservationSelection, Submission, _integers

OPERATOR = Operator(
    name="backend_control_window",
    summary="Per-environment control windows that hold one action until every row has finished its period.",
    reference=(),
    kernel=(),
    static=(),
    host=("WindowStep", "BackendControlWindow"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class WindowStep(ObservationSelection):
    """Post-step scene selection and action use (-1 for an invalid tick)."""

    valid: np.ndarray
    action_ids: np.ndarray


class BackendControlWindow:
    """Submit once per participating row, then wait for the whole window to close.

    Unlike BackendControlCycle, a terminal row cannot sample a new action while
    other rows drain their holds. Reset and scene storage belong to the caller.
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

    def _mask(self, values, name):
        mask = np.asarray(values)
        if mask.shape != self._periods.shape or mask.dtype != np.bool_:
            raise ValueError(f'expected a boolean {name} mask per environment')
        return mask

    @property
    def active(self):
        """Rows eligible for the next external physics step."""
        return self._remaining > 0

    @property
    def remaining(self):
        return self._remaining.copy()

    def begin_window(self, action_ids, *, ready=None) -> Submission:
        """Consume one ID per ready row in batch order, after any external resets."""
        if self.active.any():
            raise RuntimeError('previous window still active')
        submit = np.ones(self._periods.shape, bool) if ready is None else self._mask(ready, 'ready').copy()
        actions = _integers(action_ids, 'action_ids')
        if actions.shape != (np.count_nonzero(submit),) or np.any(actions < 0):
            raise ValueError('expected one nonnegative action ID per ready row')
        self._held[submit] = actions
        self._remaining[submit] = self._periods[submit]
        return Submission(submit, self._held.copy())

    def finish_step(self, advanced, terminal) -> WindowStep:
        """Count actual advances only; publish the terminal tick before reset.

        Full-batch feedback for inactive or stalled rows has no effect. On a
        terminal last tick both reasons are true but publish selects it once.
        """
        valid = self.active & self._mask(advanced, 'advanced')
        ended = valid & self._mask(terminal, 'terminal')
        actions = np.where(valid, self._held, -1)
        self._remaining[valid] -= 1
        result = WindowStep(valid & (self._remaining == 0), ended, valid, actions)
        self._remaining[ended] = 0
        self._held[result.publish] = -1
        return result
