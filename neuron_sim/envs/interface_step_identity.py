"""One physical tick and repeatable batch observations for cooperating interfaces."""

from dataclasses import dataclass
from numbers import Integral
from weakref import WeakKeyDictionary

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="interface_step_identity",
    summary="Serial one-based physical steps and repeatable frame reads shared by all handles of one Sim.",
    reference=(),
    kernel=(),
    static=(),
    host=("StepRequest", "StepReceipt", "InterfaceStepIdentity"),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True, eq=False, slots=True)
class StepRequest:
    step: int


@dataclass(frozen=True, eq=False, slots=True)
class StepReceipt:
    step: int


@dataclass
class _Timeline:
    completed: int = 0
    pending: StepRequest | None = None
    receipt: StepReceipt | None = None
    frame: dict | None = None
    busy: bool = False
    advanced: bool = False


_timelines = WeakKeyDictionary()


class InterfaceStepIdentity:
    """Serial, one-based physical steps shared by all handles for the same Sim.

    Route every physical advance through this component. Submit controls before
    advance; scheduling, termination and resets remain with the caller. A new
    request retires the previous frame. Retry a failed advance with the same
    request, without changing Sim state between attempts.
    """

    def __init__(self, sim):
        self._sim = sim
        self._timeline = _timelines.setdefault(sim, _Timeline())

    def request(self, step: int) -> StepRequest:
        timeline = self._timeline
        if isinstance(step, bool) or not isinstance(step, Integral):
            raise TypeError('expected an integer physical step')
        if timeline.pending is not None or int(step) != timeline.completed + 1:
            raise ValueError('expected the next unclaimed physical step')
        timeline.pending = StepRequest(int(step))
        timeline.receipt = None
        timeline.frame = None
        return timeline.pending

    def advance(self, request: StepRequest) -> StepReceipt:
        """Execute exactly one Sim.step; a failed snapshot retries only the read."""
        timeline = self._timeline
        if timeline.busy or request is None or request is not timeline.pending:
            raise ValueError('expected the outstanding request for this Sim')
        timeline.busy = True
        try:
            if not timeline.advanced:
                self._sim.step()
                timeline.advanced = True
            # flags too: GymBatch reads the BAD_STATE rows with its fields after every step
            timeline.frame = self._sim.read('qpos', 'qvel', 'ctrl', 'time', 'flags')
            timeline.receipt = StepReceipt(request.step)
            timeline.completed = request.step
            timeline.pending = None
            timeline.advanced = False
            return timeline.receipt
        finally:
            timeline.busy = False

    def read(self, receipt: StepReceipt, *fields, env_ids=None):
        """Read detached rows of the completed frame in selection order."""
        timeline = self._timeline
        if receipt is None or receipt is not timeline.receipt:
            raise ValueError('expected the current completed receipt for this Sim')
        frame = timeline.frame
        if env_ids is None:
            return {name: frame[name].copy() for name in fields}
        ids = np.asarray(env_ids)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
            raise TypeError('env_ids must be a one-dimensional integer sequence')
        if np.any(ids < 0) or np.any(ids >= len(frame['time'])):
            raise IndexError('env_ids out of range')
        ids = ids.astype(np.intp)
        return {name: frame[name][ids] for name in fields}
