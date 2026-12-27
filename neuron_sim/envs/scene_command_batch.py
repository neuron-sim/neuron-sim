"""Single-writer control transactions for a Scene's Sim."""

from numbers import Integral

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.envs.scene import Entity
from neuron_sim.sim import Sim

OPERATOR = Operator(
    name="scene_command_batch",
    summary="Single-writer staging and one-write commit of entity control commands for a Scene's Sim.",
    reference=(),
    kernel=(),
    static=(),
    host=("SceneCommandBatch",),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)


def _selection(ids, size, label):
    if ids is None:
        return np.arange(size)
    ids = np.asarray(ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise TypeError(f'{label} must be a one-dimensional integer sequence')
    if np.any(ids < 0) or np.any(ids >= size):
        raise IndexError(f'{label} out of range')
    if np.unique(ids).size != ids.size:
        raise ValueError(f'duplicate {label}')
    return ids.astype(np.intp)


def _step_id(step):
    if isinstance(step, bool) or not isinstance(step, Integral) or step < 0:
        raise ValueError('expected a nonnegative physical step number')
    return int(step)


class SceneCommandBatch:
    """Use one instance per Sim, with caller-supplied monotonic physical step IDs.

    Begin before collecting commands, commit before advancing Sim. A failed
    stage or commit cancels the entire batch; begin again to retry that step.
    Abort before resetting environments, even if their clocks are already zero.
    """

    def __init__(self, sim: Sim):
        self._sim = sim
        self._last_commit = -1
        self._step = None

    def begin(self, step):
        if self._step is not None:
            raise RuntimeError('uncommitted batch: commit or abort first')
        step = _step_id(step)
        if step <= self._last_commit:
            raise ValueError('step already committed or stale')
        state = self._sim.read('time', 'ctrl')
        self._time = state['time']
        self._ctrl = state['ctrl']
        self._claimed = np.zeros(self._ctrl.shape, dtype=bool)
        self._step = step

    def abort(self):
        """Discard all staged values without changing live controls."""
        self._step = self._time = self._ctrl = self._claimed = None

    def _check_step(self, step):
        if self._step is None:
            raise RuntimeError('no active batch')
        if _step_id(step) != self._step:
            raise ValueError('command belongs to another step')

    def stage(self, step, entity: Entity, values, *, env_ids=None, local_indices=None):
        """Reserve the Cartesian product of ordered rows and local actuator indices."""
        try:
            self._check_step(step)
            if not isinstance(entity, Entity) or entity._sim is not self._sim:
                raise ValueError('expected an entity from this Sim')
            rows = _selection(env_ids, len(self._ctrl), 'env_ids')
            channels = _selection(entity.ctrl_indices, self._ctrl.shape[1], 'ctrl_indices')
            local = _selection(local_indices, len(channels), 'local_indices')
            cells = np.ix_(rows, channels[local])
            if self._claimed[cells].any():
                raise ValueError('conflicting control commands')
            values = np.asarray(values)
            if values.shape != (len(rows), len(local)):
                raise ValueError(f'{entity.name}.ctrl must have shape {(len(rows), len(local))}')
            if values.dtype.kind not in 'iuf':
                raise TypeError('controls must contain real numbers')
            with np.errstate(over='ignore', invalid='ignore'):
                values = values.astype(self._ctrl.dtype, copy=False)
            if not np.isfinite(values).all():
                raise ValueError('controls must be finite in Sim precision')
            self._ctrl[cells] = values
            self._claimed[cells] = True
        except Exception:
            self.abort()
            raise

    def commit(self, step):
        """Publish only reserved cells in one Sim write, without stepping."""
        try:
            self._check_step(step)
            state = self._sim.read('time', 'ctrl')
            if not np.array_equal(state['time'], self._time):
                raise RuntimeError('simulation time changed during batch')
            if self._claimed.any():
                ctrl = state['ctrl']
                ctrl[self._claimed] = self._ctrl[self._claimed]
                self._sim.write(ctrl=ctrl)
            self._last_commit = self._step
        finally:
            self.abort()
