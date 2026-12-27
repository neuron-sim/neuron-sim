"""Plan single-writer scene controls on logical host batches."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from neuron_sim.ops.operator import Operator
from neuron_sim.envs.scene_entity_binding import EntityBindings, _indices

OPERATOR = Operator(
    name="scene_control_transaction",
    summary="Validated single-writer plan of entity control writes on a logical host batch.",
    reference=(),
    kernel=(),
    static=(),
    host=("ControlRequest", "ControlPlan", "plan_control_transaction"),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class ControlRequest:
    name: str
    values: ArrayLike
    env_ids: Sequence[int] | np.ndarray | None = None
    channels: Sequence[int] | np.ndarray | None = None


@dataclass(frozen=True)
class ControlPlan:
    """Paired (environment, actuator) indices and detached values in row-major order."""

    shape: tuple[int, int]
    write_set: tuple[np.ndarray, np.ndarray]
    values: np.ndarray

    def commit(self, ctrl: np.ndarray):
        """Publish only planned cells to a matching caller-owned control batch."""
        if ctrl.shape != self.shape or ctrl.dtype != self.values.dtype:
            raise ValueError('ctrl shape or precision does not match plan')
        if self.values.size:
            ctrl[self.write_set] = self.values


def plan_control_transaction(bindings: EntityBindings, requests: Iterable[ControlRequest], *, dtype=np.float32):
    """Validate the whole batch; even equal writes to one physical cell conflict."""
    if np.dtype(dtype) not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError('expected float32 or float64 controls')
    shape = (bindings.nenv, bindings.nu)
    claimed = np.zeros(shape, dtype=bool)
    staged = np.empty(shape, dtype=dtype)
    for request in requests:
        entity, = bindings.select((request.name,))
        rows = _indices(request.env_ids, bindings.nenv)
        columns = _indices(entity.control_columns(request.channels), bindings.nu)
        if np.unique(rows).size != rows.size or np.unique(columns).size != columns.size:
            raise ValueError('duplicate control target')
        cells = np.ix_(rows, columns)
        if claimed[cells].any():
            raise ValueError('conflicting control commands')
        values = np.asarray(request.values)
        if values.shape != (rows.size, columns.size):
            raise ValueError(f'{request.name}.ctrl must have shape {(rows.size, columns.size)}')
        if values.dtype.kind not in 'iuf':
            raise TypeError('controls must contain real numbers')
        with np.errstate(over='ignore', invalid='ignore'):
            values = values.astype(dtype, copy=False)
        if not np.isfinite(values).all():
            raise ValueError('controls must be finite in target precision')
        staged[cells] = values
        claimed[cells] = True

    write_set = np.nonzero(claimed)
    targets = staged[write_set]
    for array in (*write_set, targets):
        array.flags.writeable = False
    return ControlPlan(shape, write_set, targets)
