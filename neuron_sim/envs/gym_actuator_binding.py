"""Map compact Gym action rows to the raw general-drive input, before stepping."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.actuation.core.general_drive_step.static import BINDING
from neuron_sim.types import Data, Model, make_data_class

OPERATOR = Operator(
    name="gym_actuator_binding",
    summary="Write compact Gym action columns into the general-drive ctrl slots of a new data snapshot.",
    reference=(),
    kernel=(),
    static=(),
    host=("ActionChannel", "bind_action", "gym_action"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class ActionChannel:
    """One action column and its actuator's absolute ctrl slot (default: first)."""

    axis: int
    actuator_id: int
    ctrl_index: int | None = None
    source: str = 'ctrl'


def _index(value, size, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f'{name} must be an integer')
    if not 0 <= int(value) < size:
        raise ValueError(f'{name} out of range')
    return int(value)


def _columns(model, channels):
    for table in (model.actuator_ctrladr, model.actuator_ctrlnum):
        if table.shape != (model.nactuator,) or table.dtype.kind not in 'iu':
            raise ValueError('invalid actuator control table')
    occupied = np.zeros(model.nu, dtype=bool)
    for address, count in zip(model.actuator_ctrladr, model.actuator_ctrlnum, strict=True):
        start, width = int(address), int(count)
        if width < 0 or (width and (start < 0 or start + width > model.nu)):
            raise ValueError('invalid actuator control interval')
        if width:
            block = occupied[start:start + width]
            if block.any():
                raise ValueError('overlapping actuator control intervals')
            block[:] = True

    columns = np.full(len(channels), -1, dtype=np.intp)
    for channel in channels:
        if not isinstance(channel, ActionChannel):
            raise TypeError('expected ActionChannel')
        source = channel.source
        if not isinstance(source, str) or source != 'ctrl' or source not in BINDING.reads or source in BINDING.writes:
            raise ValueError('only the general-drive ctrl input can receive actions')
        axis = _index(channel.axis, len(channels), 'axis')
        if columns[axis] != -1:
            raise ValueError('duplicate action axis')
        actuator = _index(channel.actuator_id, model.nactuator, 'actuator_id')
        start = int(model.actuator_ctrladr[actuator])
        slot = start if channel.ctrl_index is None else _index(channel.ctrl_index, model.nu, 'ctrl_index')
        if not start <= slot < start + int(model.actuator_ctrlnum[actuator]):
            raise ValueError('ctrl_index outside actuator control interval')
        columns[axis] = slot
    if np.unique(columns).size != len(columns):
        raise ValueError('duplicate ctrl write')
    return columns


def bind_action(model: Model, data: Data, action: np.ndarray, channels, *, env_ids=None, valid=None) -> Data:
    """Return a new ctrl snapshot; all other Data fields, including act, are shared.

    Action columns are a permutation of the declared axes. Rows follow env_ids
    (default: the full batch). False entries of the row mask valid are padding;
    their IDs and values are ignored. No clipping or activation update occurs.
    """
    columns = _columns(model, tuple(channels))
    if data.ctrl.shape != (data.nenv, model.nu) or data.ctrl.dtype != data.dtype:
        raise ValueError('invalid ctrl layout')
    if not isinstance(action, np.ndarray) or action.dtype != data.dtype:
        raise TypeError(f'action must be a NumPy array with dtype {data.dtype}')
    ids = np.arange(data.nenv) if env_ids is None else np.asarray(env_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise TypeError('env_ids must be a one-dimensional integer sequence')
    if action.shape != (ids.size, columns.size):
        raise ValueError(f'action must have shape {(ids.size, columns.size)}')
    if valid is not None:
        mask = np.asarray(valid)
        if mask.dtype != np.bool_ or mask.shape != ids.shape:
            raise ValueError('valid must be a boolean mask in action row order')
        ids, action = ids[mask], action[mask]
    if np.any(ids < 0) or np.any(ids >= data.nenv) or np.unique(ids).size != ids.size:
        raise ValueError('expected unique valid environment IDs in range')
    ctrl = data.ctrl.copy()
    ctrl[np.ix_(ids.astype(np.intp), columns)] = action
    return data.replace(ctrl=ctrl)


_CtrlData = make_data_class(('ctrl',))   # the one field bind_action reads, for a Sim whose batch lives on the device


def gym_action(batch, action, channels, *, env_ids=None, valid=None):
    """Prepare a full float32 action for GymBatch.step without advancing the batch.

    Works on every device. On trainium the current ``ctrl`` batch is read back to the host
    (``sim.read('ctrl')``) and the action is bound on that copy; the device batch is not touched.
    """
    sim = batch._open() if hasattr(batch, '_open') else batch.sim
    data = sim._data
    if sim._device == 'trn':
        # The resident batch has no host ctrl array: bind on a host copy read through the public path.
        data = _CtrlData(sim.nenv, sim.dtype, ctrl=sim.read('ctrl')['ctrl'])
    return bind_action(sim._model, data, action, channels, env_ids=env_ids, valid=valid).ctrl
