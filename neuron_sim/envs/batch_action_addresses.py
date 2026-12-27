"""Reversible host addresses for raw controls, without stepping or publishing."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.envs.scene_control_transaction import plan_control_transaction
from neuron_sim.envs.scene_entity_binding import _indices
from neuron_sim.envs.gym_actuator_binding import ActionChannel, _columns

OPERATOR = Operator(
    name="batch_action_addresses",
    summary="Flat forward and inverse control addresses that scatter actions into and gather them from a ctrl batch.",
    reference=(),
    kernel=(),
    static=(),
    host=("BatchActionAddresses", "gym_addresses", "scene_addresses", "backend_addresses"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class BatchActionAddresses:
    """C-order flat addresses, with -1 for padding or unclaimed ctrl cells.

    Forward blocks follow declaration order. Inverse offsets index their
    concatenated row-major values, including any padding in the offsets.
    """

    action_to_ctrl: tuple[np.ndarray, ...]
    ctrl_to_action: np.ndarray
    values: np.ndarray

    def _check(self, ctrl):
        if ctrl.shape != self.ctrl_to_action.shape or ctrl.dtype != self.values.dtype:
            raise ValueError('ctrl shape or precision does not match addresses')

    def scatter(self, ctrl):
        """Return a new batch, retaining all cells outside the write set."""
        self._check(ctrl)
        result = ctrl.copy()
        owned = self.ctrl_to_action >= 0
        result[owned] = self.values[self.ctrl_to_action[owned]]
        return result

    def gather(self, ctrl):
        """Read detached blocks in input order; Gym padding stays masked."""
        self._check(ctrl)
        blocks = []
        for addresses in self.action_to_ctrl:
            valid = addresses >= 0
            block = np.zeros(addresses.shape, ctrl.dtype)
            block[valid] = ctrl.flat[addresses[valid]]
            blocks.append(block if valid.all() else np.ma.array(block, mask=~valid))
        return tuple(blocks)


def _build(nenv, nu, blocks, dtype):
    inverse = np.full((nenv, nu), -1, np.intp)
    forward, values = [], []
    offset = 0
    for addresses, action in blocks:
        if action.shape != addresses.shape:
            raise ValueError(f'expected action shape {addresses.shape}')
        valid = addresses >= 0
        targets = addresses[valid]
        if np.unique(targets).size != targets.size or (inverse.flat[targets] >= 0).any():
            raise ValueError('duplicate control target')
        inverse.flat[targets] = offset + np.flatnonzero(valid)
        offset += action.size
        addresses.flags.writeable = False
        forward.append(addresses)
        values.append(action.ravel())
    packed = np.concatenate(values, dtype=dtype) if values else np.empty(0, dtype)
    inverse.flags.writeable = packed.flags.writeable = False
    return BatchActionAddresses(tuple(forward), inverse, packed)


def _rows(nenv, env_ids):
    if isinstance(nenv, bool) or not isinstance(nenv, (int, np.integer)) or nenv < 0:
        raise ValueError('expected a nonnegative environment count')
    rows = _indices(env_ids, nenv)
    if np.unique(rows).size != rows.size:
        raise ValueError('duplicate environment')
    return rows


def gym_addresses(model, nenv, channels, action, *, env_ids=None, valid=None):
    """Bind Gym ActionChannels, ignoring invalid rows before checking IDs."""
    columns = _columns(model, tuple(channels))
    if not isinstance(action, np.ndarray) or action.dtype != np.float32:
        raise TypeError('expected float32 Gym actions')
    ids = np.arange(nenv) if env_ids is None else np.asarray(env_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise TypeError('expected integer environment IDs')
    mask = np.ones(ids.shape, bool) if valid is None else np.asarray(valid)
    if mask.shape != ids.shape or mask.dtype != np.bool_:
        raise ValueError('expected a boolean mask in action row order')
    rows = _rows(nenv, ids[mask] if ids.size else [])
    addresses = np.full((ids.size, columns.size), -1, np.intp)
    addresses[mask] = rows[:, None] * model.nu + columns
    return _build(nenv, model.nu, [(addresses, action)], np.float32)


def _actuator_columns(model, ids):
    return _columns(model, tuple(ActionChannel(axis, actuator) for axis, actuator in enumerate(ids)))


def scene_addresses(model, bindings, requests, *, dtype=np.float32):
    """Bind a transaction of entity-local ControlRequests in request order."""
    if bindings.nu != model.nu:
        raise ValueError('binding width does not match model')
    requests = tuple(requests)
    plan_control_transaction(bindings, requests, dtype=dtype)
    _columns(model, ())
    blocks = []
    for request in requests:
        entity, = bindings.select((request.name,))
        rows = _indices(request.env_ids, bindings.nenv)
        ids = _indices(entity.control_columns(request.channels), model.nactuator)
        if (model.actuator_ctrlnum[ids] == 0).any():
            raise ValueError('selected actuator has no control input')
        columns = model.actuator_ctrladr[ids].astype(np.intp)
        blocks.append((rows[:, None] * model.nu + columns, np.asarray(request.values, dtype=dtype)))
    return _build(bindings.nenv, model.nu, blocks, dtype)


def backend_addresses(model, nenv, ctrl, *, env_ids=None, actuator_ids=None):
    """Bind the joint backend's full float32 batch; optional orders must be complete."""
    if not isinstance(ctrl, np.ndarray) or ctrl.dtype != np.float32:
        raise TypeError('expected float32 backend controls')
    rows = _rows(nenv, env_ids)
    if actuator_ids is None:
        _columns(model, ())
        columns = np.arange(model.nu)
    else:
        columns = _actuator_columns(model, _indices(actuator_ids, model.nactuator))
    if rows.size != nenv or columns.size != model.nu:
        raise ValueError('the joint backend requires a complete control batch')
    return _build(nenv, model.nu, [(rows[:, None] * model.nu + columns, ctrl)], np.float32)
