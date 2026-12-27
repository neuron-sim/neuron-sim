"""Companion control records for whole-batch state archives (device cpu)."""

from copy import copy
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.envs.scene import Scene
from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.joint_backend import JointBackend
from neuron_sim.io.checkpoint.state_archive import STATE_FIELDS, restore_state, save_state
from neuron_sim.io.state.state_branch.reference import state_branch

OPERATOR = Operator(
    name="control_checkpoint",
    summary="Save and restore caller-owned control cursors beside a whole-batch physics archive, in requested ID order.",
    reference=(),
    kernel=(),
    static=(),
    host=("ControlState", "save_control_checkpoint", "restore_control_checkpoint"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass
class ControlState:
    """Caller-owned rows in Sim order; held columns follow actuator order.

    consumed is the next action index, not an episode clock. remaining counts
    applications still owed (zero means sample next). reset marks rows already
    reset at this boundary; the flags and final observation still describe the
    preceding transition. Counts are int64, flags bool, held float32 and final
    observations numeric with a leading batch axis. No action, reset or refresh
    is implicit on restore.
    """

    consumed: np.ndarray
    remaining: np.ndarray
    held: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    final_observation: np.ndarray
    reset: np.ndarray


def _layout(api):
    if type(api) not in (GymBatch, Scene, JointBackend):
        raise ValueError('unsupported batch interface')
    config = [1, type(api).__name__, api.sim.read('ctrl')['ctrl'].shape]
    if isinstance(api, GymBatch):
        config.extend([api._fields, None if api._limit is None else int(api._limit)])
    if isinstance(api, Scene):
        config.append({name: entity.ctrl_indices for name, entity in api._entities.items()})
    return json.dumps(config, sort_keys=True)


def _axes(env_ids, periods, size):
    ids, steps = np.asarray(env_ids), np.asarray(periods)
    if steps.ndim == 0:
        steps = np.broadcast_to(steps, (size,))
    for values in (ids, steps):
        if values.shape != (size,) or values.dtype.kind not in 'iu' or np.any(values < 0):
            raise ValueError('expected nonnegative integer vectors in batch order')
        if np.any(values > np.iinfo(np.int64).max):
            raise ValueError('integer outside int64 range')
    if np.unique(ids).size != size or np.any(steps == 0):
        raise ValueError('expected unique environment IDs and positive periods')
    return ids.astype(np.int64), steps.astype(np.int64)


def _wrapper(api):
    if isinstance(api, GymBatch):
        return dict(elapsed=api._elapsed)
    if isinstance(api, JointBackend):
        return dict(staged=api.ctrl, qpos=api.joint_pos, qvel=api.joint_vel, time=api.time)
    return {}


def _validate(api, rows, periods):
    size, width = api.sim.read('ctrl')['ctrl'].shape
    vector = (size,)
    schema = dict(consumed=(vector, np.int64), remaining=(vector, np.int64),
                  held=((size, width), np.float32), terminated=(vector, bool),
                  truncated=(vector, bool), reset=(vector, bool))
    schema.update({key: (value.shape, value.dtype) for key, value in _wrapper(api).items()})
    if rows.keys() != schema.keys() | {'final_observation'}:
        raise ValueError('incorrect control fields')
    for key, (shape, dtype) in schema.items():
        value = rows[key]
        if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
            raise ValueError(f'invalid {key} layout')
    obs = rows['final_observation']
    if not isinstance(obs, np.ndarray) or obs.shape[:1] != vector or obs.dtype.kind not in 'biuf':
        raise ValueError('invalid final observation')
    if 'elapsed' in rows and (np.any(rows['elapsed'] < 0) or np.any(rows['elapsed'][rows['reset']])):
        raise ValueError('invalid episode length at boundary')
    remaining, consumed = rows['remaining'], rows['consumed']
    if (np.any(consumed < 0) or np.any(remaining < 0) or np.any(remaining > periods)
            or np.any((remaining > 0) & ((consumed == 0) | rows['reset']))):
        raise ValueError('invalid action cursor')


def _digest(path, payload):
    digest = sha256(payload)
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.digest()


def save_control_checkpoint(api, path, state: ControlState, *, env_ids, periods) -> bytes:
    """Write a public Sim archive to path and return its detached companion bytes.

    IDs are unique nonnegative integers. periods is a positive integer or one
    per row. Persist the bytes alongside path; callbacks and action sources are
    supplied by the caller, not serialized. The physics archive is written by
    state_archive.save_state, so the Sim must be on device cpu and have no
    attached topics (Options that keep per-row state, such as randomize):
    the archive holds the integration state only, so such a Sim raises
    ValueError before anything is written.
    """
    layout = _layout(api)
    ids, steps = _axes(env_ids, periods, api.sim._data.nenv)
    rows = {**vars(state), **_wrapper(api)}
    _validate(api, rows, steps)
    stream = BytesIO()
    np.savez(stream, layout=layout, ids=ids, periods=steps, **rows)
    payload = stream.getvalue()
    save_state(api.sim, path)
    return _digest(path, payload) + payload


def restore_control_checkpoint(api, path, snapshot: bytes, *, env_ids, periods) -> ControlState:
    """Restore both records into an equivalent wrapper in requested ID order.

    Device cpu only, and the Sim must have no attached topics (see
    save_control_checkpoint); otherwise ValueError, and nothing changes.
    """
    layout = _layout(api)
    size = api.sim._data.nenv
    ids, steps = _axes(env_ids, periods, size)
    payload = snapshot[32:]
    if not payload or snapshot[:32] != _digest(path, payload):
        raise ValueError('damaged or mismatched control and physics archives')
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        if archive['layout'].item() != layout:
            raise ValueError('incompatible interface or action layout')
        saved, saved_steps = _axes(archive['ids'], archive['periods'], size)
        rows = {key: archive[key] for key in archive.files if key not in ('layout', 'ids', 'periods')}
    _validate(api, rows, saved_steps)
    order = np.empty(size, np.intp)
    order[np.argsort(ids)] = np.argsort(saved)
    if not np.array_equal(saved[order], ids) or not np.array_equal(saved_steps[order], steps):
        raise ValueError('environment or period mismatch')
    rows = {name: value[order] for name, value in rows.items()}
    staged = copy(api.sim)
    restore_state(staged, path)
    slots = np.arange(size)
    if not np.array_equal(order, slots):
        staged._data = state_branch(staged._data, order, slots, STATE_FIELDS)
        staged.forward()
    state = ControlState(**{key: rows[key] for key in ControlState.__annotations__})
    api.sim._data, api.sim._recorder = staged._data, staged._recorder
    if isinstance(api, GymBatch):
        api._elapsed = rows['elapsed']
    if isinstance(api, JointBackend):
        api._ctrl = rows['staged']
        api._frame = {key: rows[key] for key in ('qpos', 'qvel', 'time')}
    return state
