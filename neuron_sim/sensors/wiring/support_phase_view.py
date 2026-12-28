"""Gait phases of support ends from their normal loads: ``sim.query("support_phase_view", ...)``.

Binds the simulation's ``time``. The normal load of each end is the caller's ``normal_load``
``(nenv, ends)`` or, with ``geom_group`` (one end per group), the normal load per group on the support
plane from ``view_support_wrench`` over the current contacts (``ngroup``, ``capacity``, ``origin`` and
``quat`` as there). The caller carries the phase state: pass the previous result back as ``state``.
The phase update runs on the simulation's ``device``: on ``"cpu"`` the NumPy reference, in the precision of
the simulation; on ``"simulator"`` and ``"trainium"`` the operator's kernel, built once per end count, with the
frame, masks and the state packed as the kernel's stream does (``SupportStream.step``) and launched on its ports.
"""

from functools import lru_cache

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import view_support_wrench as support_wrench

NAME = 'support_phase_view'


@lru_cache(maxsize=32)
def _kernel(ends):
    return ops.build(NAME, ends)


def _ports(module, normal_load, time, high, low, min_duration, state, active, sampled, reset_ids):
    """The kernel's input ports for one frame, checked as the NumPy reference checks them."""
    shape = normal_load.shape
    nenv, ends = shape
    now = np.asarray(time, np.float32)
    if now.shape not in ((), (nenv,), shape) or not np.isfinite(now).all():
        raise ValueError('expected finite scalar, per-environment or per-end time')
    now = np.broadcast_to(now[:, None] if now.ndim == 1 else now, shape)
    limits = [np.asarray(value, np.float32) for value in (high, low, min_duration)]
    if any(value.shape not in ((), (ends,)) or not np.isfinite(value).all() for value in limits):
        raise ValueError('expected finite scalar or per-end limits')
    if np.any(limits[0] <= limits[1]) or np.any(limits[2] < 0):
        raise ValueError('expected high > low and nonnegative min_duration')
    active = np.ones(nenv, bool) if active is None else np.asarray(active)
    sampled = np.ones(shape, bool) if sampled is None else np.asarray(sampled)
    if active.shape != (nenv,) or active.dtype != np.bool_ or sampled.shape != shape or sampled.dtype != np.bool_:
        raise ValueError('expected boolean active rows and sampled ends')
    if not np.isfinite(normal_load[active[:, None] & sampled]).all():
        raise ValueError('nonfinite load at a sampled end')
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('expected integer reset_ids')
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError('reset_ids outside batch')
    reset = np.zeros(nenv, bool)
    reset[ids.astype(np.intp)] = True
    history = np.zeros((nenv, len(module.REAL), ends), np.float32)
    flags = np.zeros((nenv, len(module.BITS), ends), np.int32)
    if state is not None:
        for name, value in state._asdict().items():
            bit = name in module.BITS
            if value.shape != shape or value.dtype != (np.bool_ if bit else np.float32):
                raise ValueError(f'incompatible state field: {name}')
            if bit:
                flags[:, module.BITS.index(name)] = value
            else:
                history[:, module.REAL.index(name)] = value
        if np.any(state.initialized & (now < state.last_time) & ~reset[:, None]):
            raise ValueError('time moved backwards without reset')
    frame = np.stack([normal_load, now, *(np.broadcast_to(value, shape) for value in limits)], axis=1)
    masks = np.stack([np.broadcast_to(active[:, None], shape), sampled, np.broadcast_to(reset[:, None], shape)],
                     axis=1).astype(np.int32)
    return {'frame': frame, 'masks': masks, 'history': history, 'flags': flags}


def run(sim, time, device, *, high, low, min_duration=0, state=None, active=None, sampled=None, reset_ids=(),
        normal_load=None, geom_group=None, ngroup=None, capacity=None, origin=None, quat=None):
    """Advance the support phases by the current frame and return ``SupportPhase``; nothing is written.

    ``high``, ``low``, ``min_duration``, ``state``, ``active``, ``sampled`` and ``reset_ids`` are those of
    the operator; give ``normal_load`` or ``geom_group``, not both.
    """
    if (normal_load is None) == (geom_group is None):
        raise ValueError(f'{NAME}: give normal_load or geom_group (the current contacts), not both')
    if normal_load is None:
        normal_load = support_wrench.run(sim, device, geom_group=geom_group, ngroup=ngroup, capacity=capacity,
                                         origin=origin, quat=quat).normal_load
    normal_load = np.ascontiguousarray(np.asarray(normal_load, time.dtype))
    if device == 'reference':
        return ops.run(NAME, normal_load, time, high, low, min_duration, state=state, active=active,
                       sampled=sampled, reset_ids=reset_ids, device=device)
    if normal_load.ndim != 2 or normal_load.dtype != np.float32:
        raise ValueError('expected a float32 load matrix')
    module = ops.locate(NAME, 'kernel')
    nenv, ends = normal_load.shape
    ports = _ports(module, normal_load, time, high, low, min_duration, state, active, sampled, reset_ids)
    tiles = ops.launch(_kernel(int(ends)), device=device, **ports)
    history = np.asarray(tiles['next_history']).reshape(nenv, len(module.REAL), ends)
    flags = np.asarray(tiles['next_flags']).reshape(nenv, len(module.BITS), ends)
    values = {name: history[:, index].copy() for index, name in enumerate(module.REAL)}
    values.update({name: flags[:, index].astype(bool) for index, name in enumerate(module.BITS)})
    return module.SupportPhase(**values)
