"""Binds the simulation's sensor readings to group_observation_stats: running statistics per environment group."""

from functools import lru_cache

import numpy as np

from neuron_sim import ops

NAME = 'group_observation_stats'
_LIMIT = np.iinfo(np.int32).max


@lru_cache(maxsize=32)
def _kernel(lanes, groups, channels, clip):
    return ops.build(NAME, G=lanes, groups=groups, channels=channels, clip=clip)


def run(obs, device, *, group_ids, count=None, mean=None, m2=None, ngroup=None, channels=None, **options):
    """Merge the current sensordata frame into the caller's per-group statistics and normalize it.

    ``group_ids`` gives one group per environment. ``channels`` selects sensordata columns (default
    all). ``count``, ``mean`` and ``m2`` are the ``(G, C)`` fields of the previous result; without
    them the statistics start at zero for ``ngroup`` groups (default the largest group id plus one).
    ``options`` are the keyword arguments of ``group_observation_stats`` (``mask``, ``frozen``,
    ``reset_ids``, ``clip``). Returns the ``StatsResult``; nothing is written to the simulation.

    The update runs on the simulation's ``device``: on ``"cpu"`` the NumPy reference, in the precision of the
    simulation; on ``"simulator"`` and ``"trainium"`` the operator's kernel, which reduces over the environment
    rows of the whole frame in one launch (``128 * G`` rows, ``G = ceil(nenv / 128)``), built once per width,
    group count, channel count and clip.
    """
    if channels is not None:
        obs = obs[:, np.asarray(channels)]
    given = [field is not None for field in (count, mean, m2)]
    if any(given) and not all(given):
        raise ValueError('group_observation_stats: pass count, mean and m2 together, or none of them')
    if not any(given):
        if ngroup is None:
            ngroup = int(np.max(group_ids, initial=-1)) + 1
        shape = (ngroup, obs.shape[1])
        count, mean, m2 = np.zeros(shape, np.int64), np.zeros(shape, obs.dtype), np.zeros(shape, obs.dtype)
    if device == 'reference':
        return ops.run(NAME, obs, group_ids, count, mean, m2, device=device, **options)
    return _launch(obs, group_ids, count, mean, m2, device, **options)


def _launch(obs, group_ids, count, mean, m2, device, *, mask=None, frozen=None, reset_ids=(), clip=None):
    """The kernel's update of one frame: the operator's checks, the frame packed as ``(128, G, 1, C)`` with
    masked-out padding rows, the state replicated per partition, one launch on ``device``."""
    from neuron_sim.runtime import executor
    from neuron_sim.sensors.observation.observation_stats.reference import StatsResult

    obs, count, mean, m2 = (np.asarray(value) for value in (obs, count, mean, m2))
    if obs.ndim != 2 or count.ndim != 2 or count.shape[1] != obs.shape[1] or not count.shape[0]:
        raise ValueError('expected obs (E, C) and count (G, C) with at least one group')
    if mean.shape != count.shape or m2.shape != count.shape:
        raise ValueError('mean and m2 must match count shape')
    if obs.dtype != np.float32 or mean.dtype != np.float32 or m2.dtype != np.float32:
        raise ValueError('expected float32 observations and statistics on the device')
    nenv, nchannel = obs.shape
    ngroup = len(count)
    group_ids, reset_ids = np.asarray(group_ids), np.asarray(reset_ids)
    if group_ids.shape != (nenv,) or reset_ids.ndim != 1:
        raise ValueError('expected one group id per environment and a vector of reset ids')
    for ids in (group_ids, reset_ids):
        if ids.size and (ids.dtype.kind not in 'iu' or np.any(ids < 0) or np.any(ids >= ngroup)):
            raise ValueError('group ids must be integers in range')
    frozen = np.zeros(ngroup, bool) if frozen is None else np.asarray(frozen)
    if frozen.shape != (ngroup,) or frozen.dtype != np.bool_:
        raise ValueError('frozen must be a boolean per group')
    mask = np.ones(obs.shape, bool) if mask is None else np.asarray(mask)
    if mask.shape == (nenv,):
        mask = np.broadcast_to(mask[:, None], obs.shape)
    if mask.shape != obs.shape:
        raise ValueError('mask must select rows or readings')
    if np.any(count < 0) or count.max(initial=0) + nenv > _LIMIT:
        raise ValueError(f'{NAME}: on the device the cumulative counts are int32; this frame would pass {_LIMIT}')
    reset = np.zeros(ngroup, bool)
    reset[reset_ids.astype(np.intp)] = True
    lanes = max(1, -(-nenv // 128))
    kernel = _kernel(lanes, ngroup, nchannel, None if clip is None else float(clip))

    def frame(values, dtype):
        packed = np.zeros((128 * lanes, values.shape[-1]), dtype)
        packed[:nenv] = values
        return packed.reshape(128, lanes, 1, -1)

    def replicate(values, dtype):
        return np.ascontiguousarray(np.broadcast_to(np.asarray(values, dtype), (128, 1, *np.shape(values))))

    args = (frame(obs, np.float32), frame(group_ids[:, None], np.int32), replicate(count, np.int32),
            replicate(mean, np.float32), replicate(m2, np.float32), frame(mask, np.int32),
            replicate(frozen[:, None], np.int32), replicate(reset[:, None], np.int32))
    # One launch reduces over every environment row of the frame, so the kernel is launched on its physical
    # batch (``ops.launch`` cuts ports into independent environments, which this kernel does not have).
    with executor.using(device) as scope:
        outputs = kernel.simulate_batch(*args)
    if device == 'trn' and not scope.launches:
        raise ops.DeviceUnavailable(f'{NAME}: device="trainium" was asked for but no kernel launch reached the device')
    total, center, squares, variance, normalized, valid, bad = (np.asarray(value) for value in outputs)

    def rows(value):
        return value.reshape(128 * lanes, -1)[:nenv]

    return StatsResult(total[0, 0].astype(count.dtype), center[0, 0], squares[0, 0], variance[0, 0],
                       rows(normalized), rows(valid).astype(bool), rows(bad)[:, 0].astype(bool))
