"""Cross-check backend checkpoints after a physics step, before the next sample."""

from typing import NamedTuple

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.io.archive.archive_episode_boundary import EpisodeBoundary

OPERATOR = Operator(
    name="backend_resume_validation",
    summary="Validate a saved action cursor and episode against committed controls and return the resume phase.",
    reference=(),
    kernel=(),
    static=(),
    host=("ResumePlan", "validate_backend_resume"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


class ResumePlan(NamedTuple):
    phase: np.ndarray
    sample_in: np.ndarray
    reinitialize: np.ndarray


def _counts(name, values, size, *, shared=False):
    array = np.asarray(values)
    if shared and array.ndim == 0:
        array = np.broadcast_to(array, (size,))
    if (array.shape != (size,) or array.dtype.kind not in 'iu' or np.any(array < 0)
            or np.any(array > np.iinfo(np.int64).max)):
        raise ValueError(f'invalid {name}')
    return array.astype(np.int64, copy=False)


def validate_backend_resume(cursor, episode, *, ctrl, physical_step, episode_start, consumed_at_start,
                            action_env_id, action_generation, saved_period, period):
    """Validate an ActionCursor and EpisodeBoundary.save() without touching live state.

    Commit one episode step per physics step. Supply the committed Sim ctrl, not
    staged controls. The caller records the cursor's owners, period and the
    completed-step and consumed-action counters at the start of each episode.
    Only periods may be shared scalars. Counters may be local (zero baselines).

    phase is the zero-based phase of the next substep. sample_in counts further
    held substeps before sampling. Reinitialize the hold for pending ends (reset
    physics first) and empty episodes; both start at phase zero. An expired
    cursor at an ordinary period boundary needs a sample, not a reset.
    """
    current = episode['current']
    EpisodeBoundary(current['observation']).restore(episode)
    size = len(current)
    owners = _counts('action_env_id', action_env_id, size)
    generation = _counts('action_generation', action_generation, size)
    if not np.array_equal(owners, current['env_id']) or not np.array_equal(generation, current['generation']):
        raise ValueError('action owner does not match episode')

    periods = _counts('period', period, size, shared=True)
    saved = _counts('saved_period', saved_period, size, shared=True)
    if np.any(periods == 0) or not np.array_equal(saved, periods):
        raise ValueError('incompatible control period')
    steps = _counts('physical_step', physical_step, size)
    start = _counts('episode_start', episode_start, size)
    length = current['step']
    if not np.array_equal(steps - start, length):
        raise ValueError('physical step does not match episode')

    consumed = _counts('consumed', cursor.consumed, size)
    initial = _counts('consumed_at_start', consumed_at_start, size)
    remaining = _counts('remaining', cursor.remaining, size)
    cycles, phase = np.divmod(length, periods)
    if not np.array_equal(consumed - initial, cycles + (phase != 0)):
        raise ValueError('inconsistent action consumption')
    if not np.array_equal(remaining, (-phase) % periods):
        raise ValueError('inconsistent action lifetime')

    held = np.asarray(cursor.held)
    ctrl = np.asarray(ctrl)
    if (ctrl.ndim != 2 or len(ctrl) != size or ctrl.dtype not in (np.float32, np.float64)
            or held.shape != ctrl.shape or held.dtype != ctrl.dtype
            or not np.isfinite(ctrl).all() or not np.isfinite(held).all()):
        raise ValueError('invalid control batch')
    active = length != 0
    if not np.array_equal(held[active], ctrl[active]):
        raise ValueError('held action differs from committed ctrl')

    reset = current['pending_reset'] | ~active
    phase[reset] = 0
    return ResumePlan(phase, np.where(reset, 0, remaining), reset)
