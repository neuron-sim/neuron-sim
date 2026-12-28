"""sleep_hysteresis in place of the island sleep decision of the sleep advance (island_sleep_update).

With ``Sleep(decision="hysteresis", hysteresis=SleepHysteresis(...))`` each frame stores, per island,
the largest body activity in a ring of the last ``capacity`` frames; an island falls asleep when the
duration-weighted mean of the ring has stayed at or below ``enter_threshold`` for ``sleep_duration``
and wakes when it has stayed at or above ``exit_threshold`` for ``exit_duration``. A body's activity
is its speed relative to the advance's thresholds, max(|v| / linear_threshold, |w| / angular_threshold),
so an activity of 1 is a body at the speed test's limit. The islands are those the advance has just
built (sleep_bridge), and its wake requests, forces and attachments still wake an island. The quiet
time kept is the time the ring has qualified. Extra state: ``sleep_ring_*``, the operator's
HysteresisState per body.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.layout import FieldSpec

_NAMES = ('island', 'samples', 'durations', 'head', 'count', 'elapsed', 'asleep')


def fields(nbody, capacity):
    """The extra state of ``nbody`` sleep bodies with rings of ``capacity`` frames."""
    kinds = dict(island=('int', (nbody,)), samples=('real', (nbody, capacity)),
                 durations=('real', (nbody, capacity)), head=('int', (nbody,)), count=('int', (nbody,)),
                 elapsed=('real', (nbody,)), asleep=('bool', (nbody,)))
    return tuple(FieldSpec(f'sleep_ring_{name}', kinds[name][1], kinds[name][0], 'sleep_step',
                           f'sleep_ring_{name}', zero=-1 if name == 'island' else 0) for name in _NAMES)


def step(data, graph, dynamic, velocity, dt, *, linear_threshold, angular_threshold, enter_threshold,
         exit_threshold, enter_duration, exit_duration, device):
    """Decision hook of the sleep step: (quiet_time, asleep, flags) and the ring to keep.

    The operator runs on the Sim's ``device`` (its NumPy reference on ``"cpu"``, its kernel on
    ``"simulator"``); ``HysteresisState`` and ``SleepResult`` are field containers (the same fields in the
    kernel roles).
    """
    linear = np.hypot.reduce(velocity[..., :3], axis=-1) / data.dtype.type(linear_threshold)
    angular = np.hypot.reduce(velocity[..., 3:], axis=-1) / data.dtype.type(angular_threshold)
    activity = np.where(dynamic, np.maximum(linear, angular), 0).astype(data.dtype)
    state = ops.reference('sleep_hysteresis', 'HysteresisState')(
        *(getattr(data, f'ring_{name}') for name in _NAMES))
    result = ops.run(
        'sleep_hysteresis', state, graph.body_island, activity, dt, enter_threshold, exit_threshold, enter_duration, exit_duration,
        graph.wake, reset=data.reset, flags=data.flags, device=device)
    kept = result.state
    outcome = ops.reference('island_sleep_update', 'SleepResult')(
        np.where(dynamic, kept.elapsed, 0).astype(data.dtype), kept.asleep & dynamic, result.flags)
    ring = {f'ring_{name}': np.asarray(value).astype(getattr(data, f'ring_{name}').dtype)
            for name, value in zip(_NAMES, kept, strict=True)}
    return outcome, ring
