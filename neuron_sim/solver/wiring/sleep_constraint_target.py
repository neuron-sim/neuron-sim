"""sleep_constraint_target before each step: wake the islands whose constraint targets changed.

Needs ``Sleep(targets=T)``. The targets are the advance's slots ``sleep_target_id``, ``_body`` (sleep
body pair, -1 for a fixed end), ``_position``, ``_velocity`` and ``_enabled``, written by the caller;
``sleep_target_history_*`` holds the targets of the last call (none at first). A new, removed,
rebound or changed target wakes the bodies of its ends and every body linked to them by the valid
sleep edges; they get a wake request and a zero quiet time, and the history takes the current targets.
"""

from neuron_sim import ops


def entry(body_island, quiet_time, sleeping, edges, valid, wake_request, target_id, target_body, target_position,
          target_velocity, target_enabled, history_id, history_body, history_position, history_velocity,
          history_enabled, device):
    """Before-step glue: the wake requests, quiet times and the committed target history.

    The operator runs on the Sim's ``device``: its NumPy reference on ``"cpu"``, its kernel on
    ``"simulator"``; ``ConstraintTargets`` is the input container both take.
    """
    targets = ops.reference('sleep_constraint_target', 'ConstraintTargets')
    result = ops.run(
        'sleep_constraint_target', targets(target_id, target_body, target_position, target_velocity, target_enabled),
        targets(history_id, history_body, history_position, history_velocity, history_enabled),
        body_island, quiet_time, sleeping, edges, valid, device=device)
    kept = result.history
    return dict(wake_request=wake_request | result.wake, quiet_time=result.quiet_time,
                history_id=kept.constraint_id, history_body=kept.body, history_position=kept.position,
                history_velocity=kept.velocity, history_enabled=kept.enabled)
