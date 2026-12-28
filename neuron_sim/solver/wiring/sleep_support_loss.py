"""sleep_support_loss before each step: wake sleepers whose load path to a fixed body disappeared.

Needs ``Sleep(contacts=Q)``. The contacts are the advance's contact slots (``sleep_contact_id``,
``_body``, ``_valid``, ``_normal``, ``_force``), written by the caller; the fixed roots are the sleep
bodies marked ``fixed``. A contact bears load when its normal is more than ``min_alignment`` along the
constant ``up`` (unit, (3,) or (nenv, 3)) and its normal force exceeds ``min_force``. The load paths of
the last frame are kept as ``sleep_support_contact_id``, ``sleep_support_edges`` and
``sleep_support_valid`` (no path before the first call, so the first call only records them). A
sleeping body whose last path disappeared gets a wake request and a zero quiet time; the sleep
advance then wakes its island.
"""

import numpy as np

from neuron_sim import ops


def entry(fixed, sleeping, quiet_time, wake_request, contact_id, body, valid, normal, force, support_contact_id,
          support_edges, support_valid, device, *, up, min_alignment, min_force):
    """Before-step glue: the wake requests, quiet times and support history after the comparison.

    The operator runs on the Sim's ``device``: its NumPy reference on ``"cpu"``, its kernel on
    ``"simulator"``; ``SupportHistory`` is the history container both take (the same fields in the kernel role).
    """
    direction = np.broadcast_to(np.asarray(up, dtype=quiet_time.dtype), (fixed.shape[0], 3)).copy()
    previous = ops.reference('sleep_support_loss', 'SupportHistory')(support_contact_id, support_edges, support_valid)
    result = ops.run(
        'sleep_support_loss', fixed, sleeping, quiet_time, contact_id, body, valid, normal, force, direction, previous,
        min_alignment=min_alignment, min_force=min_force, device=device)
    kept = result.history
    return dict(wake_request=wake_request | result.wake, quiet_time=result.quiet_time,
                support_contact_id=kept.contact_id.astype(support_contact_id.dtype),
                support_edges=kept.edges.astype(support_edges.dtype), support_valid=kept.valid)
