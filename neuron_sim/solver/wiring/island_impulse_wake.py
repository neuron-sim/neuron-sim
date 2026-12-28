"""island_impulse_wake before each step: wake sleeping islands that contact impulses would set moving.

Needs ``Sleep(contacts=Q)``. The impulses are the advance's contact slots (``sleep_contact_body``,
``_arm``, ``_frame``, ``_id``, ``_valid``, ``_impulse``, in the conventions of the PGS contact solve),
written by the caller. island_impulse_wake sums each body's wrench, and a body whose velocity change
exceeds the constant ``linear_threshold`` or ``angular_threshold`` wakes every body linked to it by
last frame's islands (``body_island``), the valid contacts and the valid sleep edges. The woken
bodies get a wake request and a zero quiet time; the sleep advance then commits the transition.
"""

from neuron_sim import ops


def entry(body_island, fixed, quiet_time, sleeping, inv_mass, inv_inertia, body, arm, frame, contact_id, valid,
          impulse, edges, edge_valid, wake_request, device, *, linear_threshold, angular_threshold):
    """Before-step glue: the wake requests and quiet times after the impulses, from the operator on the Sim's
    ``device`` (its NumPy reference on ``"cpu"``, its kernel on ``"simulator"``)."""
    result = ops.run(
        'island_impulse_wake', body_island, ~fixed, quiet_time, sleeping, inv_mass, inv_inertia, body, arm, frame, contact_id, valid,
        impulse, linear_threshold, angular_threshold, edges=edges, edge_valid=edge_valid, device=device)
    return dict(wake_request=wake_request | result.wake, quiet_time=result.quiet_time)
