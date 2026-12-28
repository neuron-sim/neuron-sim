"""sleep_gravity_change before each step: wake the islands whose gravity load changed.

Needs ``Sleep(gravity=True)``: the gravity field of each environment is the advance's state
``sleep_gravity`` (initially the model's gravity; write it to change the field) and
``sleep_previous_gravity`` is the field of the last call. Each body's load is its mass (1 / inv_mass;
fixed and massless bodies carry none) times the field. A changed load wakes the island of its body
(last frame's islands and the valid sleep edges): the woken bodies get a wake request, a zero quiet time
and a zero solver seed, and the bodies leaving sleep lose their stale velocity. ``sleep_load`` keeps the
load of the current field. Environments being reset are left unchanged and keep their previous field.
"""

import numpy as np

from neuron_sim import ops


def entry(xpos, xquat, qvel, qacc_warmstart, sleeping, quiet_time, body_island, edges, valid, inv_mass, fixed, reset,
          wake_request, gravity, previous_gravity, device):
    """Before-step glue: the woken bodies' velocities, seeds, wake requests and the kept field and loads.

    The operator runs on the Sim's ``device``: its NumPy reference on ``"cpu"``, its kernel on
    ``"simulator"``; ``SleepState`` is the field container both take.
    """
    state = ops.reference('sleep_commit', 'SleepState')(xpos, xquat, qvel, qacc_warmstart, sleeping)
    mass = np.divide(1, inv_mass, out=np.zeros_like(inv_mass), where=inv_mass > 0)
    result = ops.run(
        'sleep_gravity_change', state, quiet_time, body_island, edges, valid, mass, previous_gravity, gravity, fixed=fixed,
        selected=~reset, device=device)
    return dict(qvel=result.state.qvel, qacc_warmstart=result.state.qacc_warmstart, quiet_time=result.quiet_time,
                wake_request=wake_request | result.wake,
                previous_gravity=np.where(reset[:, None], previous_gravity, gravity), load=result.load)
