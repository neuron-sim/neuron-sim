"""sleep_impulse_memory in place of the island sleep decision of the sleep advance (island_sleep_update).

With ``Sleep(decision="impulse_memory", memory=SleepImpulseMemory(...), contacts=Q)`` an island's sleep is
decided by the decaying impulse memory of its bodies instead of their speeds. The impulse events are the
valid contact slots of the advance (``sleep_contact_*``): each slot counts once for each of its two
bodies, keyed by its contact id, with the magnitude of its applied point impulse
(``sleep_contact_impulse[..., :3]``). Body ids are the sleep body columns. The islands are those the
advance has just built (sleep_bridge); the sleeping bits and quiet times the operator inherits are the
advance's own, and an island that the advance wakes (wake requests, forces, attachments) is awake with
a zero clock whatever its memory. Extra state: ``sleep_memory_activity``, the remembered impulse of each
body.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.layout import FieldSpec


def fields(nbody):
    """The extra state of ``nbody`` sleep bodies: their remembered impulse."""
    return (FieldSpec('sleep_memory_activity', (nbody,), 'real', 'sleep_step', 'sleep_memory_activity'),)


def events(data):
    """Impulse events (E,2Q) of the contact slots: target body, source id, scalar impulse, validity."""
    target = np.concatenate((data.contact_body[..., 0], data.contact_body[..., 1]), axis=1)
    source = np.concatenate((data.contact_id, data.contact_id), axis=1)
    impulse = np.hypot.reduce(data.contact_impulse[..., :3], axis=-1)
    valid = np.concatenate((data.contact_valid, data.contact_valid), axis=1)
    return target, source, np.concatenate((impulse, impulse), axis=1), valid


def step(data, graph, dynamic, velocity, dt, *, decay_rate, single_limit, accumulated_limit, quiet_limit,
         sleep_duration, device):
    """Decision hook of the sleep step: (quiet_time, asleep, flags) and the memory to keep.

    The operator runs on the Sim's ``device`` (its NumPy reference on ``"cpu"``, its kernel on
    ``"simulator"``); ``History`` and ``SleepResult`` are field containers (the same fields in the kernel roles).
    """
    nenv, nbody = data.sleeping.shape
    body_id = np.broadcast_to(np.arange(nbody, dtype=np.int32), (nenv, nbody))
    history = ops.reference('sleep_impulse_memory', 'History')(
        body_id, data.memory_activity, data.quiet_time, data.sleeping)
    result = ops.run(
        'sleep_impulse_memory', body_id, graph.body_island, dynamic, *events(data), dt, decay_rate=decay_rate, single_limit=single_limit,
        accumulated_limit=accumulated_limit, quiet_limit=quiet_limit, sleep_duration=sleep_duration,
        history=history, reset=data.reset, device=device)
    woken = graph.wake & dynamic
    quiet = np.where(dynamic & ~woken, result.history.quiet_time, 0).astype(data.dtype)
    outcome = ops.reference('island_sleep_update', 'SleepResult')(
        quiet, result.history.asleep & dynamic & ~woken, data.flags)
    return outcome, {'memory_activity': result.history.activity.astype(data.memory_activity.dtype)}
