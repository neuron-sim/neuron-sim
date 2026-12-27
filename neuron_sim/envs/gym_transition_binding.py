"""Host-side matching of Gym action, physics completion and transition rows."""

from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="gym_transition_binding",
    summary="Ticketed matching of Gym action rows, physics completion and published transition rows.",
    reference=(),
    kernel=(),
    static=(),
    host=("StepTicket", "GymTransitionBinding"),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True, eq=False, slots=True)
class StepTicket:
    """Pass this exact object through both producers, not just its counters."""

    env_id: int
    episode: int
    elapsed_steps: int


def _array(value, shape, dtype, name):
    if not isinstance(value, np.ndarray) or value.dtype != dtype or value.shape != shape:
        raise ValueError(f'{name} must be a {np.dtype(dtype)} array of shape {shape}')
    return value


def _tickets(tickets, available):
    rows = tuple(tickets)
    if any(ticket not in available for ticket in rows):
        raise ValueError('unknown, stale or out-of-phase ticket')
    if len({ticket.env_id for ticket in rows}) != len(rows):
        raise ValueError('duplicate environment')
    return rows


class GymTransitionBinding:
    """One serial coordinator per fresh GymBatch. All payloads follow ticket order.

    Only a successful completion releases the environment for another action.
    Publish and take may lag behind physics. Explicit reset cancels unpublished
    work; already published snapshots remain collectible by their original tickets.
    """

    def __init__(self, nenv, action_width):
        for size in (nenv, action_width):
            if isinstance(size, bool) or not isinstance(size, Integral):
                raise TypeError('expected integer dimensions')
        if nenv <= 0 or action_width < 0:
            raise ValueError('invalid batch dimensions')
        self._width = int(action_width)
        self._episode = [0] * int(nenv)
        self._elapsed = [0] * int(nenv)
        self._pending = {}
        self._completed = set()
        self._ready = {}

    def _ids(self, env_ids):
        size = len(self._episode)
        if env_ids is None:
            return range(size)
        ids = np.asarray(env_ids)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
            raise TypeError('expected one-dimensional integer env_ids')
        if np.any(ids < 0) or np.any(ids >= size) or len(set(ids)) != len(ids):
            raise ValueError('expected unique env_ids in range')
        return ids.tolist()

    def submit(self, action, *, env_ids=None):
        """Snapshot compact action rows and issue one ticket per selected ID."""
        ids = self._ids(env_ids)
        _array(action, (len(ids), self._width), np.float32, 'action')
        busy = {ticket.env_id for ticket in self._pending}
        if not busy.isdisjoint(ids):
            raise ValueError('action still pending')
        tickets = tuple(StepTicket(env, self._episode[env], self._elapsed[env] + 1) for env in ids)
        self._pending.update(zip(tickets, action.copy(), strict=True))
        return tickets

    def complete(self, tickets, ctrl, *, completed):
        """Match applied controls for finished rows. False rows remain pending."""
        rows = _tickets(tickets, self._pending)
        _array(ctrl, (len(rows), self._width), np.float32, 'ctrl')
        _array(completed, (len(rows),), bool, 'completed')
        finished = []
        for ticket, applied, done in zip(rows, ctrl, completed, strict=True):
            if not done:
                continue
            if not np.array_equal(applied, self._pending[ticket], equal_nan=True):
                raise ValueError('ctrl differs from submitted action')
            finished.append(ticket)
        for ticket in finished:
            del self._pending[ticket]
            self._elapsed[ticket.env_id] = ticket.elapsed_steps
        self._completed.update(finished)

    def publish(self, tickets, step):
        """Capture a GymBatch.step tuple tagged at its source, before buffer reuse."""
        rows = _tickets(tickets, self._completed)
        count = len(rows)
        obs, reward, terminated, truncated, info = step
        if not isinstance(obs, np.ndarray) or obs.shape[:1] != (count,):
            raise ValueError('invalid observation environment axis')
        _array(reward, (count,), np.float32, 'reward')
        _array(terminated, (count,), bool, 'terminated')
        _array(truncated, (count,), bool, 'truncated')
        elapsed = _array(info['elapsed_steps'], (count,), np.int64, 'elapsed_steps')
        if any(ticket.elapsed_steps != value for ticket, value in zip(rows, elapsed, strict=True)):
            raise ValueError('elapsed_steps does not match ticket')
        snapshots = {ticket: (deepcopy(obs[index:index + 1]), reward[index], terminated[index],
                              truncated[index], elapsed[index]) for index, ticket in enumerate(rows)}
        self._ready.update(snapshots)
        self._completed.difference_update(rows)

    def take(self, tickets):
        """Consume a nonempty selection once, in requested order, as a Gym step."""
        rows = _tickets(tickets, self._ready)
        if not rows:
            raise ValueError('no tickets requested')
        obs, reward, terminated, truncated, elapsed = zip(*(self._ready[ticket] for ticket in rows), strict=True)
        result = (np.concatenate(obs, casting='no'), np.asarray(reward), np.asarray(terminated),
                  np.asarray(truncated), {'elapsed_steps': np.asarray(elapsed)})
        for ticket in rows:
            del self._ready[ticket]
        return result

    def reset(self, env_ids=None):
        """Notify the coordinator after a successful explicit environment reset."""
        ids = set(self._ids(env_ids))
        for env in ids:
            self._episode[env] += 1
            self._elapsed[env] = 0
        for ticket in tuple(self._pending):
            if ticket.env_id in ids:
                del self._pending[ticket]
        self._completed = {ticket for ticket in self._completed if ticket.env_id not in ids}
