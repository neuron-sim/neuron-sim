"""Single-writer GymBatch checkpoints at completed step and reset boundaries."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from neuron_sim.errors import InvalidArgumentError
from neuron_sim.ops.operator import Operator
from neuron_sim.io.checkpoint import checkpoint_step_extension
from neuron_sim.io.archive.archive_restore_transaction import _identities, _rows
from neuron_sim.envs.gym_episode_events import EpisodeEnd
from neuron_sim.envs.gym_transition_binding import StepTicket
from neuron_sim.io.state.state_branch.reference import _ids
from neuron_sim.state import _stale_frames

OPERATOR = Operator(
    name="checkpoint_episode_payload",
    summary="Episode counters and step tickets of a GymBatch saved and restored by identity with its physics state.",
    reference=(),
    kernel=(),
    static=(),
    host=("EpisodePosition", "EpisodeCheckpoint"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class EpisodePosition:
    env_id: int
    generation: int = 0
    completed_frames: int = 0
    elapsed_steps: int = 0
    end_step: int = 0
    terminated: bool = False
    truncated: bool = False

    @property
    def pending_reset(self):
        return self.end_step != 0

    def advance(self, terminated, truncated):
        elapsed = self.elapsed_steps + 1
        if self.pending_reset:
            terminated, truncated = self.terminated, self.truncated
        end = self.end_step or (elapsed if terminated or truncated else 0)
        return EpisodePosition(self.env_id, self.generation, self.completed_frames + 1,
                               elapsed, end, terminated, truncated)


def _decode_row(record, limit):
    if not isinstance(record, dict) or record.keys() != EpisodePosition.__dataclass_fields__.keys():
        raise ValueError('invalid episode fields')
    row = EpisodePosition(**record)
    counters = (row.generation, row.completed_frames, row.elapsed_steps, row.end_step)
    if any(type(value) is not int or value < 0 for value in counters) or not (
        row.end_step <= row.elapsed_steps <= min(row.completed_frames, np.iinfo(np.int64).max)
    ):
        raise ValueError('invalid episode counters')
    if type(row.terminated) is not bool or type(row.truncated) is not bool or (
        row.pending_reset != (row.terminated or row.truncated)
    ):
        raise ValueError('invalid episode end')
    if row.truncated != (row.end_step == limit):
        raise ValueError('inconsistent time limit')
    if limit is not None and row.elapsed_steps >= limit and not 0 < row.end_step <= limit:
        raise ValueError('inconsistent time limit')
    return row


class EpisodeCheckpoint:
    """Wrap a fresh GymBatch. Route all steps and resets through this adapter.

    Pass next_action captured when preparing the action or reset. Tickets are
    local to a branch. As in GymBatch, delayed resets allow further physics in
    the same generation; raw flags may repeat but info['ends'] never does.

    The batch must reset only through this adapter: a GymBatch built with
    autoreset=True restarts rows inside its own step, which the episode
    counters would not see, so it is refused (InvalidArgumentError, also a
    ValueError).
    """

    def __init__(self, batch, *, env_ids=None):
        if getattr(batch, '_autoreset', False):
            raise InvalidArgumentError('EpisodeCheckpoint needs explicit resets; build the GymBatch with '
                                       'autoreset=False and reset finished rows through EpisodeCheckpoint.reset')
        ids = _identities(range(batch.nenv) if env_ids is None else env_ids)
        if len(ids) != batch.nenv or batch._elapsed.any():
            raise ValueError('expected one identity per fresh environment')
        self.batch = batch
        self._limit = None if batch._limit is None else int(batch._limit)
        self._positions = tuple(EpisodePosition(identity) for identity in ids)
        self._tickets = tuple(self._ticket(row) for row in self._positions)

    @staticmethod
    def _ticket(row):
        return StepTicket(row.env_id, row.generation, row.elapsed_steps + 1)

    @property
    def positions(self):
        return self._positions

    @property
    def next_action(self):
        return self._tickets

    def _check(self, tickets):
        tickets = tuple(tickets)
        if len(tickets) != len(self._tickets) or any(
            given is not current for given, current in zip(tickets, self._tickets, strict=True)
        ):
            raise ValueError('stale or foreign episode tickets')

    def step(self, action, *, tickets):
        self._check(tickets)
        if any(row.elapsed_steps == np.iinfo(np.int64).max for row in self.positions):
            raise OverflowError('elapsed_steps exhausted')
        result = self.batch.step(action)
        _, _, terminated, truncated, info = result
        self._positions = tuple(
            row.advance(bool(done), bool(timeout))
            for row, done, timeout in zip(self.positions, terminated, truncated, strict=True)
        )
        self._tickets = tuple(self._ticket(row) for row in self.positions)
        info['ends'] = tuple(
            EpisodeEnd(row.env_id, row.generation, row.end_step, row.terminated, row.truncated, False)
            for row in self.positions if row.end_step == row.elapsed_steps
        )
        return result

    def _replace(self, updates):
        positions, tickets = list(self.positions), list(self.next_action)
        for index, row in updates.items():
            positions[index] = row
            tickets[index] = self._ticket(row)
            self.batch._elapsed[index] = row.elapsed_steps
        self._positions, self._tickets = tuple(positions), tuple(tickets)

    def reset(self, env_ids=None, *, tickets, **kwargs):
        """Use GymBatch row indices, not persistent identities, for reset."""
        self._check(tickets)
        ids = np.arange(self.batch.nenv) if env_ids is None else _ids(env_ids, self.batch.nenv)
        result = self.batch.reset(ids, **kwargs)
        updates = {}
        for index in ids:
            row = self.positions[index]
            updates[index] = EpisodePosition(row.env_id, row.generation + 1, row.completed_frames)
        self._replace(updates)
        return result

    def save(self, path):
        header = json.dumps(dict(version=1, limit=self._limit, rows=[asdict(row) for row in self.positions]))
        with TemporaryDirectory() as directory:
            state = Path(directory) / 'state'
            checkpoint_step_extension.save_state(self.batch.sim, state, env_ids=[row.env_id for row in self.positions])
            payload = header.encode() + b'\n' + state.read_bytes()
        Path(path).write_bytes(sha256(payload).digest() + payload)

    def restore(self, path, *, selected=None):
        """Restore selected target rows by identity without step, reset or callbacks."""
        archive = Path(path).read_bytes()
        payload = archive[32:]
        if sha256(payload).digest() != archive[:32]:
            raise ValueError('corrupt episode checkpoint')
        line, _, state = payload.partition(b'\n')
        header = json.loads(line)
        if not isinstance(header, dict) or not isinstance(header.get('rows'), list):
            raise ValueError('invalid episode header')
        if json.dumps(dict(version=1, limit=self._limit, rows=header['rows'])).encode() != line:
            raise ValueError('incompatible episode checkpoint')
        rows = [_decode_row(record, self._limit) for record in header['rows']]
        ids = [row.env_id for row in rows]
        targets = [row.env_id for row in self.positions]
        _, source, destination = _rows(self.batch.nenv, targets, ids, selected)
        physical = json.loads(state.partition(b'\n')[0])
        if not isinstance(physical, dict) or physical.get('env_ids') != ids:
            raise ValueError('episode and physics identities differ')
        updates = {dst: rows[src] for src, dst in zip(source, destination, strict=True)}
        with TemporaryDirectory() as directory:
            snapshot = Path(directory) / 'state'
            snapshot.write_bytes(state)
            checkpoint_step_extension.restore_state(self.batch.sim, snapshot, env_ids=targets, selected=selected)
        _stale_frames(self.batch.sim, selected)
        self.batch.sim._restored_hooks(selected)
        self._replace(updates)
