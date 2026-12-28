"""Control-period companions to physical checkpoints, between external ticks."""

import json
from io import BytesIO

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.io.checkpoint import checkpoint_step_extension
from neuron_sim.envs.control_checkpoint import _axes, _digest, _layout, _wrapper
from neuron_sim.envs.backend_control_cycle import CycleState, BackendControlCycle, ObservationSelection
from neuron_sim.envs.joint_backend import JointBackend
from neuron_sim.state import _stale_frames

OPERATOR = Operator(
    name="checkpoint_control_phase",
    summary="Save and restore the control-period state and last published observation beside a physics checkpoint.",
    reference=(),
    kernel=(),
    static=(),
    host=("ControlPhase", "restore_control_phase"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


class ControlPhase:
    """Pair begin_step and finish_step around one real interface step.

    Action indices are zero-based per row and span resets. Pass terminal only
    for rows ending an episode, before resetting them externally. A
    publication belongs to the finishing action, never the reset frame.
    published_step == 0 means no publication yet. Gym episode counters and
    action sources are separate caller responsibilities.
    """

    def __init__(self, api, periods):
        self.api = api
        self._layout = _layout(api)
        self._held = np.zeros_like(api.sim.read('ctrl')['ctrl'])
        size = len(self._held)
        self._cycle = BackendControlCycle(size, periods)
        self.steps = 0
        self.selection = ObservationSelection(np.zeros(size, bool), np.zeros(size, bool))
        self.published_step = np.zeros(size, np.int64)
        self.published_action = np.full(size, -1, np.int64)
        self.observation = None

    @property
    def state(self):
        return self._cycle.export_state()

    @property
    def held(self):
        return self._held.copy()

    @property
    def due(self):
        """Return (rows, next action indices); an empty selection needs no sampling."""
        rows = self._cycle.due
        return rows, self.state.consumed[rows]

    def begin_step(self, actions=None):
        """Supply only due rows in actuator order; return the full held batch."""
        rows, indices = self.due
        if actions is None and not rows.size:
            actions = self._held[:0]
        if (not isinstance(actions, np.ndarray) or actions.dtype != self._held.dtype
                or actions.shape != (len(rows), self._held.shape[1])):
            raise ValueError('expected one float32 control vector per due row')
        self._cycle.begin_step(indices)
        self._held[rows] = actions
        return self.held

    def finish_step(self, observation, terminal=None):
        """Freeze only completed or interrupted rows of the post-step frame."""
        obs = np.asarray(observation)
        if obs.shape[:1] != self.published_step.shape or obs.dtype.kind not in 'biuf':
            raise ValueError('expected a numeric observation batch')
        if self.observation is not None and (obs.shape != self.observation.shape
                                             or obs.dtype != self.observation.dtype):
            raise ValueError('observation layout changed')
        self.selection = self._cycle.finish_step(terminal)
        self.steps += 1
        if self.observation is None:
            self.observation = np.zeros_like(obs)
        mask = self.selection.publish
        self.observation[mask] = obs[mask]
        self.published_step[mask] = self.steps
        self.published_action[mask] = self.state.consumed[mask] - 1
        return self.selection

    def _fields(self):
        return dict(**vars(self.state), **vars(self.selection), ctrl=self._held,
                    published_step=self.published_step, published_action=self.published_action)

    def save(self, path, *, env_ids=None) -> bytes:
        """Save physics to path; keep the returned companion bytes alongside it."""
        fields = self._fields()
        if isinstance(self.api, JointBackend):
            fields.update(_wrapper(self.api))
        size = len(self._held)
        ids, _ = _axes(np.arange(size) if env_ids is None else env_ids, fields['periods'], size)
        if self.steps:
            fields['observation'] = self.observation
        stream = BytesIO()
        np.savez(stream, layout=self._layout, ids=ids, steps=self.steps, **fields)
        payload = stream.getvalue()
        checkpoint_step_extension.save_state(self.api.sim, path, env_ids=ids)
        return _digest(path, payload) + payload


def _same_interface(saved, target):
    source = json.loads(saved)
    destination = json.loads(target)
    if source == destination:
        return True
    if (source[1] == destination[1] or source[0] != destination[0] or source[2] != destination[2]
            or source[1] not in ('GymBatch', 'Scene', 'JointBackend')):
        raise ValueError('incompatible interface layout')
    for layout in (source, destination):
        if layout[1] == 'GymBatch' and layout[4] is not None:
            raise ValueError('cannot migrate a GymBatch episode limit')
    return False


def _check_boundary(phase):
    state = phase.state
    active = state.remaining > 0
    elapsed = np.where(active, state.periods - state.remaining, 0)
    if (phase.steps < 0 or np.any(phase.published_step < 0)
            or np.any(phase.published_step != phase.steps - elapsed)
            or np.any(phase.selection.publish != (~active & (phase.steps > 0)))
            or np.any(state.held != np.where(active, state.consumed - 1, -1))
            or np.any(phase.published_action != state.consumed - 1 - active)
            or np.any((phase.published_step == 0) != (phase.published_action == -1))):
        raise ValueError('inconsistent control phase boundary')


def restore_control_phase(api, path, snapshot: bytes, periods, *, env_ids=None) -> ControlPhase:
    """Rebind by identity without sampling or stepping, in Sim actuator order.

    Keep the same observation convention across wrappers. JointBackend-to-JointBackend
    retains the staged control and last refresh; entering JointBackend from another
    wrapper seeds its cache from physics, not the control publication ledger.
    """
    payload = snapshot[32:]
    if not payload or snapshot[:32] != _digest(path, payload):
        raise ValueError('damaged or mismatched control phase and physics')
    phase = ControlPhase(api, periods)
    size = len(phase.published_step)
    ids, _ = _axes(np.arange(size) if env_ids is None else env_ids, periods, size)
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        same = _same_interface(archive['layout'].item(), phase._layout)
        saved, _ = _axes(archive['ids'], archive['periods'], size)
        order = np.empty(size, np.intp)
        order[np.argsort(ids)] = np.argsort(saved)
        if not np.array_equal(saved[order], ids):
            raise ValueError('environment mismatch')
        fields = {}
        templates = phase._fields()
        if same and isinstance(api, JointBackend):
            templates.update(_wrapper(api))
        for name, template in templates.items():
            value = archive[name]
            if value.shape != template.shape or value.dtype != template.dtype:
                raise ValueError(f'incompatible {name} layout')
            fields[name] = value[order]
        phase.steps = int(archive['steps'].item())
        if phase.steps:
            phase.observation = archive['observation'][order]
    phase._cycle.restore_state(CycleState(*(fields[name] for name in CycleState.__annotations__)))
    phase._held = fields['ctrl']
    phase.selection = ObservationSelection(fields['completed'], fields['terminal'])
    phase.published_step = fields['published_step']
    phase.published_action = fields['published_action']
    _check_boundary(phase)
    checkpoint_step_extension.restore_state(api.sim, path, env_ids=ids)
    _stale_frames(api.sim, None)
    api.sim._restored_hooks(None)
    if isinstance(api, JointBackend):
        if same:
            api._ctrl = fields['staged']
            api._frame = {name: fields[name] for name in ('qpos', 'qvel', 'time')}
        else:
            api.set_control(api.sim.read('ctrl')['ctrl'])
            api.refresh()
    return phase
