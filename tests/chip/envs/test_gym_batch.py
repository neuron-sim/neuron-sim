"""Shared Trainium timeline and independent episode replay."""

from contextlib import ExitStack
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.envs import scene as scene_module, gym_batch, joint_backend
from neuron_sim.envs.gym_episode_events import GymEpisodeEvents
from neuron_sim.envs.gym_terminal_observation import publish_terminal_observations
from neuron_sim.envs.interface_step_identity import InterfaceStepIdentity
from neuron_sim.sim import Sim
from tests.support.cases.three_apis import APIS, DT, SOURCE, Ledger, Scenario
from tests.support.extension_case_runner import digest, measure

pytestmark = pytest.mark.chip

CONFIGS = ((1, 1, None), (7, 3, 2), (129, 4, 9))
REQUIRED = ('actuation', 'acceleration', 'integrate_euler')


class _Physics:
    def __init__(self, sim, size):
        self.sim = sim
        self.size = size
        self.read = sim.read
        self.samples = []

    def step(self, n=1):
        assert n == 1, n  # GymBatch passes its decimation; these batches step once
        transfers = _traffic(self.sim)
        sample = measure(self.sim, self.size, REQUIRED)
        sample['transfers_since_previous_step'] = transfers
        names = [step['segment'] for step in sample['plan']['steps']]
        assert all(names.count(name) == 1 for name in REQUIRED)
        self.samples.append(sample)


class _Port:
    """One receipt for all readers, live reads outside the step."""

    def __init__(self, physics):
        self.physics = physics
        self.identity = InterfaceStepIdentity(physics)
        self.submissions = []
        self.reset = physics.sim.reset
        self.receipt = None

    def write(self, *, ctrl):
        self.physics.sim.write(ctrl=ctrl)
        self.submissions.append(self.physics.read('ctrl')['ctrl'])

    def step(self, n=1):
        assert n == 1, n
        self.receipt = self.identity.advance(self.request)

    def read(self, *fields, env_ids=None):
        if self.receipt is None:
            return self.physics.read(*fields, env_ids=env_ids)
        return self.identity.read(self.receipt, *fields, env_ids=env_ids)

    def __getattr__(self, name):
        # Anything the port does not override comes from the shared Sim (device, model, batch, solvers, ...).
        if name == 'physics':
            raise AttributeError(name)
        return getattr(self.physics.sim, name)


def _shared(port):
    """A Sim class for the interface modules whose construction returns the shared port. It stays a class, so
    the interfaces' isinstance checks work; __new__ returns the port, not an instance, so __init__ is skipped."""

    class Shared(Sim):
        def __new__(cls, *args, **kwargs):
            return port

    return Shared


def _interfaces(port, size, limit):
    with ExitStack() as stack:
        for module in (gym_batch, scene_module, joint_backend):
            stack.enter_context(patch.object(module, 'Sim', _shared(port)))
        gym = gym_batch.GymBatch(SOURCE, size, max_episode_steps=limit,
                                 terminated=lambda state: state['qpos'][:, 0] > 0,
                                 reward=lambda state: state['qvel'][:, 0])
        return gym, scene_module.Scene(SOURCE, size), joint_backend.JointBackend(SOURCE, size)


def _traffic(sim):
    report = sim.accounting()
    return {key: dict(copies=count, bytes=report['totals']['bytes_' + key]) for key, count in report['copies'].items()}


def score(ledger, ids, tick, phase, observations):
    for name in APIS:
        ledger.consume(name, tick, phase, ids, **observations[name])
    return {name: {key: digest(value) for key, value in fields.items()} for name, fields in observations.items()}


def replay(sim, case):
    size = len(case.env_ids)
    baseline = _traffic(sim)
    physics = _Physics(sim, size)
    port = _Port(physics)
    gym, scene, backend = _interfaces(port, size, case.max_episode_steps)
    cart = scene.get_entity('cart')
    ledger = Ledger(case)
    episodes = GymEpisodeEvents(size)
    remaining = np.zeros(size, np.int64)
    count = np.zeros_like(remaining)
    held = np.zeros_like(case.qpos)
    history, events = [], []

    def observe(tick, phase, obs, info, **status):
        common = port.read('ctrl', 'time') | status
        joints = cart.get_joint_state()
        old = dict(old_pos=backend.joint_pos, old_vel=backend.joint_vel, old_time=backend.time) if tick else {}
        backend.refresh()
        fields = dict(gym=dict(common, obs=obs, elapsed_steps=info['elapsed_steps']),
                      scene=dict(common, **joints),
                      backend=dict(common, **old, joint_pos=backend.joint_pos, joint_vel=backend.joint_vel,
                                   published_time=backend.time))
        if phase == 'step':
            for name, position, clock in [('scene', joints['qpos'], common['time']),
                                          ('backend', backend.joint_pos, backend.time)]:
                fields[name]['terminated'] = position[:, 0] > 0
                limit = case.max_episode_steps
                fields[name]['truncated'] = np.zeros(size, bool) if limit is None else clock >= limit * DT
        hashes = score(ledger, case.env_ids, tick, phase, fields)
        history.append((tick, phase, fields, hashes))
        events.append(dict(tick=tick, phase=phase, sha256=hashes,
                           rows={key: np.flatnonzero(value).tolist() for key, value in status.items()
                                 if value.dtype == bool}))

    def reset(tick, selected):
        port.receipt = None
        ids = np.flatnonzero(selected)[::-1]
        pos = (case.restart if tick else case.qpos)[ids]
        obs, info = gym.reset(ids, qpos=pos, qvel=np.zeros_like(pos) if tick else np.ones_like(pos))
        remaining[ids] = 0
        observe(tick, 'reset', obs, info, reset=selected)
        return obs

    reset(0, np.ones(size, bool))
    for tick in range(1, case.ticks + 1):
        start = perf_counter()
        port.receipt = None
        sample = remaining == 0
        held[sample, 0] = case.actions[sample, count[sample]]
        count[sample] += 1
        remaining[sample] = case.decimation
        remaining -= 1
        port.submissions.clear()
        if sample.any():
            before = sim.read('ctrl')['ctrl']
            backend.set_control(held)
            assert_array_equal(sim.read('ctrl')['ctrl'], before, strict=True)
            backend.write_data_to_sim()
            scene.set_controls({'cart': held})
        port.request = port.identity.request(tick)
        obs, reward, ended, truncated, info = gym.step(held.copy())
        assert len(port.submissions) == (3 if sample.any() else 1)
        for submitted in port.submissions:
            assert_array_equal(submitted, held, strict=True)
        assert port.receipt.step == len(physics.samples) == tick
        assert_array_equal(reward, obs[:, 1], strict=True)
        observe(tick, 'step', obs, info, sample=sample, count=count.copy(), terminated=ended, truncated=truncated)
        outcome = episodes.step(episodes.generation, info['elapsed_steps'], ended, truncated)
        done = ended | truncated
        assert outcome.accepted.all()
        assert_array_equal(outcome.reset_ids, np.flatnonzero(done))
        if done.any():
            receipt = port.receipt
            initial = reset(tick, done)
            ids = outcome.reset_ids[::-1]
            assert_array_equal(episodes.commit_reset(outcome.generation, ids), done)
            published = publish_terminal_observations(obs, ended, truncated, ids, initial[ids])
            final = port.identity.read(receipt, 'qpos', 'qvel', env_ids=outcome.reset_ids)
            assert_array_equal(published.final_observation, np.column_stack(tuple(final.values())), strict=True)
            assert_array_equal(published.observation, initial, strict=True)
        physics.samples[-1]['interface_seconds'] = perf_counter() - start
    ledger.finish()
    for tick, phase, fields, hashes in history:
        for name, values in fields.items():
            assert {key: digest(value) for key, value in values.items()} == hashes[name], (tick, phase, name)
    for key, initial in baseline.items():
        first = physics.samples[0]['transfers_since_previous_step'][key]
        for field, value in initial.items():
            first[field] -= value
    final = _traffic(sim)
    assert final['out']['bytes'] > 0
    assert all(item['transfers_since_previous_step']['in']['bytes'] > 0 for item in physics.samples)
    return dict(events=events, samples=physics.samples, final_transfers=final)


def _reference(entry):
    velocity = entry['qvel'] + DT * entry['ctrl']
    expected = dict(qpos=entry['qpos'] + DT * velocity, qvel=velocity, ctrl=entry['ctrl'],
                    time=entry['time'] + DT, flags=np.zeros(len(velocity), np.int32))
    return expected, {key: dict(kind='exact') for key in expected}


def cases(capability, seed):
    """Pack one lane per episode: frames cannot reset position or time."""
    if capability != 'batch_interfaces':
        raise ValueError(capability)
    starts, actions = [], []
    for size, period, limit in CONFIGS:
        case = Scenario(size, period, limit, seed=seed)
        lanes = np.empty(size, np.int64)
        for event in case.events():
            if event.phase == 'reset':
                for row in np.flatnonzero(event.reset):
                    lanes[row] = len(starts)
                    starts.append((event.frame.qpos[row], event.frame.qvel[row]))
                    actions.append([])
            else:
                for lane, ctrl in zip(lanes, event.frame.ctrl, strict=True):
                    actions[lane].append(ctrl)
    active = [index for index, values in enumerate(actions) if values]
    position, velocity = zip(*(starts[index] for index in active), strict=True)
    drives = np.zeros((max(map(len, actions)), len(active), 1), np.float32)
    for row, index in enumerate(active):
        drives[:len(actions[index]), row] = actions[index]
    yield dict(name='decimated_episodes', capability=capability, source=SOURCE, nenv=len(active),
               inputs=dict(qpos=np.stack(position), qvel=np.stack(velocity)),
               frames=[dict(ctrl=ctrl) for ctrl in drives], outputs=['qpos', 'qvel', 'ctrl', 'time', 'flags'],
               segments=['integrate_euler', 'check_state'], models={'integrate_euler': 'quadratic_frictionloss'},
               reference=_reference)


@pytest.fixture(scope='module', params=CONFIGS)
def warmed(request):
    size, period, limit = request.param
    sim = Sim(SOURCE, size, device='trn')
    sim.step()
    return sim, Scenario(size, period, limit)


@pytest.mark.parametrize('level', ['3', '4'])
def test_joint(warmed, level):
    sim, case = warmed
    result = replay(sim, case)
    assert len(result['samples']) == case.ticks
    if level == '4':
        assert all(row['interface_seconds'] >= row['wall_seconds'] for row in result['samples'])


@pytest.mark.parametrize('fault', ['duplicate', 'early_reset', 'next_frame', 'expired_control'])
def test_reject_wrong_frame(fault):
    case = Scenario(7, 3, 2)
    ledger = Ledger(case)
    initial, step, reset, later, *_ = case.events()
    ids = case.env_ids
    score(ledger, ids, 0, 'reset', {name: initial.expected(name, ids) for name in APIS})
    fields = {name: step.expected(name, ids) for name in APIS}
    if fault == 'duplicate':
        ledger.consume('gym', 1, 'step', ids, **fields['gym'])
        reason = 'duplicate'
    elif fault == 'early_reset':
        fields['gym']['obs'] = reset.expected('gym', ids)['obs']
        reason = 'obs'
    elif fault == 'next_frame':
        fields['backend']['joint_pos'] = later.frame.qpos
        reason = 'joint_pos'
    else:
        fields['scene']['ctrl'] = initial.frame.ctrl
        reason = 'ctrl'
    with pytest.raises(AssertionError, match=reason):
        score(ledger, ids, 1, 'step', fields)


def record():
    report = dict(capability='batch_interfaces', case_module='tests.chip.envs.test_gym_batch',
                  device='trn', seed=0, required_segments=REQUIRED, levels={'3': {}, '4': {}})
    for size, period, limit in CONFIGS:
        sim = Sim(SOURCE, size, device='trn')
        sim.step()
        for bucket in report['levels'].values():
            result = replay(sim, Scenario(size, period, limit))
            for sample in result['samples']:
                plan = sample.pop('plan')
                sample['launches'] = [dict(segment=step['segment'], **event) for step in plan['steps']
                                      for event in step['launches']]
                sample['resident'] = sample.pop('accounting')['totals']
            bucket[str(size)] = dict(nenv=size, decimation=period, max_episode_steps=limit, **result)
    return report
