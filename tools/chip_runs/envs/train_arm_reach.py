"""Training script: batched torque control of a horizontal two-link arm on Trainium.

Built on internal APIs and ``tests/support``. Run it from the repository root:
``python -m tools.chip_runs.envs.train_arm_reach``.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.runtime import launcher, plan
from neuron_sim.runtime.accounting import Recorder, launch_allocations
from neuron_sim.runtime import device as _device
from tests.support.extension_case_runner import positive, require

BATCH = 128
HORIZON = 28
ROUNDS = 28
RADIUS = 0.03
OBSERVATION_WIDTHS = {'qpos': 2, 'qvel': 2, 'site_xpos': 3}

ARM = """
<mujoco model="planar_arm">
  <option timestep="0.025" integrator="Euler"><flag constraint="disable"/></option>
  <default>
    <joint type="hinge" axis="0 0 1" damping="1.5" armature="0.06"/>
    <geom type="capsule" size="0.025" mass="0.5" contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <body name="upper">
      <joint name="shoulder"/>
      <geom fromto="0 0 0 0.4 0 0"/>
      <body name="forearm" pos="0.4 0 0">
        <joint name="elbow"/>
        <geom fromto="0 0 0 0.35 0 0"/>
        <site name="tip" pos="0.35 0 0"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="shoulder"/><motor joint="elbow"/></actuator>
</mujoco>
"""


def sample(rng, count):
    start = rng.uniform([-1.2, 1.05], [1.2, 1.8], (count, 2)).astype(np.float32)
    delta = rng.uniform(0.18, 0.52, start.shape) * rng.choice([-1, 1], start.shape)
    shoulder, elbow = (start + delta).T
    goal = np.column_stack((0.4 * np.cos(shoulder) + 0.35 * np.cos(shoulder + elbow),
                            0.4 * np.sin(shoulder) + 0.35 * np.sin(shoulder + elbow), np.zeros(count)))
    return start, goal


def policy(obs, weights):
    """Fixed tanh features in the shoulder frame, learned torque readout."""
    shoulder, elbow, speed, bend, goal_x, goal_y = obs.T
    radial = goal_x * np.cos(shoulder) + goal_y * np.sin(shoulder) - 0.4 - 0.35 * np.cos(elbow)
    tangent = goal_y * np.cos(shoulder) - goal_x * np.sin(shoulder) - 0.35 * np.sin(elbow)
    hidden = np.tanh(np.column_stack((5 * radial, 5 * tangent, speed / 4, bend / 4)))
    torques = (hidden[:, None, :] @ weights)[:, 0]
    return (5 * np.tanh(torques)).astype(np.float32)


def audit(tips, expected, rewards, success):
    """Recompute from public site snapshots against the original row assignment."""
    diff = tips.astype(np.float64) - expected
    distance = np.sqrt(np.sum(diff * diff, axis=2))
    require(np.isfinite(distance).all(), 'nonfinite trajectory')
    require(np.array_equal(rewards, (-distance).astype(np.float32)), 'reward or goal mismatch')
    require(np.array_equal(success, distance[-1] <= RADIUS), 'false success')
    return -distance.sum(axis=0), distance[-1]


def resolve_route(schedule, run, kernels):
    segments = [step.name for step in schedule.steps]
    candidates = {'segments': segments}
    groups = plan.fusion_groups(schedule)
    if groups and groups[2][-1] != 'qfrc_constraint':
        candidates['step'] = ['fused_step']
        if groups[2][-1] in ('solve_cg', 'solve_newton'):
            collision = ['fused_collision'] if groups[1] else []
            candidates['groups'] = ['fused_smooth', *collision, 'fused_constraint_solve', 'integrate_finish_fused']
    matches = [name for name, sequence in candidates.items() if sequence == kernels]
    require(len(matches) == 1, 'kernel sequence does not identify a unique formal plan path')
    path = matches[0]
    reported = 'path' in run
    require(not reported or run.get('path') == path, 'reported path contradicts launches')
    require(not reported or 'fallback_reason' in run, 'missing reported fallback reason')
    reason = run.get('fallback_reason')
    if path == 'step':
        require(reason is None, 'unexpected fused step fallback reason')
    elif reported or reason is not None:
        require(isinstance(reason, str) and reason.strip(), 'invalid fallback reason')
        if schedule.cone_collision:
            require(reason == 'specialized cone collision', 'wrong collision fallback reason')
        elif not groups:
            require(reason == 'unsupported plan', 'wrong plan fallback reason')
        elif groups[2][-1] == 'qfrc_constraint':
            require(reason == 'explicit acceleration copy and constraint reset', 'wrong movement fallback reason')
    return dict(path=path, path_source='reported' if reported else 'reconstructed', fallback_reason=reason,
                formal_segments=segments, kernels=kernels)


def verify_step(schedule, run, report, durations):
    require(run and run.get('device') == 'trn' and run.get('execution') == 'chip' and run.get('segment') == 'plan'
            and run.get('nstep') == 1, 'not a chip step')
    steps = run.get('steps')
    require(steps and report.get('launches') and all(step.get('launches') for step in steps),
            'missing launch record')
    require(len(steps) == len(durations) == len(report['launches']) == report.get('total_segments')
            and all(len(step['launches']) == 1 for step in steps), 'execute count mismatch')
    recorder = Recorder()
    kernels = []
    for step, seconds in zip(steps, durations, strict=True):
        event, = step['launches']
        kernel = event.get('kernel')
        instructions = event.get('instructions', {})
        require(kernel and step.get('segment') == kernel, 'missing or inconsistent kernel name')
        require(step.get('device') == event.get('device', 'trn') == 'trn'
                and step.get('execution') == step.get('executed') == event.get('executed') == 'chip'
                and step.get('nenv') == event.get('nenv') == BATCH and not event.get('simulate_compiled')
                and positive(seconds) and positive(event.get('seconds')) and event['seconds'] >= seconds
                and step.get('instructions') == instructions and sum(instructions.values()) > 0
                and 0 < step.get('sbuf_peak', 0) == event.get('sbuf_peak') <= 212984, 'invalid chip launch')
        recorder.transfer('in', step['bytes_in'], step['uploads'])
        recorder.record(kernel, 'trn', event['seconds'], kernel=kernel, nenv=BATCH,
                        instructions=instructions, sbuf_peak=event['sbuf_peak'])
        kernels.append(kernel)
    for width in OBSERVATION_WIDTHS.values():
        recorder.transfer('out', BATCH * width * np.dtype(np.float32).itemsize)
    # GymBatch reads the diagnostic flags (one int32 per environment) with the fields, for info['bad_state'].
    recorder.transfer('out', BATCH * np.dtype(np.int32).itemsize)
    require(report == recorder.report(), 'invalid chip accounting')
    return resolve_route(schedule, run, kernels)


def chip_step(sim, durations):
    run = launcher.last_run()
    report = sim.accounting()
    route = verify_step(plan.build_plan(sim._model), run, report, durations)
    last = run['steps'][-1]['launches']
    allocated = launch_allocations(last, _device.last_allocations())
    require(0 < allocated[-1] <= 212984, 'invalid last allocation')
    return route, dict(**last[-1], sbuf_allocated=allocated[-1]), report['totals']


class Reach:
    def __init__(self):
        self.route = None
        self.goal = np.empty((BATCH, 3))
        self.env = GymBatch(ARM, BATCH, device='trn', fields=tuple(OBSERVATION_WIDTHS),
                            observation=lambda state: np.column_stack((state['qpos'], state['qvel'], self.goal[:, :2])),
                            reward=lambda state: -np.linalg.norm(state['site_xpos'][:, 0] - self.goal, axis=1),
                            max_episode_steps=HORIZON)

    def step(self, action):
        _, session = _device._runtime()
        execute = type(session).execute
        durations = []

        def timed(runtime, *args, **kwargs):
            started = perf_counter()
            result = execute(runtime, *args, **kwargs)
            durations.append(perf_counter() - started)
            return result

        with plan.fused():
            with patch.object(type(session), 'execute', timed):
                started = perf_counter()
                transition = self.env.step(action)
                wall = perf_counter() - started
            route, event, totals = chip_step(self.env.sim, durations)
        require(wall >= totals['seconds'] >= sum(durations), 'inconsistent step timing')
        step_stats = dict(**totals, wall_seconds=wall, execute_seconds=sum(durations))
        if self.route is None:
            self.route = route
        require(route == self.route, 'launch sequence changed')
        return transition, event, step_stats, durations

    def rollout(self, tasks, weights, *, details=False):
        started = perf_counter()
        start, goal = tasks
        self.goal[:] = goal
        obs, info = self.env.reset(qpos=start)
        require(np.array_equal(obs[:, :2], start) and not obs[:, 2:4].any()
                and not info['elapsed_steps'].any(), 'reset mismatch')
        tips, rewards, timings, actions = [], [], [], []
        for tick in range(1, HORIZON + 1):
            action = policy(obs, weights)
            transition, event, totals, durations = self.step(action)
            obs, reward, terminated, truncated, info = transition
            timings.extend(durations)
            require(not terminated.any() and np.all(truncated == (tick == HORIZON))
                    and np.all(info['elapsed_steps'] == tick) and np.isfinite(obs).all(), 'invalid transition')
            tips.append(self.env.sim.read('site_xpos')['site_xpos'][:, 0])
            rewards.append(reward)
            actions.append(action)
        tips = np.stack(tips)
        success = np.linalg.norm(tips[-1] - self.goal, axis=1) <= RADIUS
        returns, distances = audit(tips, goal, np.stack(rewards), success)
        result = dict(mean_return=returns.mean(), mean_distance=distances.mean(), success_rate=success.mean(),
                      wall_seconds=perf_counter() - started, execute_seconds=sum(timings), launches=len(timings),
                      last_launch=event, last_step=totals)
        if details:
            row = int(np.argmax(success))
            result.update(returns=returns.tolist(), distances=distances.tolist(), success=success.tolist(),
                          final_tips=tips[-1].tolist(), example=dict(row=row, tips=tips[:, row].tolist(),
                                                                   actions=np.stack(actions)[:, row].tolist()))
        return returns, result


def validate(before, after, initial, trained):
    require(np.isfinite(trained).all() and not np.array_equal(initial, trained), 'frozen policy')
    require(after['mean_return'] > 0.8 * before['mean_return']
            and after['mean_distance'] < 0.7 * before['mean_distance']
            and after['success_rate'] > before['success_rate'], 'insufficient improvement')


def train(seed, *, freeze=False):
    started = perf_counter()
    eval_rng, rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    evaluation = sample(eval_rng, BATCH)
    initial = rng.normal(0, 0.02, (4, 2))
    weights = initial.copy()
    arm = Reach()
    _, before = arm.rollout(evaluation, weights, details=True)
    curve = []
    for epoch in range(ROUNDS):
        tasks = tuple(np.tile(values, (16, 1)) for values in sample(rng, BATCH // 16))
        directions = np.eye(8).reshape(8, 4, 2)
        noise = np.repeat(np.concatenate((directions, -directions)), BATCH // 16, axis=0)
        returns, stats = arm.rollout(tasks, weights + 0.06 * noise)
        plus, minus = returns.reshape(2, 8, -1).mean(axis=2)
        gradient = ((plus - minus) / 0.12).reshape(weights.shape)
        if not freeze:
            weights += (0.35 - 0.28 * epoch / ROUNDS) * gradient / max(np.linalg.norm(gradient), 1e-9)
        curve.append(dict(round=epoch + 1, **stats, weight_norm=np.linalg.norm(weights)))
    _, after = arm.rollout(evaluation, weights, details=True)
    validate(before, after, initial, weights)
    episodes = [before, *curve, after]
    return dict(command=f'python -m tools.chip_runs.envs.train_arm_reach --device trn --seed {seed}', seed=seed,
                **arm.route, launches_per_step=len(arm.route['kernels']),
                scoring='sum of negative tip distances; final pre-integration site at horizon; mean over all rows',
                optimizer='paired central differences on eight shared tasks per round; normalized ascent',
                device='trn', batch=BATCH, horizon=HORIZON, rounds=ROUNDS, radius=RADIUS,
                eval_qpos=evaluation[0].tolist(), eval_goals=evaluation[1].tolist(),
                initial_weights=initial.tolist(), trained_weights=weights.tolist(),
                before=before, after=after, curve=curve, launches=sum(item['launches'] for item in episodes),
                execute_seconds=sum(item['execute_seconds'] for item in episodes),
                wall_seconds=perf_counter() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['trn'], required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = train(args.seed)
    if args.output:
        args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + '\n')
    print('route', json.dumps({key: result[key] for key in ('path', 'path_source', 'fallback_reason',
                                                           'launches_per_step')}))
    for phase in ('before', 'after'):
        print(phase, json.dumps({key: result[phase][key] for key in ('mean_return', 'mean_distance', 'success_rate')}))
    print('launches', result['launches'], 'execute_seconds', result['execute_seconds'], 'wall_seconds',
          result['wall_seconds'])


if __name__ == '__main__':
    main()
