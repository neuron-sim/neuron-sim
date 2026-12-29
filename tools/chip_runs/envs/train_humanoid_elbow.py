"""Training script: a shared bilateral elbow controller on the full MJX humanoid.

Built on internal APIs and ``tests/support``. Run it from the repository root:
``python -m tools.chip_runs.envs.train_humanoid_elbow``.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

import neuron_sim
from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.runtime import launcher, plan
from neuron_sim.runtime import device as _device
from tests.support.extension_case_runner import check_step, digest, positive, require

MODEL = str(neuron_sim.asset('humanoid/humanoid.xml'))
ROUNDS, HORIZON, POPULATION, REPLICAS = 8, 32, 16, 2
NENV = POPULATION * REPLICAS
TARGET, MIN_GAIN = -0.65, 4.0
ANGLES, VELOCITIES, MOTORS = [24, 27], [23, 26], [17, 20]
PROTOCOL = dict(model=MODEL, device='trn', interface='GymBatch', rounds=ROUNDS, horizon=HORIZON,
                population=POPULATION, replicas=REPLICAS, eval_episodes=NENV, target_rad=TARGET,
                reward='1 - mean((elbow_angle_after_step - target_rad)**2)',
                observation='right and left elbow [angle (rad), angular velocity (rad/s)]',
                action='shared tanh MLP (2-3-1), all non-elbow motors zero',
                reset='model home, zero velocities, independent uniform elbow angles [-0.25, 0.25]',
                termination='no early termination; truncate at horizon and reset all rows',
                statistic='mean of undiscounted episode sums', min_gain=MIN_GAIN)


def reward(angles):
    return 1 - np.mean((angles - TARGET) ** 2, axis=-1)


def environment():
    env = GymBatch(MODEL, nenv=NENV, device='trn', fields=('qpos', 'qvel'),
                    observation=lambda state: np.stack((state['qpos'][:, ANGLES],
                                                        state['qvel'][:, VELOCITIES]), axis=-1),
                    reward=lambda state: reward(state['qpos'][:, ANGLES]), max_episode_steps=HORIZON)
    env.home = env.sim.read('qpos')['qpos']
    return env


def action(obs, weights):
    """One 2-3-1 tanh network per row, shared across the two arms."""
    params = weights[:, None, :]
    hidden = np.tanh((obs[..., :1] - TARGET) * params[..., :3]
                     + obs[..., 1:] / 10 * params[..., 3:6] + params[..., 6:9])
    ctrl = np.zeros((len(obs), 21), np.float32)
    ctrl[:, MOTORS] = np.tanh(np.sum(hidden * params[..., 9:12], axis=-1) + params[..., 12])
    return ctrl


def checked_step(sim, step, n=1):
    """Capture Sim accounting inside GymBatch.step, before observation downloads."""
    runtime = type(_device._runtime()[1])
    execute = runtime.execute
    times = []

    def timed(*args, **kwargs):
        start = perf_counter()
        result = execute(*args, **kwargs)
        times.append(perf_counter() - start)
        return result

    with patch.object(runtime, 'execute', timed):
        start = perf_counter()
        step(n)
        wall = perf_counter() - start
    plan = launcher.last_run()
    sample = dict(plan=plan, accounting=sim.accounting(), execute_seconds=times,
                  wall_seconds=wall, env_per_second=NENV / wall)
    check_step(sample, NENV, {'fused_step'})
    require(plan['path'] == 'step' and plan['fallback_reason'] is None and len(plan['steps']) == len(times) == 1,
            'expected one fused step without fallback')
    launch = plan['steps'][0]['launches'][0]
    return dict(path=plan['path'], device=plan['device'], execute_seconds=times[0], **launch)


def rollout(env, initial, weights):
    start = perf_counter()
    qpos = env.home.copy()
    qpos[:, ANGLES] = initial
    obs, info = env.reset(qpos=qpos, qvel=np.zeros((NENV, 27), np.float32))
    require(np.array_equal(obs[..., 0], initial) and not obs[..., 1].any() and not info['elapsed_steps'].any(),
            'invalid reset')
    launches, observations, rewards, controls = [], [obs.tolist()], [], []
    step = env.sim.step

    def measured(n=1):
        launches.append(checked_step(env.sim, step, n))

    with patch.object(env.sim, 'step', measured):
        for index in range(1, HORIZON + 1):
            ctrl = action(obs, weights)
            obs, score, terminated, truncated, info = env.step(ctrl)
            require(np.isfinite(obs).all() and not terminated.any() and (truncated == (index == HORIZON)).all()
                    and (info['elapsed_steps'] == index).all(), 'invalid GymBatch transition')
            observations.append(obs.tolist())
            controls.append(ctrl)
            rewards.append(score)
    returns = np.sum(rewards, axis=0, dtype=np.float64)
    return dict(observations=observations, returns=returns.tolist(), mean=float(returns.mean()),
                controls_sha256=digest(np.stack(controls)), launches=launches, wall_seconds=perf_counter() - start)


def experiment(seed, run, frozen):
    """Elitist Gaussian search. Evaluation scores never enter selection."""
    train_rng, eval_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    held_out = eval_rng.uniform(-0.25, 0.25, (NENV, 2)).astype(np.float32)
    policy = train_rng.normal(0, 0.1, 13)
    history = []

    def batch(phase, starts, population):
        rows = np.repeat(population, NENV // len(population), axis=0)
        record = run(starts, rows)
        history.append(dict(phase=phase, initial_angles=starts.tolist(), parameters=population.tolist(), **record))
        return np.asarray(record['returns'])

    batch('eval', held_out, policy[None])
    for generation in range(ROUNDS):
        starts = train_rng.uniform(-0.25, 0.25, (REPLICAS, 2)).astype(np.float32)
        population = np.tile(policy, (POPULATION, 1))
        noise = train_rng.normal(size=population[1:].shape)
        if not frozen:
            population[1:] += noise * (0.45 * 0.8 ** generation)
        scores = batch('train', np.tile(starts, (POPULATION, 1)), population)
        policy = population[scores.reshape(POPULATION, REPLICAS).mean(axis=1).argmax()]
        batch('eval', held_out, policy[None])
    return history


def train(env, seed, *, frozen=False):
    start = perf_counter()
    with plan.fused():
        history = experiment(seed, lambda starts, rows: rollout(env, starts, rows), frozen)
    steps = [sum(item['nenv'] for item in row['launches']) for row in history]
    return dict(protocol=PROTOCOL.copy(), seed=seed, frozen=frozen, history=history,
                training_steps=sum(steps[1::2]), evaluation_steps=sum(steps[::2]),
                wall_seconds=perf_counter() - start)


def validate(report):
    history = report['history']
    require(report['protocol'] == PROTOCOL and len(history) == 2 * ROUNDS + 1, 'wrong protocol')
    require(report['training_steps'] == ROUNDS * HORIZON * NENV
            and report['evaluation_steps'] == (ROUNDS + 1) * HORIZON * NENV, 'wrong step count')
    require(positive(report['wall_seconds']) and report['wall_seconds'] >= sum(row['wall_seconds'] for row in history),
            'invalid duration')
    records = iter(history)

    def audit(starts, rows):
        record = next(records)
        obs = np.asarray(record['observations'], np.float32)
        require(obs.shape == (HORIZON + 1, NENV, 2, 2) and np.isfinite(obs).all(), 'invalid observations')
        require(np.array_equal(obs[0, ..., 0], starts) and not obs[0, ..., 1].any(), 'reset mismatch')
        controls = np.stack([action(frame, rows) for frame in obs[:-1]])
        require(digest(controls) == record['controls_sha256'], 'action mismatch')
        returns = reward(obs[1:, ..., 0]).sum(axis=0, dtype=np.float64)
        require(returns.tolist() == record['returns'] and returns.mean() == record['mean'], 'return mismatch')
        launches = record['launches']
        require(len(launches) == HORIZON and record['wall_seconds'] >= sum(item['seconds'] for item in launches),
                'incomplete trace')
        for item in launches:
            require(item['device'] == 'trn' and item['path'] == 'step' and item['executed'] == 'chip'
                    and item['kernel'] == 'fused_step' and item['nenv'] == NENV and positive(item['execute_seconds'])
                    and item['execute_seconds'] <= item['seconds'] and positive(item['sbuf_peak'])
                    and sum(item['instructions'].values()) > 0, 'invalid chip record')
        fields = ('observations', 'returns', 'mean', 'controls_sha256', 'launches', 'wall_seconds')
        return {key: record[key] for key in fields}

    require(experiment(report['seed'], audit, report['frozen']) == history, 'reset or policy history mismatch')
    require(history[0]['parameters'] != history[-1]['parameters'] and not report['frozen'], 'unchanged policy')
    gain = history[-1]['mean'] - history[0]['mean']
    require(gain >= MIN_GAIN, 'insufficient held-out improvement')
    return gain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['trn'], required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    start = perf_counter()
    env = environment()
    report = train(env, args.seed)
    report['total_seconds'] = perf_counter() - start
    gain = validate(report)
    if args.output:
        args.output.write_text(json.dumps(report, allow_nan=False) + '\n')
    print(json.dumps(dict(seed=args.seed, device=args.device, model=MODEL, training_steps=report['training_steps'],
                          evaluation_steps=report['evaluation_steps'], total_seconds=report['total_seconds'],
                          eval_means=[row['mean'] for row in report['history'][::2]], gain=gain)))


if __name__ == '__main__':
    main()
