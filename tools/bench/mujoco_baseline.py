"""Measure MuJoCo on the CPU on the benchmark scenes, with the same actions and timing, and write a JSON report.

Run from the repository root, on an idle host, with every core:

    python -m tools.bench.mujoco_baseline --output results/cpu.json

It uses MuJoCo's multi-threaded rollout in double precision: one ``MjData`` per thread, the same scenes,
solver settings and start states as ``tools.bench.bench``, and fresh random actions on every step (or every
``--hold-steps`` steps). The actions come from the same time-major float32 stream as ``tools.bench.bench``
(``scenes.action_rows``), so with the same seed, and ``--hold-steps`` equal to the engine's ``--steps-per-call``,
every environment gets the same action at the same step on both sides. One timed call rolls every environment
forward by ``--chunk-steps`` steps; the next call continues from the last state of the previous one. A run that fails is recorded as ``{"scene", "nenv", "error"}`` and the next
run goes on. The exit status is 0 when every run succeeded and 1 otherwise.
"""

import argparse
import os
import time

import mujoco
import numpy as np
from mujoco import rollout

from tools.bench import harness, scenes

_FULLPHYSICS = mujoco.mjtState.mjSTATE_FULLPHYSICS.value
_CONTROL_SPECS = {
    "qfrc_applied": mujoco.mjtState.mjSTATE_QFRC_APPLIED.value,
    "ctrl": mujoco.mjtState.mjSTATE_CTRL.value,
}


def _default_threads():
    return os.cpu_count() or 1


def build_parser():
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="python -m tools.bench.mujoco_baseline",
        description="Time MuJoCo on the CPU on the benchmark scenes and write a JSON report.")
    parser.add_argument("--scenes", type=harness.argument_type(scenes.parse_names), default="all",
                        help=f"comma list of scenes, or all (default); available: {', '.join(scenes.names())}")
    parser.add_argument("--nenv", type=harness.argument_type(harness.parse_counts), default=harness.DEFAULT_NENV,
                        help=f"comma list of environment counts (default: {harness.DEFAULT_NENV})")
    parser.add_argument("--threads", type=harness.integer_type(1), default=_default_threads(),
                        help="rollout threads (default: every CPU of the host)")
    parser.add_argument("--warmup-s", type=harness.number_type(False), default=10.0,
                        help="wall-clock warm-up before the recorded window, in seconds (default: 10)")
    parser.add_argument("--record-s", type=harness.number_type(False), default=5.0,
                        help="length of the recorded window, in seconds (default: 5)")
    parser.add_argument("--chunk-steps", type=harness.integer_type(1), default=50,
                        help="steps of every environment per timed call (default: 50)")
    parser.add_argument("--hold-steps", type=harness.integer_type(1), default=1, metavar="K",
                        help="hold each action for K steps, as bench.py --steps-per-call K does; --chunk-steps must "
                             "be a multiple of K (default: 1, a new action every step)")
    parser.add_argument("--seed", type=harness.integer_type(0), default=0,
                        help="seed of start states and actions (default: 0)")
    parser.add_argument("--price-per-hour", type=harness.number_type(True), default=None, metavar="USD",
                        help="price of the host per hour, for env-steps per dollar")
    parser.add_argument("--output", required=True, metavar="PATH", help="where to write the JSON report")
    return parser


def parse_args(argv=None):
    """Parse the command line (``argv`` defaults to ``sys.argv[1:]``)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.chunk_steps % args.hold_steps:
        parser.error(f"--chunk-steps {args.chunk_steps} is not a multiple of --hold-steps {args.hold_steps}")
    return args


def control_spec(scene):
    """The rollout control specification of a scene's actions: applied joint forces or controls."""
    return _CONTROL_SPECS[scenes.action_field(scene)]


def full_states(model, states):
    """Turn ``(n, nq + nv)`` positions and velocities into ``(n, nstate)`` full physics states, float64."""
    states = np.asarray(states, dtype=np.float64)
    data = mujoco.MjData(model)
    out = np.empty((len(states), mujoco.mj_stateSize(model, _FULLPHYSICS)), dtype=np.float64)
    for row, state in enumerate(states):
        mujoco.mj_resetData(model, data)
        data.qpos[:] = state[:model.nq]
        data.qvel[:] = state[model.nq:]
        mujoco.mj_getState(model, data, out[row], _FULLPHYSICS)
    return out


def start_states(model, scene, nenv, seed):
    """Full physics states for ``nenv`` environments: the benchmark's spread start states, tiled.

    The positions and velocities are rounded to float32 first, so both scripts start from the same numbers.
    """
    states = scenes.initial_states(model, scenes.START_STATES, seed, scene).astype(np.float32).astype(np.float64)
    return np.ascontiguousarray(full_states(model, states)[np.arange(nenv) % scenes.START_STATES])


def _controls(draw, rng, nenv, steps, hold=1):
    rows = scenes.action_rows(draw, rng, steps // hold, nenv)
    return np.ascontiguousarray(np.repeat(rows, hold, axis=0).swapaxes(0, 1), dtype=np.float64)


def controls(scene, model, nenv, steps, rng, hold=1):
    """Random actions for one call, shape ``(nenv, steps, ncontrol)``, float64 holding float32 values.

    Drawn time-major with ``scenes.action_rows``, a new action every ``hold`` steps (``steps`` is a multiple of
    ``hold``): the same values, in the same order, as ``tools.bench.bench`` writes for the same generator.
    """
    return _controls(scenes.sampler(scene, model), rng, nenv, steps, hold)


def run(name, nenv, args):
    """Time one scene at one environment count and return its record."""
    scene = scenes.SCENES[name]
    model = scenes.load(scene)
    used = scenes.used_options(model)
    spec = control_spec(scene)
    draw = scenes.sampler(scene, model)
    rng = np.random.default_rng([args.seed, nenv])
    chunk = args.chunk_steps
    hold = args.hold_steps
    threads = args.threads

    start = time.perf_counter()
    current = start_states(model, scene, nenv, args.seed)
    datas = [mujoco.MjData(model) for _ in range(threads)]
    state = np.empty((nenv, chunk, current.shape[1]), dtype=np.float64)
    sensordata = np.empty((nenv, chunk, model.nsensordata), dtype=np.float64)
    build_s = time.perf_counter() - start

    # A pool of one thread runs on the calling thread, as mujoco.rollout.rollout does.
    with rollout.Rollout(nthread=threads if threads > 1 else 0) as pool:
        def step():
            pool.rollout(model, datas, current, _controls(draw, rng, nenv, chunk, hold), control_spec=spec,
                         state=state, sensordata=sensordata)
            current[:] = state[:, -1, :]

        window = harness.timed_window(step, args.warmup_s, args.record_s, lambda: None)
    speed = harness.rates(window["calls"], chunk, nenv, window["seconds"], used["timestep"], args.price_per_hour)
    return {
        "scene": name,
        "nenv": nenv,
        "device": "cpu",
        "threads": threads,
        "dt": used["timestep"],
        "options": used,
        "action": {"field": scenes.action_field(scene), "scale": scene.scale},
        "chunk_steps": chunk,
        "hold_steps": hold,
        "calls": window["calls"],
        "seconds": window["seconds"],
        "warmup_calls": window["warmup_calls"],
        "warmup_s": window["warmup_s"],
        **speed,
        "build_s": build_s,
        "first_step_s": window["first_call_s"],
        "compile_estimate_s": window["first_call_s"] - window["seconds"] / window["calls"],
        # The rollout reuses one MjData per thread, so these describe the last environment each thread stepped.
        "mean_ncon": float(np.mean([data.ncon for data in datas])),
        "mean_solver_niter": float(np.mean([data.solver_niter[0] for data in datas])),
        "warnings": int(sum(data.warning[index].number for data in datas for index in range(len(data.warning)))),
        "nonfinite_envs": int(np.count_nonzero(~np.all(np.isfinite(current), axis=1))),
    }


def _line(record):
    if "error" in record:
        return f"{record['scene']:<18} nenv={record['nenv']:>5}  error: {record['error']}"
    rate = record["env_steps_per_s"]
    rate = "n/a" if rate is None else f"{rate:,.0f}"
    return f"{record['scene']:<18} nenv={record['nenv']:>5}  {rate:>14} env-steps/s  threads {record['threads']}"


def main(argv=None):
    """Run the baseline; return the exit status."""
    args = parse_args(argv)
    report = {"schema": 1, "kind": "mujoco_cpu", "environment": harness.environment(), "mujoco": mujoco.__version__,
              "threads": args.threads, "arguments": vars(args), "runs": []}
    failed = False
    for name in args.scenes:
        for nenv in args.nenv:
            try:
                record = run(name, nenv, args)
            except Exception as error:  # noqa: BLE001 - one failed run must not stop the others
                record = {"scene": name, "nenv": nenv, "error": harness.failure(error)}
                failed = True
            report["runs"].append(record)
            print(_line(record), flush=True)
            harness.write_report(args.output, report)
    harness.write_report(args.output, report)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
