"""Measure the engine's speed on the benchmark scenes through the public interface, and write a JSON report.

Run from the repository root:

    python -m tools.bench.bench --device reference --nenv 1,64 --output results/reference.json
    python -m tools.bench.bench --device trainium --fused --cores 8 --output results/trainium.json

For every scene and environment count it builds a simulation, writes spread start states, and times calls
that each write fresh random actions and step (``harness.timed_window``). Build time and the first step,
which includes compiling and loading the kernels, are reported apart from the recorded rate. With
``--check-steps N`` it also steps a few environments of each scene next to MuJoCo in double precision and
records the largest position and velocity differences.

A run that fails is recorded as ``{"scene", "nenv", "error"}`` and the next run goes on. The report is
written after every run, so a stopped benchmark keeps what it measured. The exit status is 0 when every run
and check succeeded and 1 otherwise; a check whose engine state did not stay finite is a failed check.
"""

import argparse
import time
from contextlib import ExitStack

import mujoco
import numpy as np

import neuron_sim as ns
from neuron_sim.runtime import launcher
from tools.bench import harness, scenes

DEVICES = ("reference", "simulator", "trainium")
# Environments stepped next to MuJoCo by --check-steps.
CHECK_ENVS = 4
# Keys of launcher.last_run() copied into each record when present.
ROUTE_KEYS = ("execution", "path", "fallback_reason", "substeps", "unroll", "envs_per_partition",
              "convergence_exit", "balance_engines", "dense_inertia", "matrix_engine_hessian", "settings_ignored")


def build_parser():
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="python -m tools.bench.bench",
        description="Time the engine on the benchmark scenes and write a JSON report.")
    parser.add_argument("--device", choices=DEVICES, default="reference",
                        help="where the step runs (default: reference)")
    parser.add_argument("--scenes", type=harness.argument_type(scenes.parse_names), default="all",
                        help=f"comma list of scenes, or all (default); available: {', '.join(scenes.names())}")
    parser.add_argument("--nenv", type=harness.argument_type(harness.parse_counts), default=harness.DEFAULT_NENV,
                        help=f"comma list of environment counts (default: {harness.DEFAULT_NENV})")
    parser.add_argument("--warmup-s", type=harness.number_type(False), default=10.0,
                        help="wall-clock warm-up before the recorded window, in seconds (default: 10)")
    parser.add_argument("--record-s", type=harness.number_type(False), default=5.0,
                        help="length of the recorded window, in seconds (default: 5)")
    parser.add_argument("--steps-per-call", type=harness.integer_type(1), default=1,
                        help="steps per sim.step call; actions are written once per call (default: 1)")
    parser.add_argument("--fused", action="store_true", help="run the whole step as one fused program")
    parser.add_argument("--substeps", type=harness.integer_type(1), default=1, metavar="K",
                        help="group K steps into one launch (default: 1)")
    parser.add_argument("--cores", type=harness.integer_type(1), default=None, metavar="N",
                        help="place trainium state on the first N NeuronCores (default: leave the default)")
    parser.add_argument("--envs-per-partition", type=harness.integer_type(1), default=1, metavar="G",
                        help="environments packed into each partition of the fused step (default: 1)")
    parser.add_argument("--convergence-exit", action="store_true",
                        help="stop the fused Newton solve once every environment has converged")
    parser.add_argument("--balance-engines", action="store_true",
                        help="spread the fused step's copies and fills over two compute engines")
    parser.add_argument("--dense-inertia", action="store_true",
                        help="keep the mass matrix dense through the fused Newton solve")
    parser.add_argument("--matrix-engine-hessian", action="store_true",
                        help="compute the fused Newton Hessian on the matrix engine (implies --dense-inertia)")
    parser.add_argument("--check-steps", type=harness.integer_type(0), default=0, metavar="N",
                        help="after timing each scene, step a few environments N times next to MuJoCo in "
                             "double precision and record the differences (default: 0, off)")
    parser.add_argument("--price-per-hour", type=harness.number_type(True), default=None, metavar="USD",
                        help="price of the measured hardware per hour, for env-steps per dollar")
    parser.add_argument("--seed", type=harness.integer_type(0), default=0,
                        help="seed of start states and actions (default: 0)")
    parser.add_argument("--output", required=True, metavar="PATH", help="where to write the JSON report")
    return parser


def parse_args(argv=None):
    """Parse the command line (``argv`` defaults to ``sys.argv[1:]``)."""
    return build_parser().parse_args(argv)


def settings(args):
    """Return an ``ExitStack`` holding every execution setting the arguments ask for.

    Only settings that differ from the default are entered, so a plain run uses the default path. Enter it
    around both the creation of a simulation and its steps: on trainium the state is placed when the
    simulation is created.
    """
    stack = ExitStack()
    if args.fused:
        stack.enter_context(ns.fused())
    if args.substeps != 1:
        stack.enter_context(ns.substeps(args.substeps))
    if args.cores is not None:
        stack.enter_context(ns.shards(args.cores))
    if args.envs_per_partition != 1:
        stack.enter_context(ns.envs_per_partition(args.envs_per_partition))
    if args.convergence_exit:
        stack.enter_context(ns.convergence_exit(True))
    if args.balance_engines:
        stack.enter_context(ns.balance_engines(True))
    if args.dense_inertia:
        stack.enter_context(ns.dense_inertia(True))
    if args.matrix_engine_hessian:
        stack.enter_context(ns.matrix_engine_hessian(True))
    return stack


def settings_record(args):
    """The execution settings of the arguments, for each record."""
    return dict(fused=args.fused, substeps=args.substeps, steps_per_call=args.steps_per_call, cores=args.cores,
                envs_per_partition=args.envs_per_partition, convergence_exit=args.convergence_exit,
                balance_engines=args.balance_engines, dense_inertia=args.dense_inertia,
                matrix_engine_hessian=args.matrix_engine_hessian)


def start_state(model, scene, nenv, seed):
    """Positions and velocities for ``nenv`` environments, float32: ``scenes.START_STATES`` spread states, tiled."""
    states = scenes.initial_states(model, scenes.START_STATES, seed, scene)
    rows = states[np.arange(nenv) % scenes.START_STATES]
    return (np.ascontiguousarray(rows[:, :model.nq], dtype=np.float32),
            np.ascontiguousarray(rows[:, model.nq:], dtype=np.float32))


def _sync(sim):
    """Wait for every queued step: a one-environment read cannot return before the steps finish."""
    sim.read("time", env_ids=[0])


def observe(sim, notes):
    """Contacts, solver iterations, flags, overflow counters, non-finite environments and the SBUF peak.

    ``nonfinite_envs`` counts the environments whose ``qpos`` or ``qvel`` is not finite at the end, as the
    baseline does. A value that cannot be read is None, and the reason is appended to ``notes``.
    """
    out = {}
    for key, name in (("mean_ncon", "ncon"), ("mean_solver_niter", "solver_niter")):
        try:
            out[key] = float(np.mean(sim.read(name)[name]))
        except Exception as error:  # noqa: BLE001 - a benchmark records what it could not read and goes on
            out[key] = None
            notes.append(f"{name}: {harness.failure(error)}")
    try:
        flags = sim.flags()
        out["flags_nonzero"] = int(np.count_nonzero(flags["flags"]))
        out["flags_set"] = {name: int(np.count_nonzero(values)) for name, values in flags["decoded"].items()
                            if np.any(values)}
        out["overflow"] = {name: int(np.sum(values)) for name, values in flags["counters"].items()}
    except Exception as error:  # noqa: BLE001
        out.update(flags_nonzero=None, flags_set=None, overflow=None)
        notes.append(f"flags: {harness.failure(error)}")
    try:
        state = sim.read("qpos", "qvel")
        finite = np.all(np.isfinite(state["qpos"]), axis=1) & np.all(np.isfinite(state["qvel"]), axis=1)
        out["nonfinite_envs"] = int(np.count_nonzero(~finite))
    except Exception as error:  # noqa: BLE001
        out["nonfinite_envs"] = None
        notes.append(f"state: {harness.failure(error)}")
    try:
        out["sbuf_peak"] = sim.accounting().get("totals", {}).get("sbuf_peak")
    except Exception as error:  # noqa: BLE001
        out["sbuf_peak"] = None
        notes.append(f"accounting: {harness.failure(error)}")
    return out


def route(record):
    """The route keys of a ``launcher.last_run()`` record, or None."""
    if not record:
        return None
    return {key: record[key] for key in ROUTE_KEYS if key in record}


def run(name, nenv, args):
    """Time one scene at one environment count and return its record."""
    scene = scenes.SCENES[name]
    model = scenes.load(scene)
    used = scenes.used_options(model)
    qpos, qvel = start_state(model, scene, nenv, args.seed)
    draw = scenes.sampler(scene, model)
    field = scenes.action_field(scene)
    rng = np.random.default_rng([args.seed, nenv])
    steps = args.steps_per_call
    notes = []
    with settings(args):
        start = time.perf_counter()
        sim = ns.Sim(model, nenv=nenv, device=args.device)
        sim.write(qpos=qpos, qvel=qvel)
        _sync(sim)
        build_s = time.perf_counter() - start

        def step():
            sim.write(**{field: scenes.action_rows(draw, rng, 1, nenv)[0]})
            sim.step(steps)

        window = harness.timed_window(step, args.warmup_s, args.record_s, lambda: _sync(sim))
        last = route(launcher.last_run())
        observed = observe(sim, notes)
    speed = harness.rates(window["calls"], steps, nenv, window["seconds"], used["timestep"], args.price_per_hour)
    return {
        "scene": name,
        "nenv": nenv,
        "device": args.device,
        "dt": used["timestep"],
        "options": used,
        "action": {"field": field, "scale": scene.scale},
        "settings": settings_record(args),
        "calls": window["calls"],
        "seconds": window["seconds"],
        "warmup_calls": window["warmup_calls"],
        "warmup_s": window["warmup_s"],
        **speed,
        "build_s": build_s,
        "first_step_s": window["first_call_s"],
        "compile_estimate_s": window["first_call_s"] - window["seconds"] / window["calls"],
        **observed,
        "route": last,
        "notes": notes,
    }


def check(name, nenv, args):
    """Step ``min(nenv, CHECK_ENVS)`` environments next to MuJoCo in double precision and compare.

    Both start from the same float32 start states and get the same float32 actions, one draw per step. Returns
    the largest absolute difference of ``qpos`` and ``qvel`` over all steps and at the last step.
    """
    scene = scenes.SCENES[name]
    model = scenes.load(scene)
    oracle = scenes.load(scene)
    count = min(nenv, CHECK_ENVS)
    qpos, qvel = start_state(model, scene, count, args.seed)
    draw = scenes.sampler(scene, model)
    field = scenes.action_field(scene)
    rng = np.random.default_rng([args.seed, count, args.check_steps])
    datas = []
    for env in range(count):
        data = mujoco.MjData(oracle)
        data.qpos[:] = qpos[env]
        data.qvel[:] = qvel[env]
        datas.append(data)
    errors = np.zeros((args.check_steps, 2))
    finite = True
    with settings(args):
        sim = ns.Sim(model, nenv=count, device=args.device)
        sim.write(qpos=qpos, qvel=qvel)
        for index in range(args.check_steps):
            action = scenes.action_rows(draw, rng, 1, count)[0]
            sim.write(**{field: action})
            sim.step(1)
            for env, data in enumerate(datas):
                getattr(data, field)[:] = action[env]
                mujoco.mj_step(oracle, data)
            state = sim.read("qpos", "qvel")
            for column, key in enumerate(("qpos", "qvel")):
                got = state[key].astype(np.float64)
                expected = np.stack([getattr(data, key) for data in datas])
                finite = finite and bool(np.all(np.isfinite(got)))
                errors[index, column] = np.max(np.abs(got - expected), initial=0.0)
    last = errors[-1] if len(errors) else (0.0, 0.0)
    return {
        "scene": name,
        "nenv": count,
        "device": args.device,
        "steps": args.check_steps,
        "finite": finite,
        "qpos_max_abs_error": float(np.max(errors[:, 0], initial=0.0)),
        "qvel_max_abs_error": float(np.max(errors[:, 1], initial=0.0)),
        "qpos_final_abs_error": float(last[0]),
        "qvel_final_abs_error": float(last[1]),
    }


def _line(record):
    if "error" in record:
        return f"{record['scene']:<18} nenv={record['nenv']:>5}  error: {record['error']}"
    rate = record["env_steps_per_s"]
    rate = "n/a" if rate is None else f"{rate:,.0f}"
    return (f"{record['scene']:<18} nenv={record['nenv']:>5}  {rate:>14} env-steps/s  "
            f"first step {record['first_step_s']:.2f} s")


def _check_line(record):
    if "error" in record:
        return f"{record['scene']:<18} check  error: {record['error']}"
    return (f"{record['scene']:<18} check  {record['steps']} steps  qpos {record['qpos_max_abs_error']:.3g}  "
            f"qvel {record['qvel_max_abs_error']:.3g}  finite {record['finite']}")


def main(argv=None):
    """Run the benchmark; return the exit status."""
    args = parse_args(argv)
    report = {"schema": 1, "kind": "neuron_sim", "environment": harness.environment(), "arguments": vars(args),
              "runs": [], "checks": []}
    failed = False
    for name in args.scenes:
        checked = args.check_steps == 0
        for nenv in args.nenv:
            try:
                record = run(name, nenv, args)
            except Exception as error:  # noqa: BLE001 - one failed run must not stop the others
                record = {"scene": name, "nenv": nenv, "error": harness.failure(error)}
                failed = True
            report["runs"].append(record)
            print(_line(record), flush=True)
            if not checked and "error" not in record:
                checked = True
                try:
                    result = check(name, nenv, args)
                except Exception as error:  # noqa: BLE001
                    result = {"scene": name, "nenv": min(nenv, CHECK_ENVS), "error": harness.failure(error)}
                    failed = True
                # A check that ran but whose engine state did not stay finite fails like one that raised.
                if "error" not in result and result.get("finite") is not True:
                    failed = True
                report["checks"].append(result)
                print(_check_line(result), flush=True)
            harness.write_report(args.output, report)
    harness.write_report(args.output, report)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
