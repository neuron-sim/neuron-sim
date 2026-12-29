# Which benchmark result does the MuJoCo check cover?

Reviewed [dd22479](https://github.com/neuron-sim/neuron-sim/commit/dd224790c1f549fcbf049b937d925f5352c1cc52) for the 0.2.0 release.

The benchmark separates compilation from steady-state timing and synchronizes at window boundaries. Both runners share scene definitions and start from the same float32-rounded poses and velocities. I would keep those controls and change how the release report connects a rate to its evidence.

**The first change I would make is to carry the winning run's diagnostics into the release summary.** A timed run can report `BAD_STATE` and still win the comparison, while a separate check gives the row a reassuring `finite = yes`.

## 1. A flagged run can win the speed comparison

[The runner](../tools/bench/bench.py#L134-L216) saves the last step's flags for each timed batch. [The numerical check](../tools/bench/bench.py#L218-L266) builds a fresh simulation with at most four environments and its own random stream. [The loop](../tools/bench/bench.py#L286-L313) schedules this once per scene after the first successful timing. The default fused sweep on [chip day](../tools/release_run/chip_day.sh#L151-L155) times 128, 1024, 4096 and 8192 environments.

[The table](../tools/release_run/bench_table.py#L142-L188) takes the highest rate and summarizes checks by scene. It drops the checked batch size and the winning run's flags. [The summary](../tools/release_run/summary.py#L170-L198) carries forward the rate and ratio even when the check failed or never ran.

Run this from the repository root with Python. All rates below are synthetic.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from tools.release_run import bench_table, summary

with TemporaryDirectory() as d:
    cpu, sim = Path(d) / "cpu.json", Path(d) / "sim.json"
    base = dict(scene="arm", nenv=128, env_steps_per_s=100, nonfinite_envs=0)
    slow = dict(scene="arm", nenv=128, env_steps_per_s=200, flags_nonzero=0, flags_set={})
    fast = dict(scene="arm", nenv=8192, env_steps_per_s=500,
                flags_nonzero=1, flags_set={"BAD_STATE": 1})
    check = dict(scene="arm", nenv=4, steps=50, finite=True,
                 qpos_max_abs_error=0.0001, qvel_max_abs_error=0.002)
    cpu.write_text(json.dumps(dict(schema=1, kind="mujoco_cpu", runs=[base])))
    sim.write_text(json.dumps(dict(schema=1, kind="neuron_sim",
                                   runs=[slow, fast], checks=[check])))
    table = bench_table.collect([str(sim)], str(cpu))
    print(bench_table.render(table))
    print(summary._speed_facts(table))
```

The table shows `best = 500`, `nenv of best = 8192`, `5x` and `finite = yes`. The summary repeats `5x`. Changing the check to `finite=False` changes the table's finite cell, but the summary still reports `5x`.

Keep raw rates visible. Separately select the fastest eligible run, excluding explicit `BAD_STATE` and CPU runs with `nonfinite_envs > 0`. Show missing diagnostics as unknown. Label the independent comparison with its batch size and step count. A clean last step alone cannot establish stability throughout the window.

**Regression test.** For this fixture the raw peak stays 500. Excluding the flagged run leaves 200, or 2x. If the only CPU run also has a non-finite state, withhold the ratio in both outputs. Give that decision an explicit status because [the summary currently recomputes a missing ratio](../tools/release_run/summary.py#L184-L188) from the two peaks.

## 2. A non-finite check can return exit status zero

[The existing failure test](../tests/tools/test_bench.py#L869-L881) covers an exception. A numerical failure can instead return a normal result with `finite=False`. In that case [main](../tools/bench/bench.py#L302-L313) records the result and leaves the exit status unchanged.

With the benchmark dependencies installed, run this from the repository root. It exercises the CLI without stepping a model.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from tools.bench import bench

run = dict(scene="arm", nenv=8, env_steps_per_s=100, first_step_s=0.1)
check = dict(scene="arm", nenv=4, steps=2, finite=False,
             qpos_max_abs_error=float("nan"), qvel_max_abs_error=0.0)
with TemporaryDirectory() as d, patch.object(bench, "run", return_value=run), \
        patch.object(bench, "check", return_value=check):
    print(bench.main(["--scenes", "arm", "--nenv", "8", "--check-steps", "2",
                      "--output", str(Path(d) / "out.json")]))
```

I got `0`. Raising `FloatingPointError` from the same mock gives `1`. I would keep writing the report and processing later scenes, then return `1` for an explicitly non-finite result as well. Leave the acceptable error threshold for finite trajectories to the scene owner.

## 3. The same seed gives different action sequences

[The engine](../tools/bench/bench.py#L175-L193) draws one batch of actions per call. [The CPU baseline](../tools/bench/mujoco_baseline.py#L97-L123) draws an entire chunk with environments first. For two environments, three steps and one control, the first environment gets draws 0, 2, 4 in the engine and 0, 1, 2 in the baseline. The [sampler](../tools/bench/scenes.py#L227-L255) uses the requested leading dimensions directly.

```python
import numpy as np

def rng():
    return np.random.default_rng([0, 2])

r = rng()
engine = np.stack([r.uniform(-1, 1, (2, 1)) for _ in range(3)], axis=1)
cpu = rng().uniform(-1, 1, (2, 3, 1))
aligned = rng().uniform(-1, 1, (3, 2, 1)).swapaxes(0, 1)
assert not np.array_equal(engine, cpu)
np.testing.assert_array_equal(engine, aligned)
```

This is fine for throughput under the same action distribution. For a paired trajectory comparison, use a fixed-length replay from identical initial states, draw in time-major order and round actions to float32 on both sides. Match the action hold interval too. With `--steps-per-call K` the engine holds one action for K steps, while the baseline refreshes it every step. Wall-clock warm-up can advance the two simulations by different amounts, so start replay separately.

## Verification scope

I ran the two reporting test modules in isolation with Python 3.13 and pytest 8.4.2. All 30 tests passed. I also exercised the report generator with synthetic records, the CLI with mocked outputs, and the sampler with a single control. These checks cover reporting and input order. I did not run physics kernels or measure Trainium performance.
