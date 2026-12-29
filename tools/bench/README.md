# Speed benchmark

Two scripts measure how many environment steps per second a simulation runs:

- `bench.py` times this engine through its public interface, on any of its three devices.
- `mujoco_baseline.py` times MuJoCo on the CPU with the same scenes, actions and timing.

Both write a JSON report. Run them from the repository root.

## Scenes

Every scene moves on every step. Random joint forces or random controls are drawn for each step, and the
start states are spread around the rest pose. A held pose would let the solver idle and make the numbers
look better than real work.

| Scene | Model | Solver settings | Islands | Action |
|---|---|---|---|---|
| `humanoid_training` | humanoid | Newton, 8 iterations, 4 line-search steps, tolerance 0 | off | joint forces, ±20 |
| `humanoid_fall` | humanoid | Newton, 10 iterations, 20 line-search steps, tolerance 1e-5 | off | joint forces, ±50 |
| `humanoid_native` | humanoid | the model's own: 1 iteration, 4 line-search steps | model's | joint forces, ±20 |
| `quadruped` | quadruped, from its standing pose | the model's own | model's | controls over the full range |
| `arm` | hand with a free ball | the model's own | model's | controls over the full range |
| `boxstack` | four boxes | the model's own: Newton, 50 iterations, tolerance 1e-10 | off | forces on the boxes, ±2 |

Notes:

- Joint forces go to every hinge, slide and ball joint. Free joints (a floating base, a loose object) get
  none, except in `boxstack`, whose bodies are all free: there each box gets a random linear force.
- Start states: 16 distinct states per scene, tiled over the environments. Joint positions get normal
  noise with standard deviation 0.05; ball joints are normalised again. Velocities get the same noise.
- The scene table is in `scenes.py`. Both scripts read it, so the settings cannot drift apart.

## How a measurement is timed

For each scene and each environment count:

1. Build the simulation and write the start states. This is `build_s`.
2. One call, then a sync. This is `first_step_s`. On the simulator and on Trainium it includes compiling and
   loading the kernels.
3. Calls for `--warmup-s` seconds of wall clock, then a sync. Not counted.
4. Calls until `--record-s` seconds have passed, then a sync. Only this window counts.

A call writes fresh random actions for every environment and then steps. In `bench.py` a call is
`sim.step(--steps-per-call)`, with one action held for those steps. In `mujoco_baseline.py` a call rolls every
environment forward by `--chunk-steps` steps, with a new action every `--hold-steps` steps (default: every step).

Both scripts draw the actions the same way (`scenes.action_rows`): time-major, one step's actions for every
environment after the other, from a generator seeded with `[--seed, nenv]`, and rounded to float32. So with the
same seed, and `--hold-steps K` in the baseline for `--steps-per-call K` in `bench.py`, environment `e` gets the
same action at step `t` on both sides. The timed runs are still not a paired comparison: the wall-clock warm-up
advances the two by different numbers of steps. The paired comparison is the check (below), which steps both
from the same states with the same actions.

A sync is a one-environment read of the state, so no queued work leaks across a window edge.

The rate is `env_steps_per_s = calls × steps per call × environments / seconds`.

## Commands

Engine, on the NumPy reference device (any machine):

```
python -m tools.bench.bench --device reference --nenv 1,8,64 --output results/reference.json
```

Engine, in the NKI simulator (any machine with `nki` installed). The simulator is slow, so use few
environments and short windows:

```
python -m tools.bench.bench --device simulator --scenes humanoid_native --nenv 1,128 \
    --warmup-s 0 --record-s 1 --output results/simulator.json
```

Engine, on Trainium (a Trainium instance with the Neuron software installed):

```
python -m tools.bench.bench --device trainium --fused --cores 8 --check-steps 100 \
    --price-per-hour 2.24 --output results/trainium.json
```

The speed settings can be compared on the same scenes:

```
python -m tools.bench.bench --device trainium --fused --cores 8 --envs-per-partition 2 \
    --output results/trainium-g2.json
python -m tools.bench.bench --device trainium --fused --cores 8 --scenes humanoid_fall,boxstack \
    --convergence-exit --output results/trainium-exit.json
```

MuJoCo on the CPU, with every core of the host:

```
python -m tools.bench.mujoco_baseline --price-per-hour 2.24 --output results/cpu.json
```

### Options of `bench.py`

| Option | Default | Meaning |
|---|---|---|
| `--device` | `reference` | `reference`, `simulator` or `trainium` |
| `--scenes` | `all` | comma list of scene names |
| `--nenv` | `1,8,64,128,512,1024,2048,4096,8192` | comma list of environment counts |
| `--warmup-s` | 10 | warm-up seconds |
| `--record-s` | 5 | recorded seconds |
| `--steps-per-call` | 1 | steps per `sim.step` call; actions are written once per call |
| `--fused` | off | run the whole step as one fused program (`ns.fused()`) |
| `--substeps K` | 1 | group K steps into one launch (`ns.substeps(K)`) |
| `--cores N` | not set | place Trainium state on the first N NeuronCores (`ns.shards(N)`) |
| `--envs-per-partition G` | 1 | pack G environments into each partition of the fused step |
| `--convergence-exit` | off | stop the fused Newton solve once every environment has converged (Newton without islands, tolerance > 0, iterations > 1; dropped elsewhere, see `route.settings_ignored`) |
| `--balance-engines` | off | spread the fused step's copies and fills over two compute engines |
| `--dense-inertia` | off | keep the mass matrix dense through the fused Newton solve (Newton without islands, a model with constraints; dropped elsewhere, see `route.settings_ignored`) |
| `--matrix-engine-hessian` | off | compute the fused Newton Hessian on the matrix engine; implies `--dense-inertia` (also needs pyramidal cones and at most 128 dofs, else only dense inertia acts) |
| `--check-steps N` | 0 (off) | compare a few environments with MuJoCo in double precision for N steps |
| `--price-per-hour X` | not set | hardware price per hour, for env-steps per dollar |
| `--seed` | 0 | seed of start states and actions |
| `--output PATH` | required | where to write the report |

### Options of `mujoco_baseline.py`

`--scenes`, `--nenv`, `--warmup-s`, `--record-s`, `--seed`, `--price-per-hour` and `--output` work as above.
Also:

| Option | Default | Meaning |
|---|---|---|
| `--threads` | every CPU of the host | rollout threads, one `MjData` each |
| `--chunk-steps` | 50 | steps of every environment per timed call |
| `--hold-steps K` | 1 | hold each action for K steps, as `bench.py --steps-per-call K` does; `--chunk-steps` must be a multiple of K |

## Rules for the CPU baseline

- Run it on an idle host. Nothing else may run: no tests, no builds, no other benchmark.
- Use every core (the default `--threads`). A baseline on a share of the cores understates the CPU.
- Check `environment.load_average` in the report. It should be near zero before the run.
- Run it on the same day as the engine numbers it is compared with.

## The report

Both scripts write one JSON object:

- `schema`: 1.
- `kind`: `neuron_sim` or `mujoco_cpu`.
- `environment`: `utc`, `host`, `cpu_count`, `usable_cpus`, `load_average`, `processor`, `python`,
  `platform`, and `packages` (versions of `neuron_sim`, `mujoco`, `numpy`, `nki`, `neuronx-cc`, `nrtpy`;
  null when not installed).
- `arguments`: the command-line options.
- `runs`: one record per scene and environment count.
- `checks` (`bench.py` only): one record per scene when `--check-steps` is set.
- `mujoco` and `threads` (`mujoco_baseline.py` only).

The report is written again after every run, so a stopped benchmark keeps what it measured. Values that are
not finite are written as null.

### A run record

| Field | Meaning |
|---|---|
| `scene`, `nenv`, `device` | what ran; `device` is `cpu` for the baseline |
| `dt` | time step in seconds |
| `options` | solver settings in force: `timestep`, `solver`, `iterations`, `ls_iterations`, `tolerance`, `islands` |
| `action` | `field` (`qfrc_applied` or `ctrl`) and `scale` |
| `settings` | `bench.py` only: `fused`, `substeps`, `steps_per_call`, `cores`, `envs_per_partition`, `convergence_exit`, `balance_engines`, `dense_inertia`, `matrix_engine_hessian` |
| `threads`, `chunk_steps`, `hold_steps` | baseline only |
| `calls`, `seconds` | the recorded window |
| `warmup_calls`, `warmup_s` | the warm-up |
| `env_steps` | environment steps in the recorded window |
| `env_steps_per_s` | the rate |
| `realtime_factor` | `env_steps_per_s × dt`: simulated seconds per wall-clock second, over all environments |
| `env_steps_per_dollar` | `env_steps_per_s × 3600 / price per hour`; null without a price |
| `build_s` | building the simulation and writing the start states |
| `first_step_s` | the first call with its sync |
| `compile_estimate_s` | `first_step_s` minus the mean recorded call: mostly compiling and loading |
| `mean_ncon` | mean contacts per environment at the end |
| `mean_solver_niter` | mean solver iterations per environment at the end |
| `flags_nonzero`, `flags_set` | `bench.py`: environments with a flag raised at the last step, and the count per flag (`BAD_STATE`: a non-finite or out-of-range state) |
| `overflow` | `bench.py`: each overflow counter summed over environments |
| `sbuf_peak` | `bench.py`: peak on-chip memory of the last call, in bytes, when the device reports it |
| `route` | `bench.py`: how the step ran (`execution`, `path`, `fallback_reason`, `substeps`, `unroll`, the speed settings when used, and `settings_ignored` when a setting was dropped) |
| `notes` | `bench.py`: values that could not be read, with the reason |
| `nonfinite_envs` | environments whose state is not finite at the end (`bench.py`: `qpos` or `qvel`; null when it could not be read) |
| `warnings` | baseline: MuJoCo warning count |

In the baseline, `mean_ncon`, `mean_solver_niter` and `warnings` come from the last environment each thread
stepped, because the rollout reuses one `MjData` per thread.

A failed run is recorded as `{"scene", "nenv", "error"}`, with the error as `"<type>: <message>"`. The other
runs go on. The exit status is 1 when any run or check failed; a check whose engine state did not stay finite
(`finite` false) is a failed check, and the report still holds it.

### A check record

With `--check-steps N`, after the first successful run of each scene, `bench.py` steps up to 4 environments
N times on the chosen device, one step at a time, and the same environments in MuJoCo in double precision.
Both start from the same states and get the same actions. The record holds:

- `scene`, `nenv` (the environments of the check, not of the timed run), `device`, `steps`;
- `finite`: whether every engine state stayed finite;
- `qpos_max_abs_error`, `qvel_max_abs_error`: the largest absolute difference over all steps;
- `qpos_final_abs_error`, `qvel_final_abs_error`: the same at the last step.

Contact-rich scenes diverge slowly from any reference, so compare these over few steps. The check is a separate
simulation: it tells how the step compares with MuJoCo, not whether the timed run's environments stayed sound.
That is what the run's own `flags_set` and `nonfinite_envs` say, and they cover only the last step.

## Comparing numbers

- Per chip: run with `--cores` set to the NeuronCores of one chip.
- Per instance: run with every NeuronCore of the instance, and the baseline with every CPU of the same host.
- Per dollar: pass `--price-per-hour` with the price paid for that hardware, and write down the date and
  the source of the price next to the result.
- Look at `mean_ncon` and `mean_solver_niter` next to the rate. A scene with no contacts or a solver that
  stops at once is not a fair comparison.
- Compare only runs whose own diagnostics are sound: no `BAD_STATE` in `flags_set` and `nonfinite_envs` 0.
  `tools/release_run/bench_table.py` keeps every rate visible, marks the others `(flagged)` or `(unknown)`,
  takes the ratio between the fastest eligible runs, and withholds it, with the reason, when a side has no
  eligible run or the row's check failed or did not run.
- Look at the check records next to the rate. Speed without matching results means nothing.
- Keep the JSON of each session with its date, so a slowdown shows up when two sessions are compared.
