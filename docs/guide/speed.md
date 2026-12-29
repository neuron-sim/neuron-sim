# Speed settings and benchmarking

This page covers the settings that change how the step runs on the simulator and on trainium, how to see which
route a step took, and how to measure speed with the benchmark in `tools/bench/`. The settings change how the
step program is built and launched, not the model. The reference device (`device="cpu"`, also `"reference"`)
ignores all of them.

## The settings

Every setting is a context manager of the package. Two of them go around the creation of the Sim, because on
trainium they decide how the state is placed on the device. The others go around `sim.step`.

| Setting | Where it goes | Devices it acts on | What it does |
|---|---|---|---|
| `ns.shards(cores=None)` | Sim creation | trainium | Splits a new trainium batch across the first `cores` NeuronCores of one chip; `None` means every core of the first chip (every visible core when fewer are visible). Without it a batch uses one core. |
| `ns.envs_per_partition(count)` | Sim creation (and steps, on the simulator) | simulator, trainium | Packs `count` environments into each SBUF partition of the fused step, so one launch covers 128 × `count` environments per NeuronCore. Default 1. |
| `ns.fused()` | `sim.step` | trainium | Asks trainium to run the whole step as one program where the model allows it. |
| `ns.substeps(K, *, unroll=False)` | `sim.step` | simulator, trainium | Groups `K` complete steps into one launch. |
| `ns.convergence_exit(enabled=True)` | `sim.step` | simulator, trainium | Stops the fused Newton solve once every environment of a launch has converged. |
| `ns.balance_engines(enabled=True)` | `sim.step` | simulator, trainium | Issues every second copy and fill of the fused step on the GpSimd engine. |
| `ns.dense_inertia(enabled=True)` | `sim.step` | simulator, trainium | Keeps the mass matrix dense through the fused Newton solve. |
| `ns.matrix_engine_hessian(enabled=True)` | `sim.step` | simulator, trainium | Computes the fused Newton Hessian on the matrix engine. Implies `dense_inertia`. |

These names are importable from `ns` but are not in `ns.__all__`. Every one is used in a `with` statement;
`unroll` of `substeps` is keyword-only. Their reference is on the
[speed settings API page](../api/settings.md).

```python
import mujoco
import neuron_sim as ns

model = mujoco.MjModel.from_xml_path(str(ns.asset("boxstack")))
model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND      # the Newton settings need islands off

with ns.shards(2), ns.envs_per_partition(2):
    sim = ns.Sim(model, nenv=1024, device="trainium")             # state placed with these settings

with ns.fused(), ns.convergence_exit(), ns.balance_engines():
    sim.step(100)
```

### What each setting does to the results

- `balance_engines`: the results are bit-identical; only the engine that runs those instructions changes.
- `convergence_exit`: environments that have converged are already frozen, so the results equal the
  fixed-round solve at the same tolerance.
- `dense_inertia` and `matrix_engine_hessian`: the results stay within the solver tolerances but are not
  bit-identical, because sums run in another order.
- `substeps(K)`: controls and applied forces stay fixed inside a group of `K` steps, and `sim.read` sees only
  the group boundaries. Split the `sim.step` calls where you need to read or write between steps. When the
  number of steps is not a multiple of `K`, the rest run as single-step launches.

### `ns.fused()`

On trainium, `ns.fused()` first tries the whole step as one program. When that does not fit or cannot be built,
it tries a few larger group kernels, and then the usual per-segment route. `sim.last_run()` says which one
ran (`path` is `"step"`, `"groups"` or `"segments"`) and why it fell back (`fallback_reason`). The simulator and
the reference device do not use it.

### `ns.shards(cores)`

- `cores` is a positive integer or `None` (`ns.errors.SettingError` otherwise).
- `None` (`ns.shards()` with no count) uses the cores of one chip: 8 at LNC=1, 4 at LNC=2, or every
  visible core when fewer are visible. It works on a host with any number of chips.
- An explicit count is used as given. More cores than one chip has, or than are visible, raise `SettingError`
  when the Sim is created.
- A sharded batch needs a physics-only Sim: topic extensions and renders raise
  `ns.errors.UnsupportedSettingError`.
- On trainium, dynamics queries (`dynamics_query`, `task_effective_mass`) and inverse dynamics need one
  core: a sharded Sim raises `ns.errors.UnsupportedSettingError`.
- It works together with `envs_per_partition`.
- `sim.restore`, `sim.set_state`, `sim.fork` and `sim.warmup()` on a sharded trainium Sim keep its cores,
  whatever settings are in force at the call. They copy the state through the host (see
  [State](state.md)).

### `ns.envs_per_partition(count)`

- On trainium the value in force when the Sim is created (`ns.Sim(...)`) holds for that Sim. Another count
  above 1 in force at a later step raises `SettingError`; steps outside the setting are fine.
- Make a packed Sim with `ns.Sim(...)` or `scene.build(...)` inside the setting.
- `sim.forward()` works on a packed Sim. On the simulator it always runs with one environment per partition.
  On trainium it copies the state through the host (the batch is read, run forward unpacked and placed
  again), so it is for setup, not for every step. `scene.build` runs one forward and, on trainium, one
  warm-up the same way.
- On the simulator it is read at every step, so keep it in force around the steps too.
- `count` must be a positive integer (`SettingError` otherwise).

A count above 1 is never dropped: whatever cannot run it raises an error.

- A step that does not fit SBUF raises a `SettingError` that names the largest count that fits.
- A model the fused step cannot build raises `SettingError` or `UnsupportedSettingError` (below).
- Topic extensions and renders need 1 (`UnsupportedSettingError`).
- On trainium, dynamics queries, inverse dynamics, inverse kinematics and indexed resets with a pose stream
  also need 1. `sim.reset(env_ids)` works with any count.
- `sim.restore`, `sim.set_state`, `sim.fork` and `sim.warmup()` work with any count and keep the Sim's own
  count on trainium, inside or outside the setting. On packed trainium state they copy the state through the
  host, like `sim.forward()`.

To find the largest count before creating a Sim, build the fused step on the host. This needs the NKI package
(the `simulator` extra):

```python
import mujoco
import neuron_sim as ns
from neuron_sim.runtime import loader
from neuron_sim.runtime.fused import fused_step

mjmodel = mujoco.MjModel.from_xml_path(str(ns.asset("humanoid")))
model = loader.put_model(mjmodel)                       # the engine model a Sim builds from mjmodel
largest = fused_step.max_envs_per_partition(model)      # 0 when even one environment does not fit
where = fused_step.footprint(model, G=1)                # where the SBUF bytes of each partition go
```

- `fused_step.max_envs_per_partition(m, K=1, unroll=False, *, limit=8, convergence_exit=False,
  balance_engines=False, dense_inertia=False, matrix_engine_hessian=False)` returns the largest count, at most
  `limit`, whose step fits SBUF.
- `fused_step.footprint(m, G=1, K=1, unroll=False, *, ...)` (the same switches) returns a dict with
  `envs_per_partition`, `substeps`, `sbuf_bytes`, `identity_bytes`, `capacity`, `bytes_per_env`, `packed`,
  `slots`, `constants_bytes`, `state_bytes`, `largest` and `early_stores` (outputs stored to HBM right after
  their last block so that their SBUF is reused; only when `G` above 1 does not fit otherwise). A step fits when
  `sbuf_bytes + identity_bytes <= capacity`; a `G` above 1 that does not fit raises
  `neuron_sim.runtime.conv.CapacityError` (a `ValueError`) that names the largest count that fits; inside a
  step through the Sim the same case is the `SettingError` above.

### The switches: where they act

`convergence_exit`, `balance_engines`, `dense_inertia` and `matrix_engine_hessian` are hints. Where they
cannot act they are dropped, the step takes its usual route, and `sim.last_run()["settings_ignored"]` says
why. They act only on whole steps (not `sim.forward()`) of a Sim with no topic extensions or renders,
and when the fused step can build the model. Each also has its own condition:

| Switch | Acts only when |
|---|---|
| `convergence_exit` | the solver is Newton without islands, the model has constraints, tolerance > 0 and iterations > 1 |
| `balance_engines` | always, within the rule above |
| `dense_inertia` | the solver is Newton without islands and the model has constraints |
| `matrix_engine_hessian` | as `dense_inertia`, and the model has pyramidal cones and at most 128 dofs; otherwise only `dense_inertia` acts and the Hessian stays on the Vector engine |

When a switch acts, every step runs as one fused program. With `substeps` above 1, or `envs_per_partition`
above 1, the step is fused anyway, and a model the fused step cannot build raises instead of falling back.

### Islands

MuJoCo models solve with constraint islands by default, and then Newton runs per island. With islands on,
`convergence_exit`, `dense_inertia` and `matrix_engine_hessian` are dropped. Turn islands off first:

- in the MJCF file: `<option><flag island="disable"/></option>`;
- on a `mujoco.MjModel` before `ns.Sim(model, ...)`: `model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND`.

A rigid USD stage is compiled with islands off (see [USD import](usd.md)).

### The reference device

On `device="cpu"` every setting is ignored: the step takes the same route with or without them, and nothing is
refused (a bad argument still raises when the context is entered). This lets the same script run on every
device.

## Errors

Every error of a speed setting is a class of `ns.errors`, and also the builtin error it stands for, so
`except ValueError` and `except NotImplementedError` keep working:

| Class | Also a | Raised when |
|---|---|---|
| `ns.errors.SettingError` | `ValueError` | a setting gets a wrong value (`cores`, `count`, `K`), the count differs from the one the trainium state was placed with, a sharded batch asks for more cores than one chip has, or the fused step cannot run the model and the error was a capacity error |
| `ns.errors.UnsupportedSettingError` | `NotImplementedError` | a setting cannot run this kind of call or Sim: topic extensions or renders with `envs_per_partition` above 1; a sharded trainium Sim with topic extensions, renders, dynamics queries or inverse dynamics; dynamics queries, inverse dynamics and indexed resets with a pose stream on packed trainium state; or the fused step cannot run the model for another reason |
| `ns.errors.InvalidTypeError` | `TypeError` | a switch gets a value that is not a boolean (`enabled`, `unroll`) |

With `substeps` above 1 or `envs_per_partition` above 1 there is no other route, so a model the fused step
cannot run raises. The message starts with the setting, for example `"substeps=2: the fused step cannot run
this model: ..."`, and the original error is the `__cause__`.

## Seeing how a step ran

`sim.last_run()` returns a new dict that describes the last step or forward of that Sim, or `None` before the
first one and after a failed call:

```python
# sim: the trainium Sim of the first snippet on this page
with ns.fused(), ns.dense_inertia():
    sim.step()
run = sim.last_run()
print(run.get("path"), run.get("fallback_reason"), run["settings_ignored"])
```

| Key | Meaning |
|---|---|
| `segment`, `kernel` | the call (`"plan"`) and `None` |
| `device` | `"cpu"`, `"simulator"` or `"trainium"` |
| `execution` | where the steps ran: `"reference"`, `"simulator"` or `"chip"`. On trainium only, `"mixed"` when some segments ran on the host; on the simulator a step with host segments still reports `"simulator"`, so read `steps` for each segment |
| `nstep` | the number of steps of the call (0 for a forward) |
| `steps` | one record per segment, in run order, each with its device. With `before` or `after` terms attached, `sim.step` runs its steps one at a time: `nstep` counts the whole call, `steps` and the other keys describe its last step |
| `path`, `fallback_reason` | the route when the step was fused or grouped, and why it fell back |
| `substeps`, `unroll` | the grouping of steps into launches, on the fused route |
| `envs_per_partition`, `convergence_exit`, `balance_engines`, `dense_inertia`, `matrix_engine_hessian` | the settings the fused step was built with, when any is set |
| `settings_ignored` | always present: `None`, or why a setting in force was dropped |

`sim.warmup()` runs one step and puts the state back, so on trainium the step program is compiled before a
timed loop; `sim.last_run()` then describes that step.

`sim.accounting()` gives the kernel launches and copies of the last step or forward, per segment and per
device. The operators behind the step are listed in the [runtime operators](../operators/runtime.md).

## Benchmarking

`tools/bench/` holds two scripts. Run them from the root of the source tree:

- `python -m tools.bench.bench` times this engine through its public interface, on any of the three devices.
- `python -m tools.bench.mujoco_baseline` times MuJoCo on the CPU with the same scenes, actions and timing.

Both write one JSON report. `tools/bench/README.md` is the full reference.

### Scenes

Every scene moves on every step: random joint forces or random controls are drawn for each step, and the start
states are spread around the rest pose. A held pose would let the solver idle.

| Scene | Model | Solver settings | Islands | Action |
|---|---|---|---|---|
| `humanoid_training` | humanoid | Newton, 8 iterations, 4 line-search steps, tolerance 0 | off | joint forces |
| `humanoid_fall` | humanoid | Newton, 10 iterations, 20 line-search steps, tolerance 1e-5 | off | joint forces |
| `humanoid_native` | humanoid | the model's own | the model's | joint forces |
| `quadruped` | quadruped, from its standing pose | the model's own | the model's | controls over the full range |
| `arm` | hand with a free ball | the model's own | the model's | controls over the full range |
| `boxstack` | four boxes | the model's own (Newton) | off | forces on the boxes |

Start states: 16 distinct states per scene, tiled over the environments. The table lives in
`tools/bench/scenes.py`; both scripts read it.

### How a measurement is timed

For each scene and each environment count:

1. Build the simulation and write the start states: `build_s`.
2. One call, then a sync: `first_step_s`. On the simulator and on trainium it includes compiling and loading
   the kernels.
3. Calls for `--warmup-s` seconds of wall clock, then a sync. Not counted.
4. Calls until `--record-s` seconds have passed, then a sync. Only this window counts.

A call writes fresh random actions for every environment and then steps: `sim.step(--steps-per-call)` in
`bench` (one action held for those steps), `--chunk-steps` steps of every environment in `mujoco_baseline` (a
new action every `--hold-steps` steps, default 1). Both draw the actions time-major and round them to float32,
so with the same seed and `--hold-steps` equal to `--steps-per-call` every environment gets the same action at
the same step on both sides. A sync is a one-environment read of
the state, so no queued work leaks across a window edge. The rate is
`env_steps_per_s = calls × steps per call × environments / seconds`.

### Commands

```
# The reference device, on any machine.
python -m tools.bench.bench --device reference --nenv 1,8,64 --output results/reference.json

# The NKI simulator (slow): few environments and short windows.
python -m tools.bench.bench --device simulator --scenes humanoid_native --nenv 1,128 \
    --warmup-s 0 --record-s 1 --output results/simulator.json

# Trainium, with a check against MuJoCo and the price of the hardware.
python -m tools.bench.bench --device trainium --fused --cores 8 --check-steps 100 \
    --price-per-hour PRICE --output results/trainium.json

# The speed settings, on the same scenes.
python -m tools.bench.bench --device trainium --fused --cores 8 --envs-per-partition 2 \
    --output results/trainium-g2.json
python -m tools.bench.bench --device trainium --fused --cores 8 --scenes humanoid_fall,boxstack \
    --convergence-exit --output results/trainium-exit.json

# MuJoCo on the CPU, with every core of the host.
python -m tools.bench.mujoco_baseline --price-per-hour PRICE --output results/cpu.json
```

`bench` takes `--device reference`, `simulator` or `trainium` (default `reference`). Its other options:
`--scenes` (default `all`), `--nenv` (default `1,8,64,128,512,1024,2048,4096,8192`), `--warmup-s` (default 10),
`--record-s` (default 5), `--steps-per-call` (default 1), the settings `--fused`, `--substeps K`,
`--cores N`, `--envs-per-partition G`, `--convergence-exit`, `--balance-engines`, `--dense-inertia` and
`--matrix-engine-hessian`, then `--check-steps N` (default 0, off), `--price-per-hour`, `--seed` (default 0)
and `--output` (required). The settings are entered around both the creation of each simulation and its steps.

`mujoco_baseline` takes `--scenes`, `--nenv`, `--warmup-s`, `--record-s`, `--seed`, `--price-per-hour` and
`--output` as above, plus `--threads` (default: every CPU of the host, one `MjData` each), `--chunk-steps`
(default 50) and `--hold-steps K` (default 1; `--chunk-steps` must be a multiple of K).

### The JSON report

Both scripts write one object: `schema`, `kind` (`neuron_sim` or `mujoco_cpu`), `environment` (time, host,
CPU count, load average, processor, Python, platform and package versions), `arguments`, `runs`, and `checks`
(`bench` only) or `mujoco` and `threads` (`mujoco_baseline` only). The report is written again after every
run, so a stopped benchmark keeps what it measured. A failed run is recorded as `{"scene", "nenv", "error"}`
and the others go on; the exit status is 1 when any run or check failed, a check whose state did not stay
finite included.

Each run record holds:

- what ran: `scene`, `nenv`, `device`, `dt`, `options` (the solver settings in force), `action`, and in
  `bench` `settings` (the speed settings asked for) and `route` (the run record keys above,
  `settings_ignored` included);
- the timing: `calls`, `seconds`, `warmup_calls`, `warmup_s`, `build_s`, `first_step_s`,
  `compile_estimate_s`;
- the rates: `env_steps`, `env_steps_per_s`, `realtime_factor`, `env_steps_per_dollar` (null without a price);
- the work done: `mean_ncon` (contacts per environment), `mean_solver_niter` (solver iterations per
  environment), and in `bench` `flags_nonzero`, `flags_set`, `overflow` and `sbuf_peak`;
- whether the state stayed sound: `nonfinite_envs` (environments whose state is not finite at the end), and in
  `bench` the `BAD_STATE` count of `flags_set`.

With `--check-steps N`, `bench` steps up to 4 environments of each scene `N` times next to MuJoCo in double
precision, from the same states with the same actions, and records whether every state stayed finite and the
largest and final absolute `qpos` and `qvel` differences.

### What a published number states

A speed number means nothing without its method. Each published number states:

- the hardware: the instance or host, the device (`reference`, `simulator` or `trainium`), the NeuronCores or
  CPU threads used, and the price per hour with its date and source when a per-dollar figure is given;
- the software: the `environment` block of the report (package versions included);
- the scene and its solver settings (`options`), and the speed settings (`settings` and `route`, with any
  `settings_ignored`);
- the environment count and the steps per call;
- the work done: `mean_ncon` and `mean_solver_niter`, so that a scene with no contacts or a solver that stops
  at once is not compared with real work;
- that the run itself stayed sound (no `BAD_STATE`, `nonfinite_envs` 0): a flagged run's rate is not a result;
- how the results were checked: the `checks` records of `--check-steps` next to the rate, with their own
  environment count and steps, since the check is a separate simulation and not the timed run;
- for a comparison with the CPU baseline: the baseline run on an idle host (`environment.load_average` near
  zero), with every core, on the same day.

Keep the JSON of each session with its date, so a slowdown shows up when two sessions are compared. Test and
benchmark results for each device are published with each release (see the
[release process](../release-process.md)).

## Example

`examples/speed/speed_settings.py` times each setting against a plain run on a box stack with islands off, and
compares the final `qpos` with the plain run. The reference device ignores the settings, so run it on the
simulator or on trainium:

```
python examples/speed/speed_settings.py --device simulator --nenv 8 --steps 50
```

## Limits

- The reference device ignores every setting.
- `ns.fused()` and `ns.shards()` act on trainium only.
- `envs_per_partition` above 1 and `substeps` above 1 run whole steps of a physics-only Sim; they raise where
  they cannot run. On trainium `envs_per_partition` is fixed when the state is placed.
- `substeps` has no effect on a Sim with topic extensions, terms or renders: their steps run one by one.
- With islands on (the MuJoCo default), `convergence_exit`, `dense_inertia` and `matrix_engine_hessian` are
  dropped.

See also: [devices](../devices.md), the [constraint solver settings](../topics/constraints.md) and the design note
[matrix engine solver](../design/matrix-engine-solver.md).
