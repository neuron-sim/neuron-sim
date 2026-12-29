# Review of `ns.GymBatch` as a training loop

Hokin, this review covers [`e43b8c7`](https://github.com/neuron-sim/neuron-sim/commit/e43b8c7912e832c51644b4c855fe9a92cb67e06d).
I read `GymBatch` the way a policy-training loop would use it, then compared the step underneath it with MuJoCo.

The physics held up: every CPU case I compared matched MuJoCo to round-off (see [Verification](#verification)).
The problems are in the layer above it. **I would fix the first two before anyone trains on `GymBatch`**, because
both feed bad data to a learner without any signal in what `step` returns.

| Priority | Finding | Observed result |
| --- | --- | --- |
| High | A diverged row is not reported and may never restart | NaN observation and reward on every step, `terminated=False`, nothing in `info` |
| High | A NaN action becomes zero control | Finite observation, no flag, no warning |
| Medium | Reset noise ignores joint limits | 473 of 1,000 rows start outside the joint range |
| Medium | One action is always one physics step | `ns.substeps(2)` around `env.step` still advances one 2 ms step |

Findings 1, 2 and 4 behave the same on `device="cpu"` and `device="simulator"`. Finding 3 is host code; I ran it on
the CPU only. All the snippets use this setup and run from the repository root with the base install.

```python
import numpy as np
import neuron_sim as ns

XML = """<mujoco><option timestep="0.002"/><worldbody><body>
  <joint name="h" type="hinge" axis="0 1 0" range="0 1" limited="true"/>
  <geom type="capsule" fromto="0 0 0 0 0 -.3" size=".03" mass="1"/>
</body></worldbody><actuator><motor joint="h" gear="5"/></actuator></mujoco>"""

def raised(env):
    return {name: rows.tolist() for name, rows in env.sim.flags()["decoded"].items() if rows.any()}
```

## 1. A diverged row is invisible to the learner

The engine does its part: the bad row stays isolated and `BAD_STATE` is set. `GymBatch.step` never reads that flag.
Its [`info`](https://github.com/neuron-sim/neuron-sim/blob/e43b8c7912e832c51644b4c855fe9a92cb67e06d/neuron_sim/envs/gym_batch.py#L569-L580) has no health entry, and restart depends only on the user's
callback and the step limit. The usual predicates (`height < 0.8`, `abs(angle) > 2`) are false for NaN, so the row
does not terminate. With `max_episode_steps=None`, the default, it never restarts. With a limit, it returns NaN until
the limit is reached. One such row is enough to turn a batch-mean loss into NaN.

```python
env = ns.GymBatch(XML, nenv=2, autoreset=True,
                  reward=lambda s: -s["qvel"][:, 0] ** 2,
                  terminated=lambda s: s["qpos"][:, 0] > 0.9)
env.reset()
env.sim.write(qvel=np.array([[0.0], [1e30]], np.float32))     # force row 1 to diverge
for _ in range(3):
    obs, reward, terminated, truncated, info = env.step(np.zeros((2, 1)))
print(obs[1], reward[1], terminated[1], info["autoreset"][1], raised(env))
# [nan nan] nan False False {'BAD_STATE': [False, True]}
```

**Suggested change.** Return `info["bad_state"]` on every step. With `autoreset=True`, also restart those rows and mark
them terminated. `final_observation` can keep the NaN values for debugging, but the reward needs a documented finite
value. `flags` should travel with the existing field read, so that Trainium does not pay for a second round trip.

**Regression test.** Diverge one row of three. The next `obs` is finite everywhere, only that row is reported and
restarted, and the other two match a batch that never diverged, bit for bit.

## 2. A NaN action is replaced by zero control

If any control in a row is NaN, [`actuation`](https://github.com/neuron-sim/neuron-sim/blob/e43b8c7912e832c51644b4c855fe9a92cb67e06d/neuron_sim/actuation/core/actuation/reference.py#L35-L36) zeroes every
control in that row. MuJoCo applies the same rule, but it also raises `mjWARN_BADCTRL`. Here no flag is set:
`BAD_STATE` covers only `qpos`, `qvel` and `qacc`. A policy that has started to emit NaN therefore looks like a policy
that chose to do nothing, with finite rewards.

```python
env = ns.GymBatch(XML, nenv=2)
env.reset()
for _ in range(3):
    obs, *_ = env.step(np.array([[1.0], [np.nan]]))
print(obs, raised(env))
# [[0.00370284 0.9256259 ] [0. 0.]] {}
```

**Suggested change.** Keep the zeroing, which protects the other rows, and add a `BAD_CTRL` flag beside `BAD_STATE`.
`GymBatch` can put it in `info` with the flag from finding 1. If a new kernel output is too much for 0.2.0, an
`np.isfinite` check on the host action in `GymBatch.step` is cheap, since the array is already there. That check would
not cover controls written directly through `sim.write`.

**Regression test.** Send NaN in one channel of a two-actuator model. That row is flagged, its controls act as zero, and
the flag clears on the next finite action.

## 3. Reset noise starts rows outside their joint limits

[`_noisy`](https://github.com/neuron-sim/neuron-sim/blob/e43b8c7912e832c51644b4c855fe9a92cb67e06d/neuron_sim/envs/gym_batch.py#L437-L442) adds uniform noise to every hinge and slide joint without looking at
`jnt_range`. Any joint whose start pose is on or near a limit can begin in violation, and the limit constraint then
pushes it out. Here the first step reaches 0.29 rad/s, although the noise itself is at most 0.05 rad/s.
[`JointUniform`](https://github.com/neuron-sim/neuron-sim/blob/e43b8c7912e832c51644b4c855fe9a92cb67e06d/neuron_sim/reset.py#L347-L348) already handles this by cutting the interval to the joint range.

```python
env = ns.GymBatch(XML, nenv=1000, seed=0, reset_noise=0.05)
obs, _ = env.reset()
print((obs[:, 0] < 0).sum())                                  # 473
obs, *_ = env.step(np.zeros((1000, 1)))
print(np.abs(obs[:, 1]).max())                                # 0.289

sim = ns.Sim(XML, nenv=1000)
sim.reset(policy=ns.reset.JointUniform(pos=0.05, vel=0.05, seed=0))
print((sim.read("qpos")["qpos"] < 0).sum())                   # 0
sim.step()
print(np.abs(sim.read("qvel")["qvel"]).max())                 # 0.051
```

**Suggested change.** Give `GymBatch` a `reset_policy=` argument, passed to `Sim.reset(policy=...)` on both explicit and
automatic resets. `reset_noise` can then be shorthand for the clipped version. This also closes a related gap:
autoreset always restarts from `qpos0`, even after `reset(keyframe=0)`, so `FreeBody`, `StateBank` and keyframe starts
cannot be used with `autoreset=True` today.

**Regression test.** With the start pose on a limit, no row starts outside the range after an explicit reset or an
autoreset, and equal seeds still give equal starts.

## 4. The action rate is tied to the physics rate

[`GymBatch.step`](https://github.com/neuron-sim/neuron-sim/blob/e43b8c7912e832c51644b4c855fe9a92cb67e06d/neuron_sim/envs/gym_batch.py#L559) calls `sim.step()` once and then reads `fields` back. A 50 Hz
policy on a 2 ms model needs 10 physics steps per action, so the caller must repeat the action 10 times, running the
callbacks and the host read each time. On Trainium that is 10 round trips where one would do, and rewards and
`max_episode_steps` count physics steps instead of decisions.

`ns.substeps(K)` looks like the answer, but it only groups steps inside a single `sim.step(n)` call. Here `n` is always
1, so it changes nothing, and on the simulator `settings_ignored` stays `None`:

```python
with ns.substeps(2):
    env = ns.GymBatch(XML, nenv=2)                            # same time with device="simulator"
    env.reset()
    env.step(np.ones((2, 1)))
    print(env.sim.read("time")["time"], env.sim.last_run()["settings_ignored"])
# [0.002 0.002] None
```

**Suggested change.** Add `decimation=1` and call `sim.step(decimation)`. Physics-only models can then use `substeps`
and stay on the device for the whole control interval. A free cable needs its `_after_step` work after every physics
step, so that case has to loop or be refused. Document that the reward sees only the last physics step.

**Regression test.** With `decimation=10`, `time` advances by 0.02, `elapsed_steps` by 1, and the state equals ten
`sim.step()` calls under the same control.

## Verification

Run on Linux aarch64 with Python 3.12, NumPy 2.5.5, MuJoCo 4.1.0 and nki 0.8.1.

- **CPU against MuJoCo, float64.** A two-link arm plus a free box resting on a plane, 4 active contacts and up to 40
  constraint rows. Random controls for 120 steps over pyramidal and elliptic cones, `impratio`, condim 1 and 6, a weld,
  a tendon, `implicitfast` and islands off, plus separate unactuated runs with an active joint limit (120 steps) and
  with RK4 (60 steps). The largest `qpos` or `qvel` error was 4.3e-15.
- **NKI simulator against CPU, float32.** Two steps with 4 active contacts, for pyramidal, elliptic, condim 6 and weld
  variants. The largest error was 5.9e-7. This is a short check, not a long-horizon one.
- **Existing tests.** `tests/envs/test_gym_batch_inputs.py`, `tests/envs/test_reset_forward.py` and
  `tests/api/test_gym_batch_scene.py` on the CPU: 81 passed, 10 simulator, compiled or chip tests deselected. None of
  them covers the four cases above.
- **Not tested.** Nothing here ran on Trainium hardware, and I did not measure the round-trip cost in finding 4.
