# State, resets and randomisation

This page covers how to save and restore the state of a batch, copy environments, branch a new Sim from a
checkpoint, reset environments with a policy, and randomise bodies and contact material per environment. The
code uses `device="cpu"`, the reference device (NumPy on the host). Everything on this page also works with
`device="simulator"` and `device="trainium"` unless a section says otherwise. That includes a trainium Sim
made inside `ns.shards(...)` or `ns.envs_per_partition(G)`: `sim.restore`, `sim.set_state`, `sim.fork` and
`sim.warmup()` keep its cores and packing, whatever settings are in force at the call (see Limits for the
cost).

## Two kinds of environment numbers

Two arguments name environments, and they mean different things:

- `env_ids` are row indices, `0 .. nenv - 1`. `sim.read`, `sim.write`, `sim.reset`, `sim.clone` and the
  randomisation functions take them.
- `labels` are identities: one unique nonnegative integer per environment, chosen by you. Only `sim.save`,
  `sim.restore`, `sim.set_state` and `sim.fork` take them. They say which saved row goes into which row of
  the Sim; they never choose which rows change. `selected=` does that.

## Save and restore

| Call | What it does |
|---|---|
| `sim.save(path, *, labels=None)` | Write the state of every environment to a file. An existing file is replaced. |
| `sim.restore(path, *, labels=None, selected=None, remap=False)` | Load a file written by `sim.save` or `State.save` into this Sim. |
| `sim.get_state()` | Return the same content as an in-memory `ns.State`. |
| `sim.set_state(state, *, labels=None, selected=None, remap=False)` | Put a `State` back. |
| `sim.clone(src_ids, dst_ids)` | Copy whole environments onto other rows of the same Sim. |
| `sim.fork(path, *, labels=None)` | Return a new Sim with this Sim's setup and the state of a file. |
| `ns.load(path, *, like)` | The same as `like.fork(path)`: `ns.load(path, like=sim)`. |

Arguments after `*` are keyword-only: write `labels=...`, `selected=...`, `remap=...` and `like=...`.

```python
import neuron_sim as ns

sim = ns.Sim(ns.asset("humanoid"), nenv=16, device="cpu")
sim.step(100)
sim.save("checkpoint.bin")          # a file you write, in the current folder

sim.step(100)
sim.restore("checkpoint.bin")       # back to step 100

state = sim.get_state()             # the same, in memory
sim.step(50)
sim.set_state(state)

branch = ns.load("checkpoint.bin", like=sim)    # a new Sim with the saved state
branch.step(100)                    # sim is unchanged
```

What a saved state holds, for every environment:

- the integration state of the rigid model: `time`, `qpos`, `qvel`, `act`, `qacc_warmstart`, `ctrl`,
  `qfrc_applied`, `xfrc_applied`, `eq_active`, `mocap_pos` and `mocap_quat`;
- the declared state of every attached topic (the fields its `Options` keep from one step to the next);
- a digest of the model and of the attached Options, and the structure of the model (element names and how
  they connect). The model itself is not in the file.

What is not saved: body positions, contacts, constraint forces and sensor values. Restored rows run `forward`,
so these are rebuilt and match the saved state. Steps taken after a restore give bitwise the same results as
steps taken after the save.

Rules:

- Restoring needs a Sim built from the same model, with the same dtype and the same attached Options.
  Anything else raises `ns.errors.StateError`, with a message that says what must match.
- The terms of the Options (`Options(terms=...)`, such as `disturbance_event`) are part of that: the same terms
  in the same order with the same effective constants, those given at attach with every `sim.configure` applied
  since. A state saved with other constants (an opposite force, say) is refused. To branch with other constants,
  restore into a Sim with the saved ones, then call `configure`.
- A model with MuJoCo `history` or `userdata` cannot be saved or restored (`StateError`).
- Nothing changes when `restore` or `set_state` raises.
- A missing file raises `FileNotFoundError`.

### Labels and selected rows

`labels` give every row a stable identity. `selected` is a `(nenv,)` boolean mask of the rows to restore.

```python
import numpy as np
import neuron_sim as ns

sim = ns.Sim(ns.asset("humanoid"), nenv=4, device="cpu")
sim.save("labelled.bin", labels=[10, 11, 12, 13])     # every row is saved, with its identity
sim.step(100)

# Row i receives the saved row whose label is labels[i]; only rows 0 and 2 change.
sim.restore("labelled.bin", labels=[13, 12, 11, 10], selected=np.array([True, False, True, False]))
```

- `save(labels=...)`: one unique nonnegative integer per environment, in row order. Without labels, rows are
  matched by position.
- `restore(labels=...)`: the identity of each row of this Sim, in row order. The default is `0 .. nenv - 1`.
  Every restored row's identity must be in the file.
- `selected`: rows where it is True are restored. The others keep their state and are not recomputed.
- A `State` from `sim.get_state()` has the positional identities `0 .. nenv - 1`.

### Restoring into a re-ordered model

`remap=True` restores a file saved from a model whose bodies, joints, actuators and other named elements were
put in another order:

- every element must still exist, with the same name and the same connections;
- only the layout is compared, not physics parameters;
- topic state cannot be remapped, so neither the file nor the Sim may hold any;
- the file must be a version 3 file (the format `sim.save` writes);
- `remap` must be a bool (`ns.errors.InvalidTypeError` otherwise).

With an unchanged model, `remap=True` makes no difference.

What a restore does not take from the file:

- Render inputs (texture coordinates, materials) and render term state (exposure, temporal history) are not
  saved. A restore, `set_state`, `fork`, `ns.load` and `warmup` keep the Sim's own. Images rendered after a
  restore can therefore differ from those rendered after the save; physics does not.
- A partial restore keeps each destination row's own cloth and FEM `env_id`.
- With a sensor schedule (`ns.sensors.Options(delay=...)`), a restored row that had stepped since its last
  reset shows the held (delayed) readings, as the saved Sim did. A row that never stepped shows the raw
  readings.

### States in memory

`ns.State` is an immutable snapshot in the same format as a state file.

| Member | What it gives |
|---|---|
| `state.nenv` | number of environments |
| `state.fields` | names of the saved fields, in file order |
| `state.arrays`, `state["qpos"]` | read-only arrays with the environment axis first; copy one to change it |
| `state.to_bytes()` | the exact bytes of the state file |
| `ns.State.from_bytes(payload)`, `ns.State(payload)` | a State from those bytes |
| `state.save(path)` | write the file; `sim.restore(path)` reads it |
| `ns.State.load(path)` | read a file written by `sim.save` or `State.save` |

A malformed payload (bad header, wrong length, wrong digest) raises `StateError`. `sim.set_state` with anything
but a `State` raises `InvalidTypeError`.

### A step that fails part way

With terms (`Options(terms=...)`), `sim.step()` runs the before terms one at a time, then the physics step,
then the after terms. Each term saves its outputs as soon as it returns, and nothing is rolled back. When a
later term or the physics step raises, the writes of the terms that already ran stay in place, and so do
the steps of the same call that already finished. Stepping again then applies those terms a second time.

The error says what already happened in a note: read `error.__notes__`. It names the failing step, whether
its physics step ran, and the terms that already wrote. To undo them, keep a state before stepping:

```python
state = sim.get_state()
try:
    sim.step()
except ValueError as error:
    print(error.__notes__)          # which step failed and which terms already wrote
    sim.set_state(state)            # put every environment back as it was before the call
```

### Warm-up: one step, then the state put back

`sim.warmup()` runs one step and puts every environment back as it was: the state, the reset counts and the
time. On trainium the first step compiles the step program, so calling it before a timed loop moves that
time out of the loop. `scene.build` calls it for you (its `warmup` argument).

```python
sim = ns.Sim(ns.asset("humanoid"), nenv=64, device="trainium")
sim.warmup()                        # True: the step program is compiled now
```

It returns `False`, with a warning, when the state cannot be saved or restored (a model with MuJoCo `history`
or `userdata`); nothing runs then, and the first `sim.step()` compiles the step program.

### Copy environments

`sim.clone(src_ids, dst_ids)` makes row `dst_ids[i]` an exact copy of row `src_ids[i]`:

```python
# sim: the Sim of the first snippet of "Save and restore"
sim.clone([0, 0, 0], [1, 2, 3])     # rows 1, 2 and 3 become copies of row 0
```

- Every batch field and the declared state of every attached topic are copied.
- All source rows are read before any destination row is written.
- A source may appear several times; a destination at most once.
- A row may be both a source and a destination only when it is copied onto itself
  (`InvalidArgumentError` otherwise).
- Kinematic fields are copied as stored. Call `sim.forward(env_ids=dst_ids)` (or step) before reading them.
- Reset values and reset counts are not copied: the destination rows keep their own, so `sim.reset(dst_ids)`
  returns them to their own start.
- Render inputs (texture coordinates, materials, render term state) are copied, so a destination row renders
  like its source.
- Each row keeps its own environment identity: cloth and FEM `env_id` and the randomize record's `env_ids`
  are not copied. The randomize draws, episodes and installed tables are copied, so a destination row steps
  with its source's values until its next reset draws its own.
- Values a topic keeps on the host for each row move with the row too. For a free cable these are its
  controls (for example a per-environment `external_force`), its last committed snapshot and its target, so
  `sim.solver("cable").committed()` gives the destination the source's last commit and every later frame is
  bound with the source's settings. A cable tied to rigid bodies on trainium moves its controls and link
  settings the same way.

### Branch a new Sim from a checkpoint

```python
# sim: the Sim of the first snippet of "Save and restore"
sim.save("checkpoint.bin")
branch = sim.fork("checkpoint.bin")
also = ns.load("checkpoint.bin", like=sim)
branch.step(100)                    # sim and also are unchanged
```

- The new Sim has the same model, device, dtype, number of environments and attached Options as the Sim it
  is made from, and the state of the file.
- It owns all of its state: stepping, writing, resetting or attaching to one never changes the other.
- The file must come from a Sim with the same model, dtype, attached Options and number of environments.
- `fork` takes `labels=` as `restore` does. `ns.load` takes no labels.
- Topic handles (`branch.solver(...)`) are the new Sim's own. Entity and camera handles are made again on
  first use.

### File format

One JSON header line, then the bytes of each field in header order (C order), then a 32-byte SHA-256 digest.
`sim.save` and `State.save` write version 3, whose digest covers the header and the fields. Files of versions
1 and 2 are still read.

## Resets

```python
# sim: a Sim of ns.asset("humanoid"), whose model has keyframes
sim.reset()                         # every environment
sim.reset([0, 5])                   # rows 0 and 5
sim.reset([0, 5], keyframe=0)       # from the model's first keyframe
```

`sim.reset(env_ids=None, *, qpos=None, qvel=None, keyframe=None, policy=None)`:

- `env_ids`: rows to reset; default all.
- `qpos`, `qvel`: start positions `(len(env_ids), nq)` and velocities `(len(env_ids), nv)` instead of the
  model's `qpos0` and zeros. They follow the rules of `sim.write` (a NumPy array of the Sim dtype).
- `keyframe`: index of a model keyframe to start from. The keyframes of a robot added with
  `scene.add_robot` are not model keyframes: read one with `entity.keyframe(name)` and write it with
  `entity.set_qpos(pose["qpos"], zero_velocity=True)` after the reset (see [Robotics](robotics.md)).
- `policy`: a callable that chooses the start state of each reset row (below).

Attached topics restore their own declared state as well. That includes render inputs (texture coordinates,
materials, render term state), which go back to their attach-time values on every device: a texture written
after attach must be written again after a reset. Kinematic fields are not recomputed: call `sim.forward()`
before reading them, or `sim.forward(env_ids=rows)` to recompute only the reset rows (every other row keeps
its stored values). `GymBatch`, `GymStep`, `SceneStep` and `BackendStep` do this for the rows they reset.

### Reset policies

A policy receives the start state the reset would use and returns new values. `ns.reset` holds these:

| Policy | Arguments (defaults) | What it does |
|---|---|---|
| `ns.reset.JointUniform` | `pos=0.0, vel=0.0, joints=None, seed=0` | Uniform offsets on hinge and slide joints, kept inside the joint range. `pos` and `vel` are a half-width, one half-width per joint, or `(J, 2)` ranges. Default joints: every hinge and slide. |
| `ns.reset.FreeBody` | `pos=0.0, rot=0.0, lin=0.0, ang=0.0, joints=None, seed=0` | Uniform offsets on free joints, per axis, in each body's start frame: translation, rotation vector, linear and angular velocity. Default: every free joint. |
| `ns.reset.RigidTransform` | `rotation, translation, bodies=None, pivot=None, linear=None, angular=None` | One rigid move of free root bodies, shared or given per environment. Nothing is random. |
| `ns.reset.StateBank` | `qpos, qvel, act=None, weights=None, seed=0` | Start each row from a saved state drawn from a bank of `B` rows, with optional weights. |
| `ns.reset.InitialNoise` | `ranges, seed=0` | Offsets on chosen joint coordinates: `{("qpos" or "qvel", joint): (low, high)}`. |
| `ns.reset.Chain` | `*policies` | Apply several policies in order; each sees the start updated by the ones before it. |

```python
import numpy as np
import neuron_sim as ns

sim = ns.Sim(ns.asset("humanoid"), nenv=16, device="cpu")
ids = np.arange(16)
sim.reset(ids, policy=ns.reset.JointUniform(pos=0.1, vel=0.1, seed=3))

saved = sim.read("qpos", "qvel")
sim.reset(ids, policy=ns.reset.Chain(
    ns.reset.StateBank(saved["qpos"], saved["qvel"], seed=3),
    ns.reset.FreeBody(pos=[0.05, 0.05, 0.0], seed=4),
))
```

Random draws are made on the host. `JointUniform`, `FreeBody` and `StateBank` draw from a counter-based
stream addressed by the seed, a channel of the policy, the environment id, the episode and the sample. Each of
these three draws on its own channel, so two of them with the same seed do not repeat each other.
`InitialNoise` draws from a hash of the seed, the environment id, the episode and the joint; it has no channel.
`RigidTransform` draws nothing. Every policy gives the same values for the same seed, row and episode on every
device, in any order of `env_ids`.

### Your own policy

Any callable with this signature is a policy:

```python
# sim: a Sim of ns.asset("humanoid"); qpos[:, 2] is the height of its free root body
def lift(sim, env_ids, start, episodes):
    qpos = start["qpos"].copy()
    qpos[:, 2] += 0.05 * (episodes % 3)
    return {"qpos": qpos}

sim.reset([0, 1], policy=lift)
```

- `env_ids`: the `(k,)` integer array of the rows being reset, in the order given.
- `start`: read-only `(k, nq)`, `(k, nv)` and `(k, na)` arrays under `"qpos"`, `"qvel"` and `"act"`, in the
  Sim dtype: the start without the policy (model start, keyframe, or the given `qpos` and `qvel`).
- `episodes`: a `(k,)` uint32 array, the reset count of each row (below).
- The result holds some of `"qpos"`, `"qvel"` and `"act"`, each with the shape and dtype of its `start`
  entry. Fields left out keep their start values. Any other key raises `ns.errors.FieldError`; a result that
  is not a dict raises `InvalidTypeError`.

### Reset counts

`episodes` is the number of earlier resets of each row, the reset made when the Sim was built included, so
the first call sees 1. `sim.reset_counts(env_ids=None)` returns the counts as a new `(n,)` uint32 array: a
new Sim reads 1 everywhere, and a policy called for a row sees the count before that reset adds one.

```python
sim = ns.Sim(ns.asset("humanoid"), nenv=3, device="cpu")
sim.reset([1])
sim.reset_counts()                  # array([1, 2, 1], dtype=uint32)
```

- Every reset adds one to the count of each reset row. A row given twice in one call counts once.
- Counts belong to one Sim and are not saved in state files.
- `sim.restore` and `sim.set_state` keep the counts of the Sim they restore into.
- `sim.fork` and `ns.load` copy the counts of the Sim they are called on.
- `sim.clone` keeps the counts of the destination rows.

So a Sim resumed from a file does not repeat the reset draws the saved Sim would have made. To get the same
draws after a resume, give the policy your own episode numbers, for example by wrapping it:

```python
# policy: your policy; my_episodes: your (nenv,) array of episode numbers, kept with your checkpoint
def resumed(sim, env_ids, start, episodes):
    return policy(sim, env_ids, start, my_episodes[env_ids])
```

## Randomisation

`ns.randomize` draws body mass, centre of mass, inertia, payloads and contact material per environment. There
are two ways to use it: host functions that draw once, and a step switch that draws again on every reset.

### Host functions

The body functions write into the per-environment body tables of `ns.rigid.Options(body_override=True)`,
which must be attached (`ns.errors.NotAttachedError` otherwise).

```python
import neuron_sim as ns

sim = ns.Sim(ns.asset("humanoid"), nenv=64, device="cpu", options=[ns.rigid.Options(body_override=True)])
legs = ["thigh_right", "shin_right", "foot_right", "thigh_left", "shin_left", "foot_left"]
# mass scale, centre-of-mass offset and shape scale of each leg body, all in one call
ns.randomize.inertia(sim, mass=(0.8, 1.2), com=(-0.01, 0.01), shape=(0.9, 1.1), bodies=legs, seed=7)
# a 0.5 kg point mass on the torso, a body the call above leaves alone
ns.randomize.payload(sim, "torso", 0.5, pos=(0, 0, 0.05))
masses = sim.solver("rigid").read("body_mass")["body_mass"]
```

Each call starts again from the model's values for the bodies it touches (see the rules below). That is why
the snippet gives all the quantities of the legs in one call and puts the payload on a different body. A
second call on a leg, or a `payload` on a leg, would replace that leg's draw.

| Function | Signature | What it draws or writes |
|---|---|---|
| `ns.randomize.inertia` | `(sim, *, mass=None, com=None, shape=None, bodies=None, env_ids=None, seed=0, episode=0, channel=0, persist=True)` | Mass scale, centre-of-mass offset (body frame, metres) and scale of the mass distribution along the body axes. Give at least one. |
| `ns.randomize.mass` | `(sim, scale=(0.8, 1.2), **kwargs)` | `inertia` with `mass=scale`; the inertia tensor scales with the mass. |
| `ns.randomize.com` | `(sim, offset=(-0.01, 0.01), **kwargs)` | `inertia` with `com=offset`. |
| `ns.randomize.payload` | `(sim, body, mass, *, pos=(0, 0, 0), inertia=None, env_ids=None, persist=True)` | Mount a rigid payload (default a point mass) on one body. |
| `ns.randomize.redistribute` | `(sim, bodies, delta, *, lower=None, upper=None, preserve_com=True, positions=None, env_ids=None, persist=True)` | Move mass between a group of bodies, keeping the group's total mass and, by default, its centre of mass. |
| `ns.randomize.material` | `(model_or_sim, *, friction=None, solref=None, solimp=None, geoms=None, env_ids=None, seed=0, episode=0, channel=0)` | Contact material tables per environment, returned without changing the Sim. |
| `ns.randomize.apply_material` | `(sim, tables, *, env_ids=None, persist=True)` | Install material tables, such as those of `material`, for the steps that follow. Needs the step switch below with a material range. |
| `ns.randomize.stream` | `(seed, env_ids, episodes, *, channel=0, size=1, counts=None, dtype=np.float64)` | The raw counter-based samples in `[0, 1)` every draw uses, and the next positions. |

Rules of the body functions:

- Each call starts from the model's own body values, so calls never add up: a call replaces the bodies it
  touches on the rows it is given and leaves every other body and row as it is. To change several
  quantities of one body, give them in one call. `redistribute` writes mass and inertia and puts the
  group's centres of mass back to the model's (`body_ipos`), so the centre it keeps is the model's, also
  after a reset.
- With `persist=True` (the default) the written rows also become what `sim.reset` restores for those rows.
  With `persist=False` the reset values stay those at attach, or those of the last call with `persist=True`.
- A draw that gives a non-physical body (a mass or scale that is not positive) raises
  `InvalidArgumentError`, names the rows and writes nothing.
- They return the new rows of `body_mass`, `body_ipos` and `body_inertia` (`redistribute`: `body_mass` and
  `body_inertia`; its bodies' `body_ipos` are the model's).

`material` only returns the tables. `apply_material` installs them in the step, through the step switch
below, which must be attached with a material range (`friction`, `solref` or `solimp`). To use your own
tables without any draw, attach the switch with a zero range and no draw on reset:

```python
sim = ns.Sim(ns.asset("humanoid"), nenv=64, device="cpu",
             options=[ns.randomize.Options(friction=(0, 0), on_reset=False)])
tables = ns.randomize.material(sim, friction=(-0.2, 0.2), seed=7)
ns.randomize.apply_material(sim, tables)        # every row; env_ids= picks rows
```

- `tables` holds any of `"geom_friction"` `(n, ngeom, 3)`, `"geom_solref"` `(n, ngeom, 2)` and
  `"geom_solimp"` `(n, ngeom, 5)`, one row per entry of `env_ids`. They are cast to the Sim dtype and used as
  given, without clamping. Tables that are not given, and other rows, keep their values.
- With `persist=True` (the default) the written rows also become what `sim.reset` restores. A reset with
  `on_reset=True`, or `sim.solver("randomize").draw`, draws new values over them.
- Without the switch it raises `ns.errors.NotAttachedError`; with a switch that has no material range,
  `ns.errors.OptionsError`.

### The step switch

`ns.randomize.Options` draws body and contact-material values on the host: for every row when it is attached,
again for the rows of every `sim.reset` (with `on_reset=True`, the default), and on
`sim.solver("randomize").draw`. The step program then installs the drawn values, on every device:

```python
import neuron_sim as ns

sim = ns.Sim(ns.asset("humanoid"), nenv=64, device="cpu")
sim.attach(ns.randomize.Options(mass=(0.8, 1.2), friction=(-0.2, 0.2), seed=3))
sim.reset([0, 5])                   # rows 0 and 5 get a new episode and new values
values = sim.solver("randomize").read("body_mass", "geom_friction", "episodes")
```

| Field | Default | Meaning |
|---|---|---|
| `mass` | `None` | `(lo, hi)` multiplicative scale of body masses, both positive |
| `com` | `None` | `(lo, hi)` or `(3, 2)` additive offset of body centres of mass, metres, body frame |
| `shape` | `None` | `(lo, hi)` or `(3, 2)` scale of the mass distribution along the body axes, positive |
| `friction` | `None` | `(lo, hi)` or `(3, 2)` additive offsets of geom friction (sliding, torsional, rolling) |
| `solref` | `None` | `(2, 2)` additive offsets of geom `solref` |
| `solimp` | `None` | `(5, 2)` additive offsets of geom `solimp` |
| `bodies` | `None` | body names or ids for the body ranges; default every body but the world |
| `groups` | `None` | `(ngeom,)` group of each geom; geoms of one group share one material draw; default one group |
| `seed` | `0` | stream key in `[0, 2**32)` |
| `channel` | `0` | second stream key in `[0, 2**32)` |
| `on_reset` | `True` | every `sim.reset` draws a new episode for the rows it resets; `False`: a reset restores the reset record, episode 0 included, and draws nothing |

Give at least one range (`ns.errors.OptionsError` otherwise). The handle `sim.solver("randomize")` has:

- `read(*fields, env_ids=None)`: the drawn values and the stream address of each row (`episodes`,
  `body_mass`, `geom_friction`, ...);
- `draw(env_ids=None, *, episode=None)`: draw new values now; by default one episode more than the row holds.
  With `on_reset=False` a reset puts the episode back to 0, so after a reset pass `episode=` to get new values;
- `reset(env_ids=None)`: the same as `draw`;
- `save(path)` and `restore(path)`: the random streams alone, as an `.npz` file.

Composition: the switch replaces the centre-of-mass pass, so it cannot be attached together with
`ns.rigid.Options(body_override=True)`. `sim.attach` refuses the pair with `OptionsError`. With a material range
it also sets the contact material of the step, so another attached topic that sets contact material is refused
the same way.

### Randomisation after a restore

The drawn values and each row's episode are topic state of the switch, so `sim.save` and `sim.get_state` carry
them. With `on_reset=True` (the default), a reset reads the row's episode from that record and moves on to the
next one. So when every row is
restored onto itself (no `labels` or `selected` that move a row) by `sim.restore`, `sim.set_state`, `sim.fork`
or `ns.load`, the switch continues exactly as the saved Sim would have: the next reset of a row draws the same
values the saved Sim would have drawn. A saved row restored onto another row keeps its installed values and
episode until its next draw, which uses the destination row's identity (each row's identity is its row index).

This is different from the reset counts that reset policies see, which are not saved (see
[Reset counts](#reset-counts)). Because the switch holds topic state, a file of a Sim with the switch attached
cannot be restored with `remap=True`.

### Same numbers on every device

Every draw is addressed by `(seed, channel, environment row, episode, sample position)`. The same address
gives the same numbers on every device, in any row order and with any other rows selected. The host functions,
the reset policies and the step switch all draw on the host; the step switch installs its values inside the
step program on the reference device, the simulator and trainium.

## Examples

- `examples/state/save_restore_fork.py`: `save` and `restore`, `get_state` and `set_state`, `clone`, `fork`,
  `ns.load`, labels with `selected`, and the refusal of a file from another model.

  ```
  python examples/state/save_restore_fork.py
  ```

- `examples/randomize/randomize_and_reset.py`: host draws, the step switch, `ns.reset` policies and a custom
  policy.

  ```
  python examples/randomize/randomize_and_reset.py
  ```

## Limits

- Reset counts are per Sim and are not saved. A resumed Sim gives a reset policy other episodes than the
  saved Sim would have; wrap the policy as shown above to repeat them. `sim.reset_counts()` reads them.
- `sim.warmup()` needs a state that can be saved; on a model with `history` or `userdata` it skips with a
  warning.
- On a trainium Sim made inside `ns.shards(...)` or `ns.envs_per_partition(G)` with G above 1,
  `sim.restore`, `sim.set_state`, `sim.fork` and `sim.warmup()` keep the Sim's own cores and packing, not
  the settings in force at the call. They copy the state through the host: it is read, recomputed on one
  core with one environment per partition, and placed again as the Sim had it. That costs a few host round
  trips per call, so use them for setup and checkpoints, not every step. On the simulator they work inside
  `ns.envs_per_partition` too.
- MuJoCo `history` and `userdata` are not covered by saved states; a model that has them cannot be saved.
- `remap=True` restores the integration state only; files with topic state cannot be remapped.
- The step switch and `ns.rigid.Options(body_override=True)` cannot be attached to one Sim.
- `sim.fork` and `ns.load` need a file with the same number of environments as the Sim they are called on.
- A restore, `set_state`, fork or load of a Sim with a free cable puts back each row's bound cable grid. A row
  saved before its first step, or between `sim.solver("cable").write()` and the next step, reports its bound
  frame and refuses a second write until it steps. On trainium only the first case holds.
- A saved state does not hold the controls a free cable keeps on the host (those given to
  `sim.solver("cable").write(...)` or `ns.cable.Options(controls=...)`). The first step after a restore or
  `set_state` binds the restored rows with this Sim's controls, on every device and whatever point the state was
  saved at (after a step, between a write and the next step, or before the first step); the saved grid is kept. A
  fork or load steps with the controls of the Sim it was made from. `sim.reset(env_ids)` follows the same rule:
  the reset rows go back to the grid of `ns.cable.Options` and step with this Sim's controls from their first step
  after the reset.

See also: the API pages [Sim](../api/sim.md), [State](../api/state.md), [load](../api/load.md),
[reset](../api/reset.md) and [randomize](../api/randomize.md), and the [io operators](../operators/io.md).
