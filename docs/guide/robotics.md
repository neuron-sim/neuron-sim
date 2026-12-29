# Robotics

This page covers the robotics tools: robots in a scene with their keyframes, sites and joints, batched
inverse kinematics, terrains for rough ground, quadrotor drones, and reinforcement-learning batches made from
a scene with `ns.GymBatch`. Code uses `import neuron_sim as ns`.
Devices are `device="cpu"` (the reference device, NumPy on the host; `"reference"` is also accepted),
`"simulator"` (the NKI kernels in the NKI simulator) and `"trainium"` (a NeuronCore); see
[Devices](../devices.md).

## Robots in a scene

`scene.add_robot(file, *, name=None, pos=(0, 0, 0), quat=(1, 0, 0, 0), fixed_base=None, kp=None, kv=None,
control=None, force_range=None, joints=None, world=True)` adds a robot from an MJCF or URDF path, MJCF text, a
shipped model name or a `mujoco.MjSpec`, and returns its entity handle.

```python
import neuron_sim as ns

scene = ns.Scene()
scene.add_plane()
dog = scene.add_robot(ns.asset("quadruped"), name="dog", pos=(0.0, 0.0, 0.05), world=False)
sim = scene.build(nenv=8, device="cpu")

pose = dog.keyframe("standing")                  # {"qpos": (dog.n_qpos,), "qvel": (dog.n_dofs,)}
dog.set_qpos(pose["qpos"], zero_velocity=True)   # every environment starts standing
sim.forward()
```

`entity.set_pos(pos, env_ids=None, *, zero_velocity=False)` and `entity.set_quat(quat, env_ids=None, *,
zero_velocity=False)` move and turn a free base: `(n, 3)` or `(3,)` positions, `(n, 4)` or `(4,)` quaternions
`(w, x, y, z)`, normalised before writing. An entity whose base has no free joint raises `ControlError`.

### The file's world body

- By default everything the file puts directly in its world body comes along: its floor, lights, sites and
  cameras. `pos` and `quat` place the file's world frame, so they move all of it, a floor in the file
  included.
- `world=False` leaves out the geoms, sites, cameras and lights of the file's world body, and the contact
  pairs that name a left-out geom. The file's bodies all stay. Use it when the scene has its own ground: the
  quadruped file above brings a height field, which `world=False` keeps out.
- A world site or camera that a sensor, tendon, actuator or equality of the file names stays, so the file
  still compiles: the quadruped keeps its `origin` site, which its gyro reads. A world geom named that way
  raises `ns.errors.SceneError`, which names the geom and what uses it.
- Names of the file get the prefix `"<name>/"` in the model. The entity accepts them with or without it.

### Keyframes

The file's `<key>` elements are not in the scene model (the scene's state has another size), but the entity
keeps them:

- `entity.keyframes` lists their names, in file order; an unnamed key `k` is `"key<k>"`.
- `entity.keyframe(name)` returns `{"qpos": ..., "qvel": ...}`, new arrays of the Sim dtype in the order of
  `entity.get_qpos()` and `entity.get_qvel()`, ready for `entity.set_qpos` and `entity.set_qvel`.
- A free base is moved by the `pos` and `quat` the robot was added with. A joint the keyframe does not cover
  (a free joint added by `fixed_base=False`) takes its start value and zero velocity.
- For a model loaded with `ns.Sim(path)`, `sim.entity(name).keyframe(...)` gives the model's own keyframes,
  sliced to the entity. An unknown name raises `ns.errors.UnknownNameError`, which lists the keyframes.

### Sites

- `entity.sites` lists the sites on the entity's bodies, in model id order, without the prefix.
- `entity.site(name)` returns the model site id, the index of `site_xpos` and the other site fields.
- `entity.get_sites_pos(sites=None, env_ids=None)` returns the `(n, k, 3)` world positions of the selected
  sites (names or entity-local indices) from the last kinematics pass.

```python
# with the arm of the inverse kinematics example below
tip = arm.get_sites_pos("hand_tip")[:, 0]        # (nenv, 3), world position of the hand_tip site
```

### Joints by name

- `entity.joint(name)` describes one joint of the entity (a `JointInfo`): its `type`, its `qpos` and `qvel`
  columns in the full `qpos` and `qvel` arrays, its `dofs` as entity-local indices, and its `range`
  (`None` when the joint is not limited).
- `entity.dof_names` lists the entity's dofs in dof order, the order of every `dofs=` selection; a ball or
  free joint gives one name per dof, `"<joint>:<k>"`.
- `sim.joint(name)` describes one joint of the whole model: `qpos` and `qvel` are the columns of the full
  `qpos` and `qvel` arrays. In a scene it also takes the short name without the entity prefix when only one
  joint ends with it.

```python
# sim: the Sim of the inverse kinematics example below (a scene robot called "arm")
elbow = sim.joint("arm/elbow")
angles = sim.read("qpos")["qpos"][:, elbow.qpos]     # (nenv, 1)
speeds = sim.read("qvel")["qvel"][:, elbow.qvel]     # (nenv, 1)
```

## Inverse kinematics

`Entity.inverse_kinematics` finds joint positions that bring one or more links of an entity to world-frame
targets, in every environment at once, by damped least squares.

```python
import numpy as np
import neuron_sim as ns

scene = ns.Scene()
scene.add_plane()
arm = scene.add_robot("examples/assets/arm6.xml", name="arm", fixed_base=True, kp=20.0, kv=2.0)
sim = scene.build(nenv=8, device="cpu")

angle = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
targets = np.stack([0.3 * np.cos(angle), 0.3 * np.sin(angle), np.full(8, 0.4)], axis=1)   # (8, 3)
start = np.array([0.0, 0.4, 0.9, 0.0, 0.6, 0.0])
result = arm.inverse_kinematics("hand", pos=targets, local_pos=(0.0, 0.0, 0.02), init_qpos=start)
print(result.converged, result.error)
arm.control_dofs_position(result.qpos)          # hold the pose with the servos
```

`ns.robotics.inverse_kinematics(entity, link, pos, quat, ...)` is the same call with the entity as its first
argument.

### Arguments

`entity.inverse_kinematics(link, pos=None, quat=None, *, local_pos=None, dofs=None, env_ids=None,
init_qpos=None, iters=100, tol=1e-4, damping=1e-2, step_size=1.0, max_step=0.5, pos_weight=1.0,
rot_weight=1.0, respect_limits=True, apply=False, device=None)`

| Argument | Default | Meaning |
|---|---|---|
| `link` | required | one link name or entity-local index, or a sequence of `L` of them |
| `pos` | `None` | position targets in metres, world frame |
| `quat` | `None` | orientation targets `(w, x, y, z)`, world frame; normalised |
| `local_pos` | link origin | `(3,)` or `(L, 3)`: the point in each link frame that should reach `pos` |
| `dofs` | every hinge and slide dof | the dofs the solver may move; others keep their positions |
| `env_ids` | all | environments to solve, in the order of the result rows |
| `init_qpos` | current `qpos` | `(n_qpos,)` or `(n, n_qpos)` starting point, in the order of `get_qpos` |
| `iters` | `100` | most update steps |
| `tol` | `1e-4` | convergence threshold on the error, metres and radians |
| `damping` | `1e-2` | damping of the least-squares step |
| `step_size` | `1.0` | factor on each step |
| `max_step` | `0.5` | longest step (norm of the joint change); `None` for no limit |
| `pos_weight`, `rot_weight` | `1.0` | weights of the position and orientation rows in the solve |
| `respect_limits` | `True` | clamp limited joints to their range after every step |
| `apply` | `False` | write the answer (`set_qpos(..., zero_velocity=True)`, then `sim.forward()`) |
| `device` | the Sim's device | where kinematics and Jacobians run |

At least one of `pos` and `quat` is needed. A row of NaN leaves that link without that target.

### Target shapes

| Links | `pos` | `quat` |
|---|---|---|
| one name or index | `(3,)`, `(1, 3)`, `(n, 3)` (one target per environment) or `(n, 1, 3)` | `(4,)`, `(1, 4)`, `(n, 4)` or `(n, 1, 4)` |
| a sequence of `L` links | `(3,)` (the same for every link), `(L, 3)` or `(n, L, 3)` | `(4,)`, `(L, 4)` or `(n, L, 4)` |

`n` is the number of selected environments. A wrong shape raises `ShapeError`.

### The result

`IKResult` has one row per selected environment:

- `qpos`: `(n, n_qpos)` in the Sim's dtype, the entity's `qpos` columns at the best joint positions found.
  Columns of dofs that were not selected keep their starting values.
- `error`: `(n,)`, the largest over the links of `sqrt(pos_error**2 + rot_error**2)`.
- `pos_error`, `rot_error`: `(n, L)`, metres and radians; 0 where a link has no such target.
- `converged`: `(n,)` bool, `error <= tol`.
- `iterations`: the number of update steps taken.

An environment whose starting entity `qpos` is not finite (a diverged environment) is left out of the solve on
every device. Its `qpos` row is its starting one, `error`, `pos_error` and `rot_error` are NaN in its row and
`converged` is false; the other environments are solved as usual. `apply=True` writes only the solved
environments. A call whose every target row is NaN raises `InvalidArgumentError`. On trainium `env_ids` may
name each environment once: a repeated environment raises `InvalidArgumentError` (use `device="cpu"` or split
the call).

Each environment returns the best joint positions it visited, not necessarily the last. The links of one
call share their dofs: the solver moves the whole chain to satisfy every target together, in the
least-squares sense when they conflict. A target out of reach ends with `converged` false and the closest
pose found. Ball and free joints are not moved; selecting their dofs raises `ControlError`.

`ns.robotics.pose_error(pos, quat, target_pos=None, target_quat=None)` returns the `(..., 6)` world-frame
error the solver uses: the position difference and the rotation vector.

### Where it runs

Each iteration needs the link poses and their Jacobians. They come from the engine's own kinematics
operators, on the device named by `device` (by default the Sim's). The small damped least-squares system of
each environment is solved on the host in float64.

- `device="cpu"`: the NumPy reference, on the host, in float64. Works with any Sim.
- `device="simulator"`: the NKI kernels in the NKI simulator, in float32. It needs a float32 Sim (the
  default dtype).
- `device="trainium"`: the NeuronCore that holds the simulation. It needs a Sim on trainium, on one core,
  with one environment per partition: a Sim built with `envs_per_partition` above 1, or split across
  several cores with `ns.shards`, raises `DeviceError` before anything changes; use `device="cpu"` or
  `"simulator"` there.
  - The candidate joint positions are written to the simulation and a forward pass computes the link poses.
  - The state (`qpos`, `qvel`, `act`, `ctrl`, ...) is saved before the solve and restored after it.
  - A last forward pass recomputes the derived fields (body poses, contacts, sensor values, forces) from
    the restored state. So the state ends as it started, but derived fields read right after a step hold
    forward-pass values, not the values of that step.
- With `apply=False` (the default) the state is left as it was on every device.

## Terrains

`ns.terrain` makes rough ground as a grid of heights in metres, and `scene.add_terrain` adds it as one
height field.

```python
import neuron_sim as ns

terrain = ns.terrain.grid(("flat", "random_uniform", "pyramid_stairs", "stepping_stones"), levels=3,
                          tile_size=(2.0, 2.0), horizontal_scale=0.1, seed=1)
scene = ns.Scene()
scene.add_terrain(terrain)
ball = scene.add_sphere(0.1, name="ball", pos=terrain.origins[2, 1] + (0.0, 0.0, 0.5))
sim = scene.build(nenv=4, device="cpu")
```

### Kinds

`ns.terrain.KINDS` holds the nine built-in kinds: `"flat"`, `"random_uniform"`, `"slope"`,
`"pyramid_slope"`, `"stairs"`, `"pyramid_stairs"`, `"stepping_stones"`, `"discrete_obstacles"` and
`"wave"`. Each has a function of the same name in `ns.terrain` that returns a height array, with its own
keyword parameters (`step_height`, `grade`, `amplitude`, ...). `ns.terrain.difficulty_params(kind,
difficulty)` maps a difficulty in [0, 1] to those parameters.

### Making a terrain

- `ns.terrain.generate(kind="flat", *, size=(8.0, 8.0), horizontal_scale=0.1, difficulty=None, seed=0,
  **params)`: one tile of a kind. Keyword parameters override the difficulty's.
- `ns.terrain.grid(kinds=KINDS, *, levels=5, tile_size=(8.0, 8.0), horizontal_scale=0.1, border=0.0,
  difficulty_range=(0.0, 1.0), seed=0)`: one column of tiles per kind and one row per difficulty level;
  difficulty grows along +Y, from exactly `lo` on the first row to exactly `hi` on the last. Each tile has its own random generator, so changing one tile's kind does not
  change the others.
- `ns.terrain.from_heights(heights, horizontal_scale)`: wrap your own `(rows, cols)` height array.
- Every random choice comes from `seed`, so the same arguments give the same terrain; `seed=None` takes
  fresh entropy.
- The default kinds work at every `horizontal_scale` and difficulty. When a stone of `stepping_stones` and
  its gap together are narrower than one sample (on a coarse grid, such as `horizontal_scale=1.0` at the hard
  levels), both are scaled up to one sample, keeping their ratio.

A `Terrain` holds `heights` (row `i` along +Y, column `j` along +X), `horizontal_scale`, `kinds`,
`difficulties` and `origins`. The grid is centred on its placement point. `terrain.origins[r, c]` is the
centre of tile `(r, c)` with the height there, and `terrain.height_at(x, y)` gives the bilinear height
anywhere (terrain-centred coordinates). Add the placement `pos` and a clearance to start a robot on a tile.

### Adding it to a scene

`scene.add_terrain(terrain="flat", *, name=None, pos=(0, 0, 0), horizontal_scale=None, size=None,
difficulty=None, seed=0, base=1.0, friction=None, rgba=(0.45, 0.5, 0.45, 1), **params)`:

- `terrain` is a kind name (made with `ns.terrain.generate`), a `Terrain`, or a 2-D height array (which
  needs `horizontal_scale`).
- With a kind name: `horizontal_scale` defaults to 0.1 and `size` to `(8, 8)`; `difficulty`, `seed` and
  `**params` shape the kind. `size`, `difficulty` and `**params` are refused with a `Terrain` or an array,
  and `horizontal_scale` is refused with a `Terrain` (it has its own); `seed` is used only with a kind name.
- `base` is the thickness of the solid below the lowest point, in metres.
- `friction` is the sliding friction, or `(sliding, torsional, rolling)`.
- It returns the terrain's name (default `"terrain"`). A terrain is fixed, like a plane, so there is no
  entity handle.

Outside a scene:

- `terrain.to_mjcf(...)` and `ns.terrain.to_mjcf(terrain, *, name="terrain", pos=(0, 0, 0), base=1.0,
  friction=None, rgba=None)` return a complete MJCF model with one height-field geom.
- `ns.terrain.add_to_spec(spec, terrain, ...)` adds one to a `mujoco.MjSpec`.
- `ns.terrain.hfield_arrays(terrain)` gives the arrays behind it.

### Contact with terrains

Contact uses the engine's height-field contact. `ns.terrain.contact_shapes()` returns, for each geom shape,
the devices on which its height-field contact routine is verified. It is computed from the status of the
contact operators, so it follows the engine. It is not a refusal list: no shape that has a routine is refused
by device.

- `"sphere"`, `"capsule"`, `"box"`, `"mesh"`: collide with a height field on every device;
  `contact_shapes()` lists the devices on which each routine is verified.
- `"ellipsoid"`, `"cylinder"`: no device. A model where one can touch a height field is refused at build:
  set those geoms' `contype` and `conaffinity` to 0, or exclude the pair.
- `"plane"`: a plane never touches a height field.

On simulator and trainium the part of the height field a body can touch (its window) must fit in on-chip
memory; a window that is too big raises `CapacityError`. See [Contact](../topics/contact.md).

### Seeing a terrain

The batch camera (`camera.render()`) draws height fields as triangles. On simulator and trainium its kernel
takes at most 16,384 triangles in all in a model with a height field (more raise `CapacityError`). The path
tracer refuses visible height fields (`NotImplementedError`). See [Rendering](rendering.md).

## Drones

`scene.add_drone` adds a quadrotor whose rotors are commanded by speed or by thrust in every environment.

```python
import neuron_sim as ns

scene = ns.Scene()
scene.add_plane()
drone = scene.add_drone(pos=(0.0, 0.0, 0.3))
sim = scene.build(nenv=8, device="cpu")

drone.set_rotor_speeds([drone.hover_speed()] * drone.n_rotors)
sim.step(100)
drone.get_pos().shape                   # (8, 3)
```

`scene.add_drone(*, name=None, pos=(0, 0, 0.5), quat=(1, 0, 0, 0), rotor=None, file=None)`:

- `file` takes any source `add_robot` takes: an MJCF or URDF path, MJCF text, a shipped model name or a
  `mujoco.MjSpec`. The default is the shipped model `"drone"` (`ns.asset("drone")`), a 27 g quadrotor.
- `rotor` is a `ns.robotics.RotorModel`; default `RotorModel()`.
- It returns a `ns.robotics.Drone`. `scene.entity(name)` and `sim.entity(name)` return the plain entity.

### The rotor law: `ns.robotics.RotorModel`

A rotor turning at `w` rad/s pushes along its site's +z axis with `kf * w**2` newtons and twists the body
with the drag torque `km * w**2` newton metres.

| Field | Default | Meaning |
|---|---|---|
| `thrust_coefficient` | `2.88e-8` | `kf`, N s^2 |
| `torque_coefficient` | `7.24e-10` | `km`, N m s^2 |
| `max_speed` | `2500.0` | highest rotor speed in rad/s; commands above it are clipped |
| `sites` | `("rotor0", "rotor1", "rotor2", "rotor3")` | rotor site names; each site's +z axis is the rotor axis |
| `spin` | `(1, -1, 1, -1)` | +1 counter-clockwise seen from above, -1 clockwise |
| `motor_time_constant` | `None` | a first-order lag of the applied thrust, in seconds; `None` applies commands at once |

`RotorModel` also gives `n_rotors`, `max_thrust`, `thrust(speed)`, `torque(speed)` and
`speed_for_thrust(thrust)`. `torque` takes a scalar or an array whose last axis has one value per rotor;
another last axis raises `ShapeError`.

### The model: `ns.robotics.drone_spec`

`ns.robotics.drone_spec(rotor=None, *, file=None)` loads the drone file, removes every actuator on a rotor
site and adds one site actuator per rotor. Each actuator's control is the rotor thrust in newtons, in the
range `[0, max_thrust]`, and its gear adds the drag torque. With a motor time constant the actuator gets
first-order dynamics. It returns a `mujoco.MjSpec` that `ns.Sim(spec)` or `scene.add_robot(spec)` can use.
A missing rotor site raises `SceneError`.

### The handle: `ns.robotics.Drone`

- `set_rotor_speeds(speed, env_ids=None)`: speeds in rad/s, `(n, n_rotors)` or `(n_rotors,)`, in the order
  of `rotor.sites`.
- `set_thrusts(thrust, env_ids=None)`: thrusts in newtons, clipped to `[0, max_thrust]`.
- `get_rotor_speeds(env_ids=None)`: the commanded speeds. With a motor time constant the applied thrust lags
  them.
- `rotor_wrench(speed)`: thrust and drag torque of each rotor, host arithmetic.
- `hover_speed(env_ids=None)`: the rotor speed at which equal rotors carry the drone's weight, for a level
  drone. It uses the per-environment record masses of `ns.randomize` and `body_override` when they are
  declared. When the masses differ between environments, pass `env_ids` (it then returns one speed per
  environment) and command `set_rotor_speeds(np.repeat(hover[:, None], drone.n_rotors, 1), env_ids=ids)`.
- `n_rotors`, `rotor`, `entity`, and every Entity method (`get_pos`, `get_quat`, `get_vel`, `set_pos`, ...).
- For a drone loaded without a scene, `ns.robotics.Drone(sim.entity(name), rotor)` makes the handle.

The existing actuation step turns the rotor controls into force and torque on every device. A controller
that reads the state and sets rotor speeds runs on the host.

## Reinforcement-learning batches: `ns.GymBatch`

`ns.GymBatch` turns one Sim into a batch of reinforcement-learning environments, environments on axis 0. It
needs no gym package. Give it an unbuilt Scene and it builds the Scene for you:

```python
import numpy as np
import neuron_sim as ns

scene = ns.Scene()
scene.add_plane()
arm = scene.add_robot("examples/assets/arm6.xml", name="arm", fixed_base=True, kp=20.0, kv=2.0)

env = ns.GymBatch(scene, nenv=64, device="cpu", fields=("qpos", "qvel", "xpos"),
                  action=arm.control_dofs_position, action_width=lambda: arm.n_dofs,
                  reward=lambda state: -np.square(state["qvel"]).sum(axis=1),
                  max_episode_steps=500, autoreset=True, seed=0, reset_noise=0.02)
obs, info = env.reset()
for _ in range(1000):
    actions = np.zeros(env.action_space.shape, dtype=np.float32)       # your policy here
    obs, reward, terminated, truncated, info = env.step(actions)
env.close()
```

`ns.GymBatch(source, nenv=None, device=None, *, options=(), fields=("qpos", "qvel", "ctrl"),
observation=None, reward=None, terminated=None, max_episode_steps=None, autoreset=False, seed=None,
reset_noise=0.0, action=None, action_width=None, reset_policy=None, decimation=1)`:

- `source`: an unbuilt `ns.Scene` gets `options` (`add_options`) and is built with `nenv` (default 1) and
  `device` (default `"cpu"`). A built Scene or a Sim is used as it is: then `options` must be empty and
  `nenv` and `device` left out or equal to the Sim's. A model file, MJCF text or `mujoco.MjModel` makes a
  new Sim.
- `fields`: the batch fields read after every reset and step and handed to the callbacks as one dict.
- `observation`, `reward`, `terminated`: functions of that dict. The observation defaults to `qpos` and
  `qvel` side by side, so without an `observation` callback `fields` must hold both; reward and
  termination default to zero and false. A reward must be a real `(nenv,)` array and a termination a
  boolean `(nenv,)` array, or the step raises `ShapeError` or `InvalidTypeError`.
- `action` and `action_width`: `action` receives the `(nenv, action_width)` action, cast to the Sim's dtype,
  and writes the controls (for example `arm.control_dofs_position`). `action_width` is required with it.
  It may be a callable without arguments, called once the Sim exists: `lambda: arm.n_dofs` reads the dof
  count after the build. Without `action`, the action is the raw `ctrl` batch, of width `nu`.
- `max_episode_steps`: truncation is true from this many steps (calls of `step`) since a row's reset.
- `autoreset=True`: rows that are terminated or truncated restart at the end of `step`. The reward and both
  flags still describe the step that ended them. `info` then also holds `final_observation`,
  `final_elapsed_steps` and `autoreset` (the rows restarted).
- `seed` and `reset_noise`: on every reset, explicit or automatic, uniform noise of half width `reset_noise` is
  added to the positions of hinge and slide joints and to every velocity, drawn from a generator seeded with
  `seed`. A limited joint stays inside its range: as with `ns.reset.JointUniform`, its noise interval is cut to
  the range first, so a start on a limit gets offsets on one side only. `reset(seed=...)` replaces the
  generator, so the same seed gives the same start states.
- `reset_policy`: a reset policy (`ns.reset.JointUniform`, `FreeBody`, `StateBank`, `Chain`, ...; see
  [Resets](state.md#resets)) handed to `sim.reset(policy=...)` on every reset, explicit or automatic. It draws
  from its own seed. Give it or `reset_noise`, not both.
- `decimation`: physics steps per `step`. The action is written once and held for `sim.step(decimation)`; the
  callbacks see the state after the last of those steps only, and `elapsed_steps` and `max_episode_steps`
  count calls of `step`. On the simulator and trainium, `ns.substeps(decimation)` around `step` runs the whole
  control interval as one device program. A free cable needs host work after every physics step, so its steps
  are made one at a time.

`reset(env_ids=None, *, qpos=None, qvel=None, keyframe=None, seed=None)` returns `(obs, info)`. `qpos` and
`qvel` are full `(len(env_ids), nq)` and `(len(env_ids), nv)` arrays of the Sim dtype, as `Sim.reset` takes
them, and get no reset noise. `keyframe` is the index of a keyframe of the model itself; a Scene does not
put its robots' file keyframes in the model, so for a scene robot build `qpos` from `entity.keyframe(name)`.
`step(action)` returns `(obs, reward, terminated, truncated, info)`; with an `action` callable the action
must have the shape `(nenv, action_width)` exactly. `info["elapsed_steps"]` counts the steps
since each row's reset. `action_space`, `single_action_space`, `observation_space` and
`single_observation_space` give shapes, dtypes and bounds.

An autoreset starts a row where its last explicit `reset` did: from the model start, or from the `keyframe`
given there. `qpos` and `qvel` given to `reset` apply to that reset only.

Two flags in `info`, on every `step`, tell a learner about rows it should not trust:

- `info["bad_state"]` (also returned by `reset`): the rows whose `qpos`, `qvel` or `qacc` became non-finite or
  larger than MuJoCo's limit (the engine's `BAD_STATE` flag, as `sim.flags()` reports it). Such a row's reward
  is 0.0 and it is terminated, so with `autoreset=True` it restarts; `final_observation` keeps its non-finite
  values. Without autoreset it stays diverged, and is reported again, until you reset it. The other rows are
  not affected.
- `info["bad_ctrl"]`: the rows whose controls the step set to zero because one of them was NaN, infinite or
  above 1e10 in magnitude after `ctrlrange` clamping (MuJoCo's `mjWARN_BADCTRL`). The row stepped with zero
  control in every channel; it is not terminated. The check runs on the host on the controls the step used
  (the action, or `ctrl` as an `action` callable wrote it); a non-finite value an `action` callable writes into
  another field shows up as `bad_state` instead.

On trainium the physics stays on the device between steps; every `step` and `reset` reads `fields` back to
the host for the callbacks, so keep `fields` to what the callbacks need. The per-environment `flags` come back
in the same read (with an `action` callable, `ctrl` too when `fields` lack it).

## A loop without GymBatch

`GymBatch` is a thin layer over the Sim. The same loop written by hand needs only `sim.read`, an entity's
control method (or `sim.write`), `sim.step` and `sim.reset`:

```python
import numpy as np
import neuron_sim as ns

scene = ns.Scene()
scene.add_plane()
arm = scene.add_robot("examples/assets/arm6.xml", name="arm", fixed_base=True, kp=20.0, kv=2.0)
sim = scene.build(nenv=64, device="cpu")

rng = np.random.default_rng(0)
elapsed = np.zeros(sim.nenv, dtype=np.int64)             # steps since each row's reset
for _ in range(1000):
    state = sim.read("qpos", "qvel")                     # copies: (64, 6) and (64, 6)
    obs = np.concatenate((state["qpos"], state["qvel"]), axis=1)
    targets = rng.uniform(-0.5, 0.5, (sim.nenv, arm.n_dofs))   # your policy here
    arm.control_dofs_position(targets)                   # cast to the Sim dtype for you
    sim.step()
    elapsed += 1
    qvel = sim.read("qvel")["qvel"]
    done = (elapsed >= 500) | (np.abs(qvel).max(axis=1) > 20.0)
    if done.any():
        rows = np.flatnonzero(done)
        sim.reset(env_ids=rows)                          # only these rows start again
        elapsed[rows] = 0
```

- `sim.read(*fields, env_ids=None)` returns a dict of new arrays, environments on axis 0; real fields such
  as `qpos` and `qvel` have the Sim dtype. Changing them does not change the simulation.
- `arm.control_dofs_position(targets)` takes `(nenv, k)` or `(k,)` targets for the `k` dofs that have a
  position servo (all six joints here), casts them to the Sim dtype and writes them to `ctrl`.
- `sim.write(ctrl=...)` writes the raw controls instead. It checks every value before it stores anything:
  - the value must be a NumPy array of exactly the Sim dtype (`float32` unless the Sim was built with
    `dtype=np.float64`); a list or a `float64` array raises `InvalidTypeError`, whose message gives the
    `np.asarray(value, dtype=...)` call that fixes it;
  - its shape must be `(len(env_ids), ...)` of the field, here `(64, nu)`; another shape raises
    `ShapeError`;
  - `env_ids` picks the rows to write, in the order of the value rows; by default all.

  ```python
  # sim: the Sim above. Its actuators are the six position servos add_robot made, so ctrl is the target angle.
  ctrl = np.zeros(sim.read("ctrl")["ctrl"].shape, dtype=sim.dtype)       # (64, 6)
  ctrl[:, 1] = 0.4                                                        # the "pitch" joint
  sim.write(ctrl=ctrl)
  sim.write(env_ids=[0, 1], ctrl=ctrl[:2])                                # two rows only
  ```

  The writable fields are `qpos`, `qvel`, `act`, `ctrl`, `qfrc_applied`, `xfrc_applied`, `mocap_pos`,
  `mocap_quat` and `time` (`sim.writable_fields()`).
- `sim.reset(env_ids=rows)` puts only the selected rows back to the model's start: `qpos0`, zero
  velocities, zero `act` and `ctrl`, `time` 0, and the declared state of attached topics. `qpos=` and
  `qvel=` (each `(len(rows), nq)` and `(len(rows), nv)`, same rules as `sim.write`), `keyframe=` (an index
  of a model keyframe) or `policy=` (see [Reset policies](state.md#reset-policies)) give other start
  states. The other rows are not touched. A reset clears `ctrl`, so write the next actions after it.
- Kinematic fields (`xpos`, `xquat`, `site_xpos`, `cam_xpos`, ...) are not recomputed by `sim.write` or
  `sim.reset`, and after `sim.step` they describe the start of that step. Call `sim.forward()` before you
  read them, or before entity getters such as `get_links_pos` and `get_sites_pos`. `qpos` and `qvel` are
  always current.
- `sim.forward(env_ids=rows)` recomputes the selected rows only, for example the rows you just reset. Every
  other row keeps its stored values, bit for bit. The rows run forward as a batch of their own on the same
  device, so on trainium the cost grows with the number of rows, not with `nenv`.

`GymBatch` adds what this loop leaves to you: the step counters and truncation, reset noise from a seeded
generator, `final_observation` with `autoreset`, and the action and observation spaces. After `reset` and
after an autoreset it runs the reset rows forward on their own, so the observation of a restarted row shows
the derived fields of its new state (`xpos`, sensor readings such as a rangefinder, actuator forces); the
other rows keep theirs. `GymStep`, `SceneStep` and `BackendStep` do the same for the rows they reset. That
forward is added to `sim.accounting()` like the reset itself, and `sim.last_run()` still describes the last
step.

## Examples

- `examples/robotics/inverse_kinematics_arm.py`: `Entity.inverse_kinematics` with `local_pos` brings the
  arm's `hand_tip` site to one target per environment in one call; servos then hold the pose.
  `python examples/robotics/inverse_kinematics_arm.py --nenv 8 --iters 200 --steps 100`
- `examples/robotics/drone_hover.py`: `Scene.add_drone` and a height controller on the host; each
  environment holds its own target height.
  `python examples/robotics/drone_hover.py --nenv 4 --steps 1500`
- `examples/terrain/terrain_grid.py`: `ns.terrain.grid` with four kinds by difficulty, a ball on every tile
  and a picture of the height grid.
  `python examples/terrain/terrain_grid.py --nenv 4 --steps 500`
- `examples/tutorials/02_parallel_rl.py`: `ns.GymBatch` from a Scene with action, observation and reward
  callbacks, and a small evolution-strategies learner in NumPy.
  `python examples/tutorials/02_parallel_rl.py --iterations 10`

Every example runs on `cpu`, `simulator` and `trainium` (`--device`). The model `examples/assets/arm6.xml`
used above sits next to the examples.

## Limits

- Inverse kinematics moves hinge and slide joints only. On trainium it needs one environment per partition
  and recomputes the derived fields by a forward pass.
- Ellipsoids and cylinders do not collide with height fields on any device. Spheres, capsules, boxes and
  meshes collide on every device; `ns.terrain.contact_shapes()` lists the devices on which each routine is
  verified.
- The path tracer refuses visible height fields.
- The drone's rotor law is quadratic in the rotor speed. Rotor commands are written as actuator controls;
  the package has no flight controller.
- `GymBatch` reads `fields` back to the host on every step on trainium.

The operators behind these tools, with their status:
[robotics](../operators/robotics.md), [terrain](../operators/terrain.md). See also
[Known limits](../known-limits.md).
