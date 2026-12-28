# Examples

Each script in this folder is a small program on the public API of `neuron_sim`: `import neuron_sim as ns`,
the names in `ns.*` and the methods of the objects they return. There are five tutorials to read in order, and
one example per topic. Copy any of them as a start for your own code.

## How to run

Install the package from the clone, then run a script from any folder:

```
pip install -e .
python examples/quick_start.py
python examples/tutorials/01_hello.py --device cpu --nenv 4 --steps 300
```

Every script takes the same four options:

- `--device`: where the simulation runs, `cpu` by default (see Devices).
- `--nenv`: how many environments one batch holds.
- `--steps`: how long the main loop runs, in simulation steps. Some scripts say more in their help
  (tutorial 2: steps per episode; inverse kinematics: steps after the solve; randomize: steps after each
  reset; solver, speed and coupling: steps of every run).
- `--out`: the folder for the results. It is created when missing. It always gets a `summary.json` with the
  script name, the device, `nenv`, `steps` and the numbers the script printed; some scripts also write
  PNG images (with `ns.write_png`), a video or other JSON files there.

The defaults are small, to keep a cpu run short. Raise `--nenv` and `--steps` to see more. `python
examples/<topic>/<name>.py --help` lists every option of a script, with its default.

Each file starts with a docstring that explains what it builds, what each step of `main()` does and what it
writes. The scripts find their own model files next to them, so the current folder does not matter.

## Devices

- `cpu` (the default): the engine runs in NumPy on the host. It needs only the base install.
- `simulator`: the engine's NKI kernels run in the NKI simulator, on a CPU. It needs the simulator extra:
  `pip install -e ".[simulator]" --extra-index-url https://pip.repos.neuron.amazonaws.com`.
- `trainium`: the kernels run on a NeuronCore. It needs a Trainium machine with the Neuron toolchain (the
  `trn` extra, from the same package index). The first step compiles the step program: inside `Scene.build`
  for a scene, at the first `sim.step` for a plain `ns.Sim`.

Each script lists the devices it supports in a `DEVICES` tuple near the top, and `--device` accepts only
those. Most run on all three. Three do not: `add_deformable` accepts a cloth with weight (the `cloth_mass_load`
term) on `cpu` and `simulator` only, so `cloth/hanging_cloth.py` runs on those two; there is no cpu cable step, so `cable/cable_hang.py`
runs on `simulator` (its default) and `trainium`; `coupling/liquid_and_ball.py` runs on `cpu` only, because
the pair tables of its SPH pool coupled to a ball do not fit one SBUF partition on the kernel devices.

## Optional packages

- `imageio[ffmpeg]`: writes the MP4 videos of `tutorials/04_cameras.py` and `render/raster_lighting.py`.
  Without it the frames go to a folder of PNG files next to where the video would be, and the script prints
  that folder.
- `scipy` (`pip install -e ".[mesh]"`): needed for `--nonconvex` in `contact/meshes_on_terrain.py`, which
  splits meshes into convex pieces.
- `trimesh`: lets `Scene.add_deformable` read surface meshes in formats other than OBJ and STL. No example
  needs it.

## Tutorials

Read them in order. Each docstring is a numbered walk-through, and the same numbers mark the steps in `main()`.

| # | File | What it teaches | Command |
|---|---|---|---|
| 1 | [tutorials/01_hello.py](tutorials/01_hello.py) | Drop a humanoid on the ground: `ns.Scene`, `add_robot`, `build`, a different start per environment with `set_pos` and `set_quat`, stepping and reading the state | `python examples/tutorials/01_hello.py` |
| 2 | [tutorials/02_parallel_rl.py](tutorials/02_parallel_rl.py) | Parallel environments as a learning batch: `ns.GymBatch` from a Scene with action, observation and reward callbacks (the reward reads the arm's `hand_tip` site with `arm.get_sites_pos`), and a small evolution-strategies learner in NumPy | `python examples/tutorials/02_parallel_rl.py --iterations 10` |
| 3 | [tutorials/03_pd_control.py](tutorials/03_pd_control.py) | PD control of a quadruped: `kp`, `kv` and `force_range` in `add_robot`, the file's `standing` keyframe with `dog.keyframe(name)` and `set_qpos`, joints by name, `control_dofs_position`, `get_dofs_force` | `python examples/tutorials/03_pd_control.py` |
| 4 | [tutorials/04_cameras.py](tutorials/04_cameras.py) | Cameras: `add_camera`, rgb, depth and segmentation images of every environment in one call, a moving camera and a video | `python examples/tutorials/04_cameras.py --width 160 --height 120` |
| 5 | [tutorials/05_soft_and_rigid.py](tutorials/05_soft_and_rigid.py) | A soft FEM block holds a rigid box: `add_deformable('fem', ...)` with `pin=` and `attach=`, a two-way link between a deformable body and a rigid body, and how far each attached node is from its tie point (`block.attachment_gaps()`) | `python examples/tutorials/05_soft_and_rigid.py` |

A robot file brings everything in its world body along with `add_robot`, its floor and lights included, and
`pos` and `quat` move all of it. Tutorials 1 and 3 keep their robots at the origin for that reason and place
the body after the build with `set_pos`. `add_robot(..., world=False)` leaves the parts of the file's world
body out (its floor, lights, world sites and cameras; the file's bodies stay), for a scene that brings its
own ground. The keyframes of a robot file are kept: `entity.keyframes` lists them and `entity.keyframe(name)`
gives the pose as `qpos` and `qvel` for `set_qpos` and `set_qvel` (tutorial 3).

## Examples by topic

Devices are the ones in each file's `DEVICES` tuple. Commands are run from the repository root; the options
shown are the ones worth trying first.

### Start here

| File | What it shows | Devices | Command |
|---|---|---|---|
| [quick_start.py](quick_start.py) | A batch of humanoids with `ns.Sim`: controls, steps, state, a reset, status flags, body poses and an operator lookup | cpu, simulator, trainium | `python examples/quick_start.py --device cpu --nenv 4 --steps 50` |

### Rigid bodies and contact

| File | What it shows | Devices | Command |
|---|---|---|---|
| [rigid/falling_shapes.py](rigid/falling_shapes.py) | A box, a sphere, a capsule and a cylinder fall on a plane; rest heights against the expected ones, and the devices on which each shape's plane contact is verified, from `ns.contact.pair_devices()` | cpu, simulator, trainium | `python examples/rigid/falling_shapes.py --nenv 8 --steps 800` |
| [contact/meshes_on_terrain.py](contact/meshes_on_terrain.py) | Spheres, capsules, boxes and a concave mesh on a stairs terrain; the example keeps the shapes whose height-field contact is verified on the device, from `ns.terrain.contact_shapes()` | cpu, simulator, trainium | `python examples/contact/meshes_on_terrain.py --nonconvex` |
| [terrain/terrain_grid.py](terrain/terrain_grid.py) | `ns.terrain.grid` with four terrain kinds by difficulty, a ball on every tile and a picture of the height grid | cpu, simulator, trainium | `python examples/terrain/terrain_grid.py --nenv 4 --steps 500` |

### Solver and constraints

| File | What it shows | Devices | Command |
|---|---|---|---|
| [solver/constraints_and_solvers.py](solver/constraints_and_solvers.py) | A box stack with the model's solver, then Newton and conjugate gradient (`ns.solver.Options(method=...)`) on the model with islands off, each warmed up with `sim.warmup()`; a chain of `connect` joints and a `weld` with a stiff and a soft `solref`, their drift read with `sim.query('equality_violation')` | cpu, simulator, trainium | `python examples/solver/constraints_and_solvers.py --steps 600` |

### Actuation and robots

| File | What it shows | Devices | Command |
|---|---|---|---|
| [actuation/control_modes.py](actuation/control_modes.py) | One arm with position servos, velocity servos and a torque motor, chosen per joint with the `control=` mapping of `add_robot`; the joint damping found through `sim.joint(name).qvel` | cpu, simulator, trainium | `python examples/actuation/control_modes.py` |
| [robotics/inverse_kinematics_arm.py](robotics/inverse_kinematics_arm.py) | `Entity.inverse_kinematics` with `local_pos` brings the arm's `hand_tip` site to one target per environment in one call, checked with `arm.get_sites_pos('hand_tip')`; servos then hold the pose | cpu, simulator, trainium | `python examples/robotics/inverse_kinematics_arm.py --nenv 8 --iters 200 --steps 100` |
| [robotics/drone_hover.py](robotics/drone_hover.py) | `Scene.add_drone` and a height controller on the host; each environment holds its own target height | cpu, simulator, trainium | `python examples/robotics/drone_hover.py --nenv 4 --steps 1500` |

### Deformable bodies

| File | What it shows | Devices | Command |
|---|---|---|---|
| [mpm/jelly_on_ground.py](mpm/jelly_on_ground.py) | An elastic MPM cube lands on the ground, each environment with its own start speed | cpu, simulator, trainium | `python examples/mpm/jelly_on_ground.py` |
| [sph/liquid_in_box.py](sph/liquid_in_box.py) | An SPH liquid column collapses in a box container (a dam break) | cpu, simulator, trainium | `python examples/sph/liquid_in_box.py --steps 1200` |
| [pbd/elastic_bar.py](pbd/elastic_bar.py) | A position-based elastic bar pinned at one face sags under gravity | cpu, simulator, trainium | `python examples/pbd/elastic_bar.py` |
| [fem/beam.py](fem/beam.py) | An FEM beam pinned at one face: the solver tables, `ns.deformables.fem_tables` and the tip sag | cpu, simulator, trainium | `python examples/fem/beam.py --resolution 0.025 --steps 4000` |
| [cloth/hanging_cloth.py](cloth/hanging_cloth.py) | A square cloth pinned along one edge swings down | cpu, simulator | `python examples/cloth/hanging_cloth.py` |
| [cable/cable_hang.py](cable/cable_hang.py) | A cable held at one end swings like a pendulum; stepped with `advance`, which a cable needs | simulator, trainium | `python examples/cable/cable_hang.py` |

### Coupling

| File | What it shows | Devices | Command |
|---|---|---|---|
| [coupling/liquid_and_ball.py](coupling/liquid_and_ball.py) | A light ball floats on an SPH pool coupled to it with `couple=`, and sinks in a second scene without it | cpu | `python examples/coupling/liquid_and_ball.py --no-compare` |

`couple=` (SPH) and `attach=` (fem, pbd, cloth and cable; see tutorial 5) are the two ways a deformable body
meets rigid bodies. An MPM body meets only the walls of its grid and the ground planes of the scene.

### Sensors

| File | What it shows | Devices | Command |
|---|---|---|---|
| [sensors/imu_readings.py](sensors/imu_readings.py) | The gyro and accelerometer of rocking drones, read by sensor name with `sim.sensor('gyro')`; delayed delivery with `ns.sensors.Options(delay=...)` | cpu, simulator, trainium | `python examples/sensors/imu_readings.py --steps 400 --delay 0.01` |
| [sensors/tactile_pad.py](sensors/tactile_pad.py) | A taxel grid on a pad (`ns.sensors.taxel_grid`, `sim.query('tactile_taxels')`) reads the force of a resting block | cpu, simulator, trainium | `python examples/sensors/tactile_pad.py` |
| [sensors/lidar_ring.py](sensors/lidar_ring.py) | A spinning head casts a ring of `--beams` beams with `sim.query('range_scan', scan='lidar', site=..., azimuth=...)` and scans the obstacles around it; a scan file and a top-down picture of the hits | cpu, simulator, trainium | `python examples/sensors/lidar_ring.py --beams 72` |

### Rendering

| File | What it shows | Devices | Command |
|---|---|---|---|
| [render/raster_lighting.py](render/raster_lighting.py) | `ns.render.Options(lighting=True)` publishes an image lit by the scene's lights every step, read with `camera.published()`; a video of it, compared with `camera.render()` | cpu, simulator, trainium | `python examples/render/raster_lighting.py --width 160 --height 120` |
| [render/pathtrace_room.py](render/pathtrace_room.py) | A path traced room with emitter, glass and metal materials, one image per environment and camera; `--resident` keeps the path state on the device | cpu, simulator, trainium | `python examples/render/pathtrace_room.py --spp 64 --bounces 4` |
| [render/pathtrace_materials.py](render/pathtrace_materials.py) | Rough and polished metal, clear and frosted glass, a normal map, cutouts and an emitter, lit by `ns.render.PathLight.sun` and a `PathEnvironment` sky; frames made inside the step loop (`PathTrace(every=...)`, `sim.query('pathtrace', latest=True)`), albedo, normal and depth passes, `--denoise` and `camera.render(mode='pathtrace')` | cpu, simulator, trainium | `python examples/render/pathtrace_materials.py --spp 32 --bounces 4 --denoise` |

### State, randomization and resets

| File | What it shows | Devices | Command |
|---|---|---|---|
| [state/save_restore_fork.py](state/save_restore_fork.py) | `sim.save` and `restore`, `get_state` and `set_state`, `clone`, `fork`, `ns.load`, labels with `selected`, the refusal of a file from another model, and `sim.reset_counts()`, which a saved state does not carry | cpu, simulator, trainium | `python examples/state/save_restore_fork.py` |
| [randomize/randomize_and_reset.py](randomize/randomize_and_reset.py) | `ns.randomize` on the host and as a step switch, host-drawn friction tables installed with `ns.randomize.apply_material`, `ns.reset` policies and a custom reset policy that finds its columns with `sim.joint(name).qpos` | cpu, simulator, trainium | `python examples/randomize/randomize_and_reset.py` |

### Import

| File | What it shows | Devices | Command |
|---|---|---|---|
| [usd/usd_import.py](usd/usd_import.py) | A rigid USDA stage as a Sim, joint limits traced back to the USD joints, and a TetMesh and a Points prim built as an FEM body and an SPH liquid with `add_deformable(..., tets=...)` and `add_deformable(..., points=...)` | cpu, simulator, trainium | `python examples/usd/usd_import.py --steps 400` |

### Speed

| File | What it shows | Devices | Command |
|---|---|---|---|
| [speed/speed_settings.py](speed/speed_settings.py) | Each speed setting (`ns.fused`, `ns.substeps`, `ns.convergence_exit`, `ns.shards`, ...) timed against a plain run on a box stack, with `sim.last_run()['settings_ignored']` for every run; they act on the simulator and trainium; on cpu (the NumPy reference) every run takes the same route | cpu, simulator, trainium | `python examples/speed/speed_settings.py --device simulator --nenv 8 --steps 50` |

The full speed benchmark is in `tools/bench/` (`python -m tools.bench.bench --help` from the repository root).

## Assets

`examples/assets/` holds the model files the examples load, found through each script's own path. They were
written for this repository; [assets/LICENSES.md](assets/LICENSES.md) lists every file with its origin and
terms.

The package also ships models that load with `ns.asset(name)`. `ns.assets.names()` lists every short name:
14 models and 2 single-file props (`neuron_sim/assets/models/index.json`). The examples and the docs use
these:

- `humanoid`: a humanoid with its own floor (quick start, tutorial 1, the state example).
- `quadruped`: a quadruped on its own height-field floor, with a `standing` keyframe (tutorial 3).
- `boxstack`: three stacked boxes and a loose box on a plane (the solver, speed and state examples).
- `drone`: a 27 g quadrotor with a gyro, an accelerometer and an orientation sensor; `Scene.add_drone`
  adds it (the drone and IMU examples).
- `arm`: not a six-joint arm. `ns.asset("arm")` is a fixed forearm with a five-finger hand (24 hinge
  joints), a floor and a loose object on a free joint (`neuron_sim/assets/models/arm/arm.xml`). The quick
  start of the docs loads it. The six-joint arm of the examples is `examples/assets/arm6.xml` (tutorial 2,
  the actuation and inverse kinematics examples).

Their origin and terms are in `neuron_sim/assets/README.md`. Robot models with visual meshes are added only
when their licence allows redistribution.

## Tests

`tests/examples/test_examples.py` runs every example as a user would: a subprocess started from an empty
folder outside the repository, with `--nenv 2 --steps 3`, smaller values of a few costly options and `--out`
in a temporary folder. It checks the exit code and the `summary.json`. It also reads every script without
running it: the public names it uses, its `DEVICES` tuple and options, and that this file names it.

`tests/examples/test_docs_snippets.py` checks README.md, this file and the hand-written docs pages without
importing the package: Python blocks parse, `ns.asset` names exist, device names are valid, every
`sim.query` and `sim.tool` name has an operator row, and example commands and repository paths exist.
`python3 -B tests/examples/docs_check.py` runs the same checks without pytest.

```
pytest tests/examples -m "not simulator"   # every example that runs on cpu (all but cable/cable_hang.py), and the static checks
pytest tests/examples -m simulator         # the simulator runs (skipped when the NKI simulator is not installed)
pytest tests/examples                      # both of the above; the simulator runs are skipped without the NKI simulator
pytest tests/examples --chip               # adds the trainium runs, on a Trainium machine
```

With the simulator extra installed, a plain `pytest tests/examples` also starts one simulator run per example
that lists `simulator` in its `DEVICES` tuple. Each of those runs can take up to 30 minutes.

Scripts that measure the engine on the chip with internal modules live in `tools/chip_runs/`; they are not
examples to copy.
