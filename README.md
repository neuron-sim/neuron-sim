# neuron-sim

neuron-sim is batched physics and rendering on AWS Trainium. It simulates MuJoCo-style rigid bodies, contact
and constraints; deformable bodies (MPM, SPH, PBD, FEM, cloth and cables) and their coupling; sensors, tactile
pads and range scans; and it renders with raster cameras and a path tracer. The engine is written as NKI
kernels, and most features have a NumPy reference beside the kernel, so a step runs on the reference device
(NumPy on the host), in the NKI simulator or on a NeuronCore. The exceptions, such as the cable step, are
listed under [status and known limits](#status-and-known-limits). One model, many environments stepped
together, with the environment axis first.

Documentation: https://neuron-sim.github.io/docs/

Status: version 0.1.0, the first public release. Interfaces may change while the version is 0.x. Every test
tier ran on Trainium2 for this release; measured speed and test results are on the
[measured performance](https://neuron-sim.github.io/docs/performance/) page.

## Install

Python 3.12 or newer is needed; the simulator and Trainium devices need Python 3.12, 3.13 or 3.14.

```bash
pip install neuron-sim                # the reference device (device="cpu"): NumPy and MuJoCo 4.1.x
pip install "neuron-sim[simulator]" --extra-index-url https://pip.repos.neuron.amazonaws.com   # the NKI simulator
pip install "neuron-sim[trn]" --extra-index-url https://pip.repos.neuron.amazonaws.com         # a Trainium instance
```

From a checkout, run the same commands in the root of the source tree with `.` in place of `neuron-sim`
(`pip install .`, `pip install ".[trn]" ...`).

The NKI toolchain comes from the AWS Neuron package index, not from PyPI, so the simulator and Trainium extras
need `--extra-index-url`. Extras combine: `pip install "neuron-sim[simulator,mesh]"`.

| Extra | Adds | For |
|---|---|---|
| `simulator` | `nki>=0.8.0` | `device="simulator"` |
| `trn` | `nki>=0.8.0`, `neuronx-cc>=2.29`, `nrtpy>=2.36` | `device="trainium"` |
| `mesh` | `scipy` | non-convex meshes (convex decomposition) |
| `test` | `pytest>=8`, `execnet`, `mujoco==4.1.0`, `scipy` | the test suite |
| `docs` | `mkdocs>=1.6`, `mkdocs-material>=9.5`, `mkdocstrings[python]>=0.26`, `mkdocstrings-python>=1.10` | the site |

Models are MJCF or URDF files, compiled by MuJoCo's own compiler (any MuJoCo 4.1.x at run time; the test
tolerances were measured with 4.1.0). Check what is installed and which devices are ready:

```bash
python -m neuron_sim.ops.toolchain
python -m neuron_sim.ops.toolchain --require reference   # the cpu device
python -m neuron_sim.ops.toolchain --require simulator
```

Optional packages (`pip install <name>`; `import neuron_sim` needs none): `trimesh` reads PLY, GLB, GLTF and
OFF meshes (OBJ and STL need nothing); `tetgen` or `pytetwild` for `tetrahedralizer="tetgen"` or `"tetwild"`
(the default voxel split needs neither); `imageio[ffmpeg]` lets `ns.VideoWriter` write video files, not PNG
frames. `ns.preview` needs OpenGL; without a display, set `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa`.

The full guide, with uv, a Trainium instance and troubleshooting: [docs/install.md](docs/install.md).

## Quick start

Compose a scene, build it into a batch of environments, step it and look at it:

```python
import neuron_sim as ns

scene = ns.Scene()
scene.add_plane()
# a fixed forearm, a 24-joint hand and a loose ball, 0.15 m above the ground (without the file's own floor)
arm = scene.add_robot(ns.asset("arm"), name="arm", pos=(0.0, 0.0, 0.15), world=False, kp=50.0, kv=5.0)
camera = scene.add_camera("front", pos=(2.0, 0.0, 1.0), lookat=(0.3, 0.0, 0.2), resolution=(320, 240))
sim = scene.build(nenv=16, device="cpu")       # the NumPy reference device; see below for the chip

for _ in range(100):
    arm.control_dofs_position(0.3)
    sim.step()

qpos = arm.get_qpos()                           # (16, arm.n_qpos)
rgb = camera.render()["rgb"]                    # uint8, (16, 240, 320, 3)
print(qpos.shape, rgb.shape)
```

The same code runs on `device="simulator"` and `"trainium"`, camera included
([docs/quickstart.md](docs/quickstart.md)).

A model file works without a scene:

```python
sim = ns.Sim(ns.asset("humanoid"), nenv=16, device="cpu")
sim.step(100)
qpos = sim.read("qpos")["qpos"]                 # (16, nq)
sim.reset(env_ids=[3, 7])                       # reset some environments only
print(sim.flags()["decoded"])                   # per-environment overflow and bad-state flags
```

`ns.Sim` also takes MJCF text, a `mujoco.MjModel`, a `mujoco.MjSpec` or a USDA stage such as
`examples/assets/slider_pendulum.usda`. Line by line, with the next steps: [docs/quickstart.md](docs/quickstart.md).

## What it can do

- **Scenes and robots** ([concepts](docs/concepts.md)). `ns.Scene` composes MJCF and URDF files, shapes, meshes,
  lights, cameras, terrain and deformable bodies; `scene.build(nenv, device)` makes one `ns.Sim`; `ns.Entity`
  handles read and write each robot.
- **Rigid bodies, contact and constraints** ([rigid](docs/topics/rigid.md), [contact](docs/topics/contact.md),
  [constraints](docs/topics/constraints.md)). Euler, `implicitfast` and RK4; primitive, convex mesh, height-field
  and non-convex mesh contact (`ns.contact.Options(nonconvex=True)`); `ns.contact.pair_devices()` lists, for each
  pair of shapes, the devices its contact routine is verified on. Equality, limit, friction-loss and contact
  constraints, pyramidal or elliptic cones, Newton and CG solvers, inverse dynamics (`sim.query("inverse")`).
- **Actuation and PD control** ([actuation](docs/topics/actuation.md)). MuJoCo actuators; PD servos made by
  `add_robot(kp=, kv=, control=, force_range=)`, one actuator per controlled hinge or slide joint, with gains
  fixed at build and shared by all environments; `Entity.control_dofs_position`, `control_dofs_velocity` and
  `control_dofs_force`.
- **Deformable bodies** ([deformables](docs/guide/deformables.md)). `scene.add_deformable(kind, shape, ...)` for
  [MPM](docs/topics/mpm.md), [SPH](docs/topics/sph.md), [PBD](docs/topics/pbd.md), [FEM](docs/topics/fem.md),
  [cloth](docs/topics/cloth.md) and [cables](docs/topics/cable.md), from shapes, surface meshes or tetrahedral
  files, with materials from `ns.deformables` and pins. Two-way [coupling](docs/topics/coupling.md) with rigid
  bodies (`couple=`, `attach=`) and between deformable topics (`ns.coupling.Link`). SPH takes
  `add_deformable("sph", ..., step=None|"all-pairs"|"cell-sorted")`; `None` chooses by size, and on cpu a warning
  says when it switches a large liquid to the cell-sorted step.
- **Sensors** ([sensors](docs/topics/sensors.md)). The MuJoCo sensors, read from `sensordata` by name, with
  delayed delivery; tactile pads (`sim.query("tactile_taxels", ...)`); range scans
  (`sim.query("range_scan", ...)`): lidar patterns and height grids cast from a site, and camera depth.
- **Rendering** ([rendering](docs/guide/rendering.md)). Batched raster cameras (rgb, depth, segmentation and
  normal images), `ns.VideoWriter` and a lit image every step. A path tracer (`sim.query("pathtrace")`) with
  materials, lights, a sky, denoising and a resident mode: `examples/render/pathtrace_room.py` (short) and
  `examples/render/pathtrace_materials.py` (every setting). `ns.preview` draws with MuJoCo's own renderer.
- **Robotics** ([robotics](docs/guide/robotics.md)). Batched inverse kinematics (`Entity.inverse_kinematics`);
  rough-ground terrain (`ns.terrain.generate`, `scene.add_terrain`); quadrotor drones (`scene.add_drone`);
  `ns.GymBatch`, a batch of reinforcement-learning environments over one Sim.
- **State, resets and randomisation** ([state](docs/guide/state.md)). `sim.save` and `sim.restore` save and
  restore the full state, attached topics included (render inputs stay with the Sim), and so do `clone`, `fork`
  and `ns.load`. The cpu state archives (`state_archive`, `archive_shards`) hold integration state only and
  refuse a Sim with attached per-row topics. New link inputs written to a PBD-rigid link
  (`sim.solver("coupling").write(...)`) are also what `sim.reset` restores, on every device. Reset policies in
  `ns.reset` for `sim.reset(env_ids, policy=...)`;
  per-environment mass, centre of mass, inertia and contact material with `ns.randomize`, on demand or on every
  reset.
- **USD import** ([USD](docs/guide/usd.md)). Rigid USDA stages as a Sim
  (`ns.Sim("examples/assets/slider_pendulum.usda")`, `ns.usd.load`), and plain arrays for deformable inputs.
- **Speed settings** ([speed](docs/guide/speed.md)). `ns.fused()`, `ns.substeps(k)`, `ns.shards(...)`,
  `ns.envs_per_partition(G)`, `ns.convergence_exit()`, `ns.balance_engines()`, `ns.dense_inertia()` and
  `ns.matrix_engine_hessian()` act on the simulator and Trainium (`ns.fused`, `ns.shards`: Trainium only;
  `ns.shards()` with no count uses the cores of one chip). The last two and `convergence_exit` need the Newton
  solver without islands and a model with constraints (islands are on unless `<flag island="disable"/>`);
  `sim.last_run()["settings_ignored"]` says why a setting was dropped.

Every feature is an operator: a kernel, its NumPy reference and the code that binds them to a model, registered
by name. `ns.ops.list()`, `ns.ops.find(text)`, `ns.ops.get(name)` and `ns.ops.run(name, ..., device=...)` find,
inspect and call them. A topic's `Options` switches operators on as terms, queries (`sim.query`) or tools
(`sim.tool`): see [concepts](docs/concepts.md).

### Verification levels

Each operator carries one status, the strongest check its kernel has passed: **verified on Trainium** (by a
test on Trainium), **verified in the NKI simulator** (not on Trainium) or **reference only** (only the NumPy
reference or host code ran). `ns.ops.get(name).verified` gives the status in these words; a reference-only
operator reads "host code, no kernel" when it has no kernel, and "kernel not verified, no reference" when it has
a kernel but no NumPy reference. The status comes from a fixed table in the operator's declaration; nothing at
run time changes it.

<!-- catalogue:total -->

The engine has 1,764 operators: 1,319 public (1,162 verified on Trainium, 9 verified in the NKI simulator, 148 reference only) and 445 building blocks.

<!-- /catalogue:total -->

<!-- catalogue:status -->

| Topic | Public | Verified on Trainium | Verified in the NKI simulator | Reference only | Building blocks |
|---|---|---|---|---|---|
| actuation | 149 | 143 | 0 | 6 | 1 |
| cable | 66 | 61 | 0 | 5 | 0 |
| cloth | 61 | 58 | 0 | 3 | 0 |
| constraint | 62 | 55 | 0 | 7 | 24 |
| contact | 59 | 56 | 0 | 3 | 151 |
| coupling | 112 | 91 | 9 | 12 | 0 |
| deformables | 14 | 0 | 0 | 14 | 0 |
| envs | 25 | 15 | 0 | 10 | 0 |
| fem | 68 | 66 | 0 | 2 | 2 |
| io | 46 | 25 | 0 | 21 | 13 |
| mpm | 97 | 92 | 0 | 5 | 3 |
| pbd | 107 | 103 | 0 | 4 | 0 |
| primitives | 8 | 7 | 0 | 1 | 3 |
| render | 90 | 81 | 0 | 9 | 23 |
| rigid | 40 | 36 | 0 | 4 | 54 |
| robotics | 2 | 0 | 0 | 2 | 0 |
| runtime | 16 | 9 | 0 | 7 | 1 |
| sensors | 89 | 83 | 0 | 6 | 24 |
| solver | 123 | 104 | 0 | 19 | 144 |
| sph | 82 | 77 | 0 | 5 | 2 |
| terrain | 3 | 0 | 0 | 3 | 0 |
| **Total** | **1,319** | **1,162** | **9** | **148** | **445** |

<!-- /catalogue:status -->

Every operator, its status and how it is reached: [the operator catalogue](docs/operators/index.md).

## Devices

| `device=` | Also accepted | What runs | dtypes | Needs |
|---|---|---|---|---|
| `"cpu"` (default) | `"reference"` | The NumPy reference on the host | float32, float64 | `numpy`, `mujoco` |
| `"simulator"` | | The NKI kernels in the NKI simulator, on the host | float32 | the `simulator` extra |
| `"trainium"` | `"trn"` | The NKI kernels on a NeuronCore | float32 | the `trn` extra, a Trainium instance |

- Names are matched in any case and are accepted by `ns.Sim`, `Scene.build`, `ns.GymBatch` and `ns.ops.run`.
  `sim.device` returns `"cpu"`, `"simulator"` or `"trainium"`. A device is never substituted for another.
- Platforms: cpu on Linux, macOS and Windows (it needs only NumPy and MuJoCo); the simulator on Linux x86_64, on
  Linux aarch64 with nki 0.8.1 or newer, in a Linux container or in WSL2; Trainium on a Trainium instance. The
  tests are run on Linux; the macOS and Windows CI entries are switched on once the repository is public.
- On Trainium the state stays on the device between steps (`sim.read` and `sim.write` are the host round trips).
  The first step compiles the kernels: `Scene.build` does it in its `warmup`, a plain `ns.Sim` at its first step.

What runs where, topic by topic: [docs/devices.md](docs/devices.md).

## Examples

Five tutorials, to read in order:

1. `examples/tutorials/01_hello.py`: drop a humanoid on the ground; build, step and read the state.
2. `examples/tutorials/02_parallel_rl.py`: parallel environments as a learning batch with `ns.GymBatch`.
3. `examples/tutorials/03_pd_control.py`: PD control of a quadruped.
4. `examples/tutorials/04_cameras.py`: images of every environment, a moving camera and a video.
5. `examples/tutorials/05_soft_and_rigid.py`: a soft FEM block holds a rigid box.

Each topic has a folder of examples, `examples/<topic>/`, from `rigid` to `speed`. Every script takes
`--device`, `--nenv`, `--steps` and `--out`, and runs from the repository root. The soft-body examples are sized
for each device: `examples/mpm/jelly_on_ground.py` and `examples/sph/liquid_in_box.py` use a smaller scene on the
simulator and Trainium, and their larger scenes (`--large` and `--huge` for the jelly, `--scene large` for the
liquid) take the larger device paths. `examples/coupling/liquid_and_ball.py` runs on cpu only.

```bash
python examples/quick_start.py
python examples/render/pathtrace_materials.py --spp 32 --bounces 4 --denoise
pytest tests/examples -m "not simulator"   # the cpu runs (all but cable/cable_hang.py), tiny sizes
pytest tests/examples -m simulator         # the simulator runs, cable/cable_hang.py included
```

The full list, with the devices of each script: [examples/README.md](examples/README.md) (on the site:
[docs/examples.md](docs/examples.md)).

## Documentation

The documentation site is built with mkdocs from `docs/` and `mkdocs.yml`:

```bash
pip install ".[docs]"
mkdocs serve                          # or: mkdocs build
```

Main pages: [overview](docs/index.md), [install](docs/install.md), [quick start](docs/quickstart.md),
[concepts](docs/concepts.md), [devices](docs/devices.md), the pages linked under [What it can do](#what-it-can-do),
[Python API](docs/api/index.md), [operator catalogue](docs/operators/index.md), [examples](docs/examples.md),
[known limits](docs/known-limits.md) and [FAQ](docs/faq.md).

## Benchmarks

Speed numbers will be published together with the method: the hardware, the solver settings, the scene and
environment count, and how the results were checked. The harness is in `tools/bench/`: `bench.py` times this
engine through its public interface on any of the three devices (`python -m tools.bench.bench --help`), and
`mujoco_baseline.py` times MuJoCo on the CPU with the same scenes, actions and timing. Scenes, timing method,
report fields and commands: [tools/bench/README.md](tools/bench/README.md).

## Development

```bash
pip install -e ".[test]"
pytest              # cpu tests; simulator and compiled tests are skipped when their toolchain is absent
pytest --chip       # also the tests that need a Trainium device
```

Tests are marked `simulator` (needs the NKI simulator), `compiled` (needs the device compiler, no device) or `chip`
(needs a Trainium device); unmarked tests run on the NumPy reference. Without installing anything,
`python3 -B tools/check_imports_static.py --collection` finds test files that pytest could not import. Markers,
fixtures and environment variables: [tests/README.md](tests/README.md). CI tiers: [ci/README.md](ci/README.md). Source:

```
neuron_sim/            __init__.py (public names), scene.py, sim.py, entity.py, camera.py, state.py, reset.py,
                       randomize.py, usd.py, errors.py, types.py: the front door
  ops/  runtime/       operator registry; loader, layout, step plan, launcher, devices, topic attachment
  rigid/ contact/ constraint/ solver/ actuation/ sensors/ render/ primitives/
  mpm/ sph/ fem/ pbd/ cloth/ cable/ coupling/
  deformables/         shapes, samplers, materials and builders for add_deformable
  robotics/ terrain/ io/ envs/   inverse kinematics, drones, terrain; save, restore, USD import; GymBatch
  assets/              model files that ship with the package
examples/  tests/      public-API examples and five tutorials; tests by topic (tests/examples runs the examples)
tools/                 static checks, the manifest builder, the docs generator, bench/, chip_runs/
docs/  ci/             the documentation site; CI workflows (not active until copied to .github/workflows/)
```

A feature is one directory (or module) inside its topic: `kernel.py` is the NKI kernel, `reference.py` the
NumPy reference, `static.py` the build-time tables, `host.py` the host-side code. Each physics topic also has
`solver.py` (its `Options`, `Solver` and table) and `wiring/`, which connects an operator to a simulation.

## Status and known limits

- Kernels are generated for one model: sizes and contact capacity are fixed when the Sim is built. When a scene
  overflows its contact slots, a per-environment flag is set (`sim.flags()`).
- An environment that diverges (NaN or Inf) stays in its own row while the others step on; `sim.flags()` (rigid
  state) and the `diverged()` of the cable and coupling solvers name it, and `sim.reset(env_ids)` recovers it
  (per link and device: [coupling](docs/topics/coupling.md#state), [cable](docs/topics/cable.md)). The
  sph-rigid, mpm-rigid and pbd-rigid links hold such a row on every device, Trainium included: it keeps its
  particle or node state and puts no load on its bodies.
- Trainium is the only accelerator. The simulator and Trainium run float32 only; float64 runs on the reference
  device (`device="cpu"`) only.
- Some MuJoCo model features are refused when the Sim is made, with a message that names them: the `implicit`
  and `discrete` integrators (such a model loads with `ns.rigid.Options(integrator=...)`), the PGS solver and
  no-slip iterations in `<option>` (both are `ns.solver.Options` settings), plugins, plastic joints and MJCF
  `flex` elements (use `Scene.add_deformable`). Euler, `implicitfast` and RK4 are supported.
- Some geom pairs have no contact routine: a cylinder or an ellipsoid against a box, a mesh or a height field,
  two height fields, and any SDF geom. Such a pair raises `UnsupportedPairError` when the Sim is made; exclude
  the pair. On the simulator and Trainium a height-field contact window must fit in on-chip memory.
- Soft bodies on the simulator and Trainium have a size limit per environment; cpu has none. A scene that fits
  one SBUF partition per environment runs as before. A larger MPM scene runs wide over 128 partitions, bricked, or
  streamed from device memory; a larger elastic FEM mesh runs wide or streamed; a larger SPH liquid runs on the
  cell-sorted step. `scene.build` picks the path and refuses a scene beyond them, with the sizes. The larger
  device paths are written but have not run yet on the simulator or on hardware. Numbers:
  [known limits](docs/known-limits.md) and [device scene size](docs/design/device-scene-size.md).
- Terms and variants that run on the host are refused on Trainium, with a message that names them. The cable
  step runs on the simulator and on Trainium only, not on the reference device.
- Only one deformable kind of a scene may couple or attach to rigid bodies. PBD, FEM, cloth and cable bodies
  have no contact with the ground, with rigid geoms or with themselves.
- A saved state holds no model: it restores into a Sim with the same model, dtype and Options. Models with
  MuJoCo history or userdata cannot be saved.
- All cameras of a scene share one resolution and are added before the build. There is no interactive viewer.
- The path tracer has no headlight or ambient light and a black default background: a scene needs a light, an
  emissive material or a background. Visible height-field and SDF geoms are refused (hide them in groups 3 to
  5). On the simulator and Trainium all textures, and the primitive table, must fit in on-chip memory.
- USD stages are read in text form (`.usda`) only. A rigid stage gives Cube, Sphere and Cylinder bodies and
  joints; its meshes and joint drives are not read.

The full list, by area: [docs/known-limits.md](docs/known-limits.md).

## Citation

A paper or report will be cited here once it is out. Until then:

```bibtex
@software{neuron_sim,
  title   = {neuron-sim: batched physics and rendering on AWS Trainium},
  author  = {Deng, Hokin},
  year    = {2026},
  version = {0.1.0}
}
```

## Licence

Apache License 2.0. See [LICENSE](LICENSE). Some files are adapted from
[MuJoCo](https://github.com/google-deepmind/mujoco) (including MJX),
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), [libccd](https://github.com/danfis/libccd) and
[Cycles](https://projects.blender.org/blender/cycles). Each keeps its upstream copyright lines and the header
`Adapted from <url>; upstream terms apply to the original portions.` Every such file, with its upstream files,
is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Changes: [CHANGELOG.md](CHANGELOG.md); how a
release is made: [docs/release-process.md](docs/release-process.md).
