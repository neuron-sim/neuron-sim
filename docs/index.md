# neuron-sim

neuron-sim is a batched physics and rendering engine for AWS Trainium. You load one model, copy it into many
environments, and step all of them together; every array has the environment axis first. Each feature is
written as an NKI kernel, and most have a NumPy reference beside the kernel. So the same step runs on the
reference device (NumPy on the host), in the NKI simulator or on a NeuronCore. The exceptions, such as the
cable step, are listed in [known limits](known-limits.md).

<!-- figure: teaser. On the first run, capture one path-traced image per environment from
`python examples/render/pathtrace_room.py --device cpu --nenv 4 --spp 32 --bounces 4 --out teaser`
(PNG files in teaser/), and lay them out as a grid. -->

```python
import neuron_sim as ns

sim = ns.Sim(ns.asset("humanoid"), nenv=16, device="cpu")   # 16 environments on the reference device
sim.step(100)
qpos = sim.read("qpos")["qpos"]                              # NumPy array, shape (16, nq)
```

## Install

The package is not on PyPI yet. Install it from a clone, in the root of the source tree (the folder that
holds `pyproject.toml`):

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install .            # the reference device (device="cpu"): NumPy and MuJoCo 4.1.x
```

Python 3.12 or newer is needed. The NKI simulator, a Trainium instance and the optional packages are covered
in [Install](install.md).

## Features

### Physics

- **Scenes and robots.** Compose a scene from MJCF or URDF files, shapes, meshes, terrain and soft bodies
  with `ns.Scene`, then build it into one `ns.Sim` with `scene.build(nenv, device)`.
- **Rigid bodies.** Euler, `implicitfast` and RK4 integrators: [Rigid bodies](topics/rigid.md).
- **Contact and constraints.** Primitive, convex mesh, height-field and non-convex mesh contact; equality,
  limit, friction-loss and contact constraints; Newton and CG solvers: [Contact](topics/contact.md),
  [Constraints and solver](topics/constraints.md).
- **Actuation.** The actuators of the model file, and PD servos from `scene.add_robot(kp=..., kv=...)`:
  [Actuation and PD control](topics/actuation.md).
- **Soft bodies.** MPM, SPH, PBD, FEM, cloth and cables with `scene.add_deformable`, coupled with rigid bodies
  and with each other: [Deformable bodies](guide/deformables.md), [Coupling](topics/coupling.md).
- **Sensors.** The sensors of the model file, tactile pads and range scans: [Sensors](topics/sensors.md).

### Rendering

- Batched raster cameras: rgb, depth, segmentation and normal images for every environment in one call.
- A path tracer (`sim.query("pathtrace")`) with materials, lights, a sky and denoising.
- `ns.write_png` and `ns.VideoWriter` save images and videos. See [Rendering](guide/rendering.md).

### Learning

- `ns.GymBatch`: a batch of reinforcement-learning environments over one Sim, with autoreset.
- Save, restore, clone and fork environments, reset policies (`ns.reset`) and per-environment randomisation
  (`ns.randomize`): [State, resets and randomisation](guide/state.md).
- Robotics tools: batched inverse kinematics (`Entity.inverse_kinematics`), rough terrain (`ns.terrain`) and
  drones (`scene.add_drone`): [Robotics](guide/robotics.md).

### Devices

- `device="cpu"` (also `"reference"`): the NumPy reference on the host. Needs only the base install. Runs on
  Linux, macOS and Windows.
- `device="simulator"`: the NKI kernels in the NKI simulator, on a CPU.
- `device="trainium"` (also `"trn"`): the NKI kernels on a NeuronCore; the state stays on the device between
  steps.
- Speed settings such as `ns.fused()` and `ns.shards(...)`: [Speed and benchmarks](guide/speed.md). What runs
  where: [Devices](devices.md).

## Start here

- [Tutorials](tutorials/index.md): nine short programs, in order. All run on `device="cpu"`.
- [Concepts](concepts.md): how a Sim, its topics, options and operators fit together.
- [API reference](api/index.md): every public name of `ns`.
- [Operator catalogue](operators/index.md): every operator, with its status and how it is reached.

## Operators

Every feature is an operator: a kernel, its NumPy reference and the code that binds them to a model. Each
one is registered by name, so it can be listed, inspected and called on its own with `ns.ops`. Each operator
has one status: verified on Trainium, verified in the NKI simulator, or reference only.

<!-- catalogue:total -->

The engine has 1,764 operators: 1,319 public (1,128 verified on Trainium, 10 verified in the NKI simulator, 181 reference only) and 445 building blocks.

<!-- /catalogue:total -->

## Status of verification

- The project is pre-release. The version is in `neuron_sim/__init__.py` (`ns.__version__`). While the version
  is 0.x, the public interface may change between minor releases.
- The code in this tree has not run on a Trainium chip yet. The first run on the chip is the
  [chip day](chip-day.md).
- Each operator status above is copied from a fixed table in the operator's declaration. Nothing at run time
  changes it, and the chip day is what checks it for this tree.
- No speed numbers are published yet. They come with each release, together with the method (see the
  [release process](release-process.md)).
- [Known limits](known-limits.md) lists what the engine does not do today, and the paths that have not run
  yet.
- The licence is in `LICENSE`. Files adapted from other projects keep their original headers; see
  `THIRD_PARTY_NOTICES.md`.

## Citation

If you use neuron-sim in your work, please cite it:

```bibtex
@software{neuron_sim,
  author = {Hokin Deng},
  title  = {neuron-sim: batched physics and rendering on AWS Trainium},
  year   = {2026},
  url    = {https://github.com/neuron-sim/neuron-sim}
}
```
