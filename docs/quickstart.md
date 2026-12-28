# Quick start

This page builds a first simulation two ways: from a scene put together in Python, and from a model file.
It then shows how to look at the result. Everything here runs on the reference device (`device="cpu"`),
which needs only the base install (see [Install](install.md)).

## A scene with a robot and a camera

```python
import neuron_sim as ns

scene = ns.Scene()
scene.add_plane()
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

The scene runs unchanged on `device="simulator"` and `"trainium"` too, the `(320, 240)` camera included (see
[Other devices](#other-devices)). The hand hangs 0.15 m above the ground and touches it nowhere: its contacts
are the ball in the hand and fingers touching fingers, at most 12 at a time in these 100 steps. The model file's
`max_contact_points` numeric (15) caps the contact slots on every device; an environment with more contacts
keeps the deepest and sets its `CONTACT_OVERFLOW` flag ([Known limits](known-limits.md#contact)).

Line by line:

- `ns.Scene()` starts an empty world. A scene records everything in a MuJoCo model specification until it is
  built.
- `scene.add_plane()` adds a fixed ground plane. Its default name is `"ground"`.
- `ns.asset("arm")` is the path of a model file that ships with the package,
  `neuron_sim/assets/models/arm/arm.xml`. It holds a fixed forearm with a five-finger hand (24 hinge joints),
  its own floor plane at z = -0.1 and two lights, and a loose `"object"` body, a small ball with a free
  joint. `ns.assets.names()` lists the other shipped models (`"humanoid"`, `"quadruped"`, `"drone"`, ...).
- `scene.add_robot(...)` adds everything in the file's world body, the file's own floor and lights included;
  `pos` and `quat` move all of it. Here `pos` raises the hand 0.15 m, so it hangs above the scene's ground,
  and `world=False` leaves out what the file puts directly in its world body (its floor and lights), so only
  the scene's ground is used; the ball falls onto it once it rolls out of the hand. The file's
  `max_contact_points` numeric becomes the scene's (with several robots, the sum of theirs; a scene's own
  numeric wins). With `kp` (and optionally `kv`) every hinge and slide joint gets a
  position actuator: `kp * (target - q) - kv * qdot`. The file's own actuators on those joints are removed.
  The gains are fixed at build and are the same in every environment. Because of `kv`, the scene is built with
  the `implicitfast` integrator, which keeps the damping of the light finger joints stable (Euler would
  diverge within ten steps). The call returns an entity handle; it works once the scene is built.
- `scene.add_camera(...)` adds a camera on a mocap body, so it can be moved later; it looks at the hand.
  `resolution` is `(width, height)`, any size on every device. All cameras of a scene share one resolution.
  The scene has no lights, so the camera shades with a light along its own axis.
- `scene.build(nenv=16, device="cpu")` compiles the model, makes the `ns.Sim` with 16 environments and binds
  every handle to it. It also computes the kinematics once, so positions and images can be read at once. A
  scene is built once.
- `arm.control_dofs_position(0.3)` writes the controls that make each position actuator drive its joint to
  0.3 rad (the joint's range still applies). With no `dofs` it selects the `k` dofs that have a position
  actuator: here the 24 hinge joints of the hand, not the free joint of the loose `"object"` body, which is
  part of the entity too (`arm.dof_names` lists all 30 dofs). A single value is used for every one of them; a
  `(k,)` list is used for every environment; a `(16, k)` array gives each environment its own targets.
  Anything else raises `ns.errors.ShapeError` (see the [FAQ](faq.md#what-do-the-first-errors-mean)).
- `sim.step()` advances every environment by one time step. `sim.step(100)` advances by 100.
- `arm.get_qpos()` returns the arm's position coordinates for every environment, environment axis first.
- `camera.render()` draws every camera of every environment in one call on the Sim's device and returns this
  camera's images. Only `"rgb"` is returned by default; pass `depth=True`, `segmentation=True` or
  `normal=True` for the others.

Images show the camera poses of the last step or `sim.forward()`. After a `sim.reset`, a `sim.write` or a
`camera.set_pose` without a step, call `camera.render(refresh=True)` to see the current state.

The entity handle also reads the robot file by name:

- `arm.keyframes` and `arm.keyframe(name)`: the file's keyframes, as `{"qpos": ..., "qvel": ...}` in the
  entity's order, ready for `arm.set_qpos(pose["qpos"], zero_velocity=True)`;
- `arm.sites` and `arm.get_sites_pos(names)`: the sites on its bodies and their world positions,
  `(16, k, 3)`;
- `arm.joint(name)`: one joint's type, `qpos` columns, dofs and range.

[Robotics](guide/robotics.md) has the details.

## A model file

```python
import numpy as np
import neuron_sim as ns

sim = ns.Sim(ns.asset("humanoid"), nenv=16, device="cpu")
sim.step(100)
qpos = sim.read("qpos")["qpos"]                 # (16, nq)
```

`ns.Sim` takes an MJCF or URDF path, MJCF text, a rigid USDA stage, a `mujoco.MjModel` or a `mujoco.MjSpec`.
State is read and written per environment:

```python
# sim and np: the humanoid Sim and the NumPy import of the snippet above
ctrl = sim.read("ctrl")["ctrl"]                 # (16, nu), in the Sim's dtype
sim.write(ctrl=np.full_like(ctrl, 0.1))         # every value is checked before anything is stored
sim.read("qpos", "qvel", env_ids=[0])           # {name: array}, rows in the order given
sim.reset(env_ids=[3, 7])                       # reset two environments only
sim.flags()                                     # per-environment status flags and overflow counters
sim.accounting()                                # the kernel launches and copies of the last step
```

- `sim.read(*fields, env_ids=...)` returns copies, one array per field, environment axis first. `sim.fields()`
  lists every name it accepts.
- `sim.joint(name)` gives the `qpos` and `qvel` columns of one joint, and `sim.sensor(name)` the `(16, dim)`
  readings of one sensor; both take model names or ids.
- `sim.write(env_ids=..., **fields)` takes NumPy arrays of the Sim's dtype with the shape
  `(len(env_ids), ...)`. `sim.writable_fields()` lists the fields it accepts: `qpos`, `qvel`, `act`, `ctrl`,
  `qfrc_applied`, `xfrc_applied`, `mocap_pos`, `mocap_quat` and `time`.
- Kinematic fields such as `xpos` are those of the last `sim.forward()` or of the start of the last step.
  Call `sim.forward()` after a write or a reset before reading them.
- `sim.reset(env_ids)` puts environments back in the model's initial state. It also takes `qpos=`, `qvel=`,
  `keyframe=` and a reset `policy=` (see [State, resets and randomisation](guide/state.md)).
- `sim.flags()` returns the raw flags and, under `"decoded"`, one boolean array per flag, for example
  `CONTACT_OVERFLOW` when an environment had more contacts than its contact slots hold.

`examples/quick_start.py` does the same from the command line, on any device:

```bash
python examples/quick_start.py --device cpu --nenv 4 --steps 50
```

## Seeing the result

There are three ways to look at a simulation.

- **Camera images.** `sim.camera(name).render()` (or the handle `scene.add_camera` returned) gives NumPy
  images of every environment, drawn by the engine on the Sim's device. The path tracer gives
  path traced images through the same handle with `render(mode="pathtrace")`; see
  [Rendering](guide/rendering.md).
- **Videos.** `ns.VideoWriter` writes frames to an MP4, MOV or GIF file when the optional `imageio` package
  (with `imageio-ffmpeg` for MP4) is installed, and to a folder of numbered PNG files otherwise:

  ```python
  # camera: the camera of the first snippet on this page; sim: the Sim that scene built
  with ns.VideoWriter("run.mp4", fps=30) as video:
      for _ in range(100):
          sim.step()
          video.add(camera.render(refresh=True)["rgb"][0])
  ```

  `camera.start_recording(env=0)` and `camera.stop_recording(path)` collect the frames of every render and
  write them the same way.
- **A preview.** `ns.preview(sim, env=0)` draws one environment with MuJoCo's own OpenGL renderer and returns
  a `uint8` image. These pixels come from MuJoCo, not from the engine. The preview shows the rigid bodies of
  the model only, with MuJoCo's lights and textures. It needs OpenGL; on a machine without a display, set
  `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa` before MuJoCo is imported.

There is no interactive viewer.

## Other devices

The same code runs on the other devices by changing one argument:

- `device="simulator"` runs the NKI kernels in the NKI simulator, on a CPU. It needs the `simulator` extra.
- `device="trainium"` runs them on a NeuronCore of a Trainium instance. It needs the `trn` extra. On
  trainium, `scene.build` compiles the step program up front, so the first `sim.step()` does not wait for
  it. For a Sim made with `ns.Sim`, `sim.warmup()` does the same.

The simulator and trainium run float32 only. [Devices](devices.md) says what runs where.

## Next steps

The path from here, one goal per row: the file to run and the page to read.

| Goal | Run this | Read this |
|---|---|---|
| A first batch | `examples/quick_start.py`, `examples/tutorials/01_hello.py` | this page, [Concepts](concepts.md) |
| A parallel RL loop | `examples/tutorials/02_parallel_rl.py` | [`ns.GymBatch`](guide/robotics.md#reinforcement-learning-batches-nsgymbatch), [A loop without GymBatch](guide/robotics.md#a-loop-without-gymbatch) |
| PD control | `examples/tutorials/03_pd_control.py` | [Actuation and PD control](topics/actuation.md) |
| Cameras | `examples/tutorials/04_cameras.py` | [Rendering](guide/rendering.md) |
| Deformable bodies | `examples/tutorials/05_soft_and_rigid.py` | [Deformable bodies](guide/deformables.md) |
| Path tracing | `examples/render/pathtrace_room.py`, `examples/render/pathtrace_materials.py` | [The path tracer](guide/rendering.md#the-path-tracer) |
| Save and restore | `examples/state/save_restore_fork.py` | [Save and restore](guide/state.md#save-and-restore) |
| Resets and randomisation | `examples/randomize/randomize_and_reset.py` | [State, resets and randomisation](guide/state.md) |
| Speed | `examples/speed/speed_settings.py` | [Speed and benchmarks](guide/speed.md) |

Run a script from the repository root, for example `python examples/tutorials/01_hello.py --device cpu`. Every
script takes `--device`, `--nenv`, `--steps` and `--out`; `--help` lists its other options. The five tutorials
are meant to be read in order.

- [Concepts](concepts.md): Scene and Sim, topics and `Options`, terms, queries and tools.
- [Devices](devices.md): what runs on the reference device, the simulator and trainium.
- [Examples](examples.md): one example per topic.
- [FAQ](faq.md#what-do-the-first-errors-mean): what the first errors mean and what to do.
