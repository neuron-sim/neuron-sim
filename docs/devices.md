# Devices

A Sim runs on one of three devices. This page says what each device runs, what it needs, and which parts of
the engine run on which device.

## The three devices

| `device=` | Also accepted | What runs | dtypes | Needs |
|---|---|---|---|---|
| `"cpu"` | `"reference"` | The NumPy reference of every operator, on the host. This is the reference device. | float32 (default) or float64 | `numpy`, `mujoco` (the base install) |
| `"simulator"` | | The NKI kernels in the NKI simulator, on the host CPU. | float32 | `nki` (the `simulator` extra) |
| `"trainium"` | `"trn"` | The NKI kernels on a NeuronCore. The state stays in device memory between steps. | float32 | `nki`, `neuronx-cc`, `nrtpy` (the `trn` extra), a Trainium instance with the Neuron driver |

- Device names are matched without regard to case: `"CPU"` and `"Trainium"` work too.
- The same names are accepted everywhere a device is named: `ns.Sim`, `scene.build`, `ns.GymBatch` and
  `ns.ops.run`. `ns.Sim`, `scene.build` and `ns.GymBatch` default to `"cpu"`; so does `ns.ops.run`.
- `sim.device` returns the public name: `"cpu"`, `"simulator"` or `"trainium"`.
- An unknown name raises `ns.errors.DeviceError`, also a `ValueError`, everywhere a device is named
  (`ns.ops.run` and `ns.ops.signature` included).
- A float64 `ns.Sim`, `scene.build` or `ns.GymBatch` on the simulator or trainium raises
  `ns.errors.InvalidTypeError`. Calling an operator yourself is different:
  - `ns.ops.run` with float64 arrays on `"simulator"` or `"trainium"` raises the operator's own error. That
    is a `TypeError` for most operators and a `ValueError` for some prepared operators, not
    `ns.errors.InvalidTypeError`. Catch `TypeError` and `ValueError`, or pass float32.
  - `ns.ops.launch` casts each port array to the kernel's port dtype without a warning.
- [Install](install.md) gives the install command of each device and the platforms each one runs on.

## Never substituted

A device is never replaced by another. When something cannot run on the chosen device (a missing kernel, a
missing toolchain package, a setting the device has no program for), the call raises, and the message says
why. A result is always computed on the device that was asked for.

The NKI simulator runs the same kernels as the chip, on a CPU. It does not reproduce every numerical
property of the chip, so a result in the simulator is not a result on the chip. That is why the operator
statuses keep "verified in the NKI simulator" and "verified on Trainium" apart (see [Concepts](concepts.md)).

## Checking a machine

```bash
python -m neuron_sim.ops.toolchain                       # versions, and for each device "ready" or why not
python -m neuron_sim.ops.toolchain --require simulator   # exit status 1 when the simulator cannot run
python -m neuron_sim.ops.toolchain --require trainium
```

`--require` takes `reference`, `simulator` or `trainium`, not `cpu` or `trn`: the report names the cpu device
`reference`, and `--require reference` is its check (it needs no toolchain package, so it always passes).
`trainium` is ready only when the toolchain is usable and the device node `/dev/neuron0` exists. Without the
toolchain, everything that needs only NumPy still works: listing and inspecting operators, and the whole
reference device. A call that needs a kernel raises `ToolchainMissing` (from `neuron_sim.ops`), which names the
package and the install command; on a Sim or a built scene it comes at the first step. `device="trainium"` on a
machine without `/dev/neuron0` raises `ns.errors.DeviceError`.

## What runs where

### The step

- **Each topic's step** runs on every device that has a program for it. Most topics run on all three
  devices.
- **Cables** have no NumPy step: the cable topic runs on `"simulator"` and `"trainium"` only.
  `add_deformable("cable", ...)` needs one of those two devices, with or without `attach=`. The cable-rigid
  link used directly, `ns.coupling.Options(ns.coupling.Link("cable", "rigid", ...))`, also runs on `"cpu"` in
  float32.
- **Deformable materials**: every material of `add_deformable` but `FemPlastic` and `FemViscoelastic` (their
  history advance is host-run) runs on all three devices: `MpmLiquid`, `MpmPlastic` and `MpmSand` through the host
  MPM advance (below), a cloth with weight through its `cloth_mass_load` term, whose force the resident cloth
  program takes on trainium. `Material.devices` lists them (see [Deformables](guide/deformables.md)).
- **Cloth sheet size**: on `"simulator"` and `"trainium"` the cloth program runs one environment's cloth in one
  SBUF partition and leaves the tables of a large sheet in device memory, read a block at a time. Flat sheets of
  up to 64 x 64 vertices are checked (see [Cloth](topics/cloth.md#limits)).
- **A model without a moving degree of freedom** (every body fixed, `nv` 0) steps on every device, also when it
  comes from `ns.usd.load`.
- **On trainium** the state is placed in device memory when the Sim is created, and it stays there between
  steps. `sim.read` copies rows from the device to the host, and `sim.write` copies rows back; those are the
  host round trips. The first step compiles the step's kernels. `scene.build` does that during the build
  (its `warmup`), so the first `sim.step()` after a build does not wait for it. For a Sim made with
  `ns.Sim`, call `sim.warmup()` before a timed loop. On a Sim made inside `ns.shards(...)` or
  `ns.envs_per_partition(G)` it keeps the Sim's cores and packing (see [Speed settings](guide/speed.md)).
- **On the simulator** each step runs the kernels in the NKI simulator, and some host-run parts (below) run
  their NumPy reference on the host between kernels.

### Host-run parts, refused on trainium

Many terms and step variants have no kernel in the trainium step program. They run on the host, before,
inside or after the step, on `"cpu"` and `"simulator"`. On `"trainium"` the Options that select them are
refused when they are attached, with a message that names them. Among them:

- **constraint**: the loop methods of a maximal-coordinate graph other than the default sweep;
- **sph**: the step variants, such as `viscosity_model="implicit"` and `pressure="dual"`;
- **pbd**: the `advance` variants;
- **fem**: material history, and terms that need the host FEM advance;
- **cloth**: the step variants (`membrane`, `bending`, `stitch`, `integrator`, `friction_heat`), which run in the
  wired host step, and the terms that write cloth state the step owns (`position`, `mass`, ...); the terms that add
  force to `cloth_applied_force` or write only the optional fields run, the resident batch then carrying those
  fields (on the simulator such a cloth runs the kernels of the same cloth program, so both give the same bits);
- **cable**: the advance variants (simulator only), terms that need added state other than
  `cable_node_temperature`, and `cable_plastic_heat`;
- **coupling**: every term, temperature, variant and slider of a link with a coupling step (the terms of joined
  links run on trainium; see [Coupling](topics/coupling.md#devices));
- **render**: shadow maps other than the ray-traced default, `spotlight="shadow_map"`, clipping next to
  shadows, and the `projector_light` term.

The actuation drive chain and PD laws, the solver variants, the in-step sensor operators, the MPM advance stages
and the render passes with a host insert or variant are not refused: they run as host stages of the trainium step
(below).

The `Options` docstring of each topic lists the fields that run on the host. The topic pages say the same per
topic.

### Contact pairs

Every contact routine that a model can use has a kernel, and no contact pair is refused by device.
`ns.contact.pair_devices()` gives, for each pair of geom shapes, the devices on which its routine is
verified; an empty tuple marks a pair with no routine on any device. See [Contact](topics/contact.md).

### Host stages in the trainium step

On `"trainium"` the step is a sequence of launches with the host between them, so a host composition runs there at
its place in the step, as it does between the kernels on `"simulator"`:

- **actuation**: the drive chain of `ns.actuation.Options` (the drive laws and the inserts) and every `pd_law`
  except `implicit_pd_ball` (which has a kernel; `chambers` runs on every device);
- **solver**: the settings of `ns.solver.Options` that replace part of the PGS or TGS solve (`pgs_contact`,
  `pgs_warmstart`, `pgs_solve`, `pgs_rows`, `clutches`, `motors`, `tgs_contact`, `tgs_friction`, `tgs_warmstart`,
  `distance_pairs`, `joint_loss`, `rotational_friction`, `tgs_exit`), the NoSlip variants (`noslip`, `conveyor`)
  and the `Sleep` choices that add a hook to the sleep advance (`decision`, `wake`, `joints`, `source="noslip"`):
  the reference PGS, TGS or NoSlip solve or sleep step runs on the host with the variant's hooks, which launch
  their operators' kernels;
- **sensors**: the in-step operators of the sample-and-hold schedule (`sensor_terms`: `observation_noise`,
  `imu_noise_process`, `sensor_digitizer`, ...), between the copy of `sensordata` into `sensor_raw` and the
  schedule's launch;
- **mpm**: the advance with a selected stage (`ns.mpm.Options`);
- **render**: a pass whose statics select a lighting insert, a texture lookup variant, clipping, multisampling or
  the `environment_light` term (`RenderChain.host`).

The actuation, solver, sensors and MPM stages are step extensions with
`plan.Implementation(host=True, host_trainium=True)`: their
ports are copied from the resident batch as the step has left them so far, `run` computes on the host, and the
fields it writes are copied back into the resident batch before the next launch. A render host pass reads a host
copy of the batch with the current frame's images, and its images go back into the frame for the following passes.
In all three the operators the host code calls launch their kernels on the NeuronCore, and `sim.last_run()` marks
the stage with `execution="host"`. An operator's program is compiled and loaded on its first launch only, so after
the first step a host stage costs its own Python, its standalone launches and the copies of its ports: a step with
an actuation, sensor, sleep or solver-variant stage took 11 to 46 ms on a trn2 chip (median per test file; the
first step compiles, 20 to 40 s). This path has run with every launch in the NKI simulator
(`tests/support/simulated_trainium.py`), where the solver and sensors stages give the simulator's records bit for
bit, and on a trn2 chip (`tests/chip/solver/test_variants_trainium.py`, `tests/chip/sensors/`,
`tests/chip/actuation/test_on_trainium.py`). See [Actuation](topics/actuation.md#devices), [MPM](topics/mpm.md#devices),
[Constraints](topics/constraints.md), [Sensors](topics/sensors.md) and [Rendering](guide/rendering.md).

### Coupling links on trainium

The links with their own coupling step that have a trainium program are the six links with rigid bodies
(mpm, sph, pbd, fem, cloth and cable with rigid). The cloth-rigid program takes cloth with or without seams
(every `add_deformable` sheet has none) and sheets of up to 64 x 64 vertices, measured on a chip
(2026-12-29) with sheets of 12 x 12, 32 x 32 and 64 x 64 vertices. The links fem-cloth, cloth-pbd, cable-pbd, sph-cloth,
sph-fem and sph-pbd, and the seven triples, run on `"cpu"` and `"simulator"` only. See
[Coupling](topics/coupling.md).

### Terms, queries and tools

- Terms, queries and tools run their operator on the Sim's device, through `ns.ops`, except the terms and
  tools of the solver topic: they run the NumPy reference on the host whatever the Sim's device, also on
  `"simulator"`. Call one of their operators by name (`ns.ops.run(name, ..., device="simulator")`) to run its
  kernel. A query that reads the state on trainium copies what it needs from the device.
- The sensor queries `actuator_work_view`, `drive_tracking_view`, `group_observation_stats`,
  `joint_load_envelope` and `support_phase_view` also run their NumPy reference on the host on every device.
- The rigid load terms and the joined-link terms `rigid_fem_cable_joint` and `rigid_cloth_cable_joint` take the
  bodies as the coming step starts. They run the kinematics, centre-of-mass and body-velocity passes of the step
  on the current state first. On `"cpu"` and `"simulator"` that runs on a copy of the state. On `"trainium"` it
  runs on the device state: three kernel launches per term and step, about 11 to 17% of a humanoid or quadruped
  step's instructions. Their outputs go to scratch device memory, so no field of the device state changes. A Sim
  without such a term never runs them.
- Some rows check the device themselves. For example, the inverse dynamics query (`sim.query("inverse")`) on
  trainium needs a Sim on one NeuronCore with one environment per partition, and a model that can have no
  constraint rows (no contacts, equalities, joint limits or friction loss) and no tendons.
- Five queries have a kernel and no NumPy reference, so they run on `"simulator"` and `"trainium"` only and
  raise on `"cpu"`: the contact queries `contact_without_force_rows`, `contact_adhesion_body_force`,
  `double_contact_body_wrench` and `resident_contact_origin` (`ns.ops.DeviceUnavailable`), and the constraint
  query `mixed_contact_dim_force` (`NotImplementedError`).
- The render tool `render_world_pose` (`sim.tool("render_world_pose")`) is also a kernel with no NumPy
  reference. It runs on `"simulator"` and `"trainium"` and raises `ns.ops.DeviceUnavailable` on `"cpu"`; on
  `"cpu"` use `sim.tool("render_pose")`, which returns the poses of every body, geom and camera.

### Operators that run on one device only

A few operators have a single path:

- the rigid term `resident_mocap_sequence` runs on `"simulator"` only;
- the `load_steps` setting of `ns.solver.Options` (TGS) runs on `"trainium"` only;
- the terms of links joined with a cable need the cable topic (simulator and trainium);
- the sensor `writeback` kernels of `ns.sensors.Options` and the per-environment `materials` of
  `ns.render.Options` run on the kernel devices only (`writeback` on simulator and trainium, `materials` on
  trainium).

### Calling one operator

`ns.ops.run(name, *args, device=...)` calls one operator outside a simulation step. On `"cpu"` it calls the
NumPy reference. On `"simulator"` and `"trainium"` it runs the kernel the way the operator's pattern says
(`ns.ops.get(name).invocation`); an operator without a kernel entry raises `DeviceUnavailable`. On trainium
these single calls use a launch path of their own, apart from the step program; the operator statuses
describe the kernels, not that path.

## Speed settings

Context managers that change how the step runs on the kernel devices, such as `ns.fused()`,
`ns.substeps(k)`, `ns.shards(cores)` and `ns.envs_per_partition(G)`, are ignored by the reference device.
`sim.last_run()` says on which device and route the last step ran. [Speed and benchmarks](guide/speed.md)
says where each setting goes and what it needs.
