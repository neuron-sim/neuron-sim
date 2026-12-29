# Sensors

This page covers the sensors topic, `ns.sensors`: the model's sensors computed in every step, delayed and
sampled delivery, noise and drift on the readings, tactile pads made of taxels, range scans such as a lidar
ring, and the queries and tools that read observations from the state.

## What it simulates

- Every sensor declared in the model, computed in every step into the field `sensordata`: position, velocity
  and acceleration sensors (gyro, accelerometer, frame poses, joint and actuator readings, ...), touch and
  contact sensors. With `ns.solver.Options(method="pgs" | "tgs")`, touch, contact, force and torque sensors
  and `contact_report` read the row forces the PGS and TGS solves fill on every device (TGS: normal and
  sliding contact forces; spin and rolling are zero).
- Range scans: model `<rangefinder>` sensors measure the distance along their site's +z axis to the first
  geom they hit (-1 when the ray hits nothing). The query `range_scan` casts a lidar pattern or a height grid
  from any site, or reads the cameras' depth images, without sensors in the model.
- A sample-and-hold schedule that delivers readings at an interval and after a delay.
- Noise, drift, calibration, crosstalk, digitizing and outages on the raw readings, inside the step.
- Tactile pads: a grid of taxels on one face of a geom or site, read from the solved contacts.
- Versioned batch views of joint, body and contact state, published after every step.

## Switching it on

Sensors declared in the model need no option: every step computes them. Read them by name:

```python
import neuron_sim as ns

scene = ns.Scene()
scene.add_plane()
drone = scene.add_drone(name="drone")
sim = scene.build(nenv=4, device="cpu")
sim.step(100)

gyro = sim.sensor("gyro")                         # (nenv, 3): "drone/gyro" found by its short name
names = sim.names("sensor")                       # names in id order
readings = {name: sim.sensor(name) for name in names}
```

`sim.sensor(name, env_ids=None)` returns a new `(n, dim)` array of the Sim dtype: the sensor's slice of
`sensordata` from the last step or forward. `name` is the full model name, a sensor id, or in a scene the
short name without the entity prefix when only one sensor ends with it. An unknown or ambiguous name raises
`ns.errors.UnknownNameError`.

`ns.sensors.Options` adds a schedule, operators on the raw readings, or batch views:

```python
import neuron_sim as ns

scene = ns.Scene(options=[ns.sensors.Options(delay=0.01)])   # every reading delivered 10 ms late
scene.add_plane()
scene.add_drone(name="drone")
sim = scene.build(nenv=4, device="cpu")
```

| Field | Default | What it does |
|---|---|---|
| `schedule` | `False` | Attach the sample-and-hold schedule; alone it uses the model's own interval and delay for every sensor. |
| `interval` | `None` | Seconds between samples, a scalar or one per sensor; `None` uses the model's. Giving it attaches the schedule. |
| `delay` | `None` | Seconds from sample to delivery, a scalar or one per sensor; `None` uses the model's. Giving it attaches the schedule. |
| `views` | `False` | Publish versioned batch views (joint, body and contact state) after every step. Not together with a schedule. |
| `writeback` | `None` | One fused kernel in place of the acceleration-stage sensor segments: `"sensor_acc_mixed_writeback"` or `"postconstraint_contact_net_direction"`. Every contact sensor of the model must be one the kernel writes. |
| `terms` | `()` | The sensors topic has no terms yet; every name is refused with the field, call or reason that applies. |
| `imu_noise_process`, `sensor_drift_process`, `observation_noise`, `sensor_digitizer`, `sensor_calibration_batch`, `sensor_crosstalk_randomization`, `sensor_availability` | `None` | Operators on the raw readings inside the step, each selected by a mapping of its parameters. Each attaches the schedule. A sensor named in their parameters is an id, the full name or, in a scene, the short name (`"gyro"` for `"drone/gyro"`) when only one sensor has it, as in `sim.sensor`. |
| `observation_decimator`, `sensor_clock_randomization` | `None` | Replace the schedule's sample clock (at most one of them, with `interval` left unset). |

The random samples of the noise operators are yours to draw: write fresh samples (for example
`sensor_noise_sample`) with `sim.solver("sensors").write(...)` before a step; an unwritten sample keeps its
last value. The `ns.sensors.Options` docstring lists the parameters of each operator. The parameters of
`observation_noise` (`noise_scale`, `drift_scale`, `retention`) and the `coeff` of `observation_decimator` must
be finite in the Sim's dtype; a value such as `1e39` on a float32 Sim is refused when the options attach. The
`period` of `observation_decimator` is at most 2**31 - 1 frames on every device (its phase is int32 state); a
larger one raises `OptionsError` when the options attach.

The IMU queries `view_imu_preintegration` and `gravity_attitude_fusion` take `gyro_sensor` and
`accelerometer_sensor` by the same names. Left out, each picks the model's first gyro or accelerometer, which in
a scene with several robots may belong to another robot, so name it.

## Tactile pads

`ns.sensors.taxel_grid(sim, *, geom=None, site=None, shape=(4, 4), face="+z", depth=None)` lays a grid of
taxels over one face of a geom or a site and returns an `ns.sensors.TaxelGrid`:

- give exactly one of `geom` and `site`, by full model name or id. Unlike `sim.sensor` and `range_scan`, a
  short name without the entity prefix is not looked up: a geom of a robot added as `"hand"` is `"hand/pad"`.
  A geom grid reads that geom's contacts and covers a face of its bounding box; a site grid reads the
  contacts of every geom of the site's body;
- `shape` is `(rows, cols)`; `face` is `"+x"`, `"-x"`, `"+y"`, `"-y"`, `"+z"` or `"-z"` in the geom or site
  frame, so the grid moves with it;
- `depth` is the largest distance of a counted contact from the face plane; by default the half size of the
  box along the normal.

A geom grid on a mesh that contact `Options(nonconvex=...)` splits reads every piece; its face is the box, in
the frame of the named (first) piece, that holds all pieces.

`sim.query("tactile_taxels", grid=..., env_ids=None, spread=0.0, capacity=None)` returns an
`ns.sensors.TactileReading` from the solved contacts of the last step or `sim.forward()`:

| Field | Shape | Meaning |
|---|---|---|
| `normal` | `(n, rows, cols)` | normal force in N on each taxel, positive when the contact presses into the pad |
| `shear` | `(n, rows, cols, 2)` | tangential force in N along the pad axes `u` and `v` |
| `pressure` | `(n, rows, cols)` | normal pressure in Pa, `normal / area` |
| `total` | `(n, 3)` | world force in N on the pad from the counted contacts |
| `count` | `(n,)` | number of contacts counted |

`spread` spreads each contact over the taxels with a Gaussian of that width in m. `capacity` keeps at most
that many of the pad's own contacts per environment, deepest first; other contacts in the scene do not count
against it.

```python
import neuron_sim as ns

scene = ns.Scene()
scene.add_box((0.25, 0.25, 0.04), name="pad", pos=(0.0, 0.0, 0.1), fixed=True)   # the geom is named "pad"
scene.add_box((0.06, 0.06, 0.06), name="block", pos=(0.0, 0.0, 0.2), mass=0.4)
sim = scene.build(nenv=2, device="cpu")
sim.step(1000)                                      # the block lands on the pad and settles

grid = ns.sensors.taxel_grid(sim, geom="pad", shape=(5, 5))
sim.forward()                                       # contacts of the current state
reading = sim.query("tactile_taxels", grid=grid)
print(reading.normal.shape, reading.total[:, 2])    # (2, 5, 5) and the force along z on each pad
```

## Range scans

`sim.query("range_scan", scan=..., ...)` casts beams on the poses of the last step or `sim.forward()`
(`refresh=True` runs `sim.forward()` first). It needs no option and no sensor in the model.

| `scan` | Arguments | Result |
|---|---|---|
| `"lidar"` | `site`, `azimuth`, `elevation=(0.0,)` (radians, site frame) | `"distance"` and `"geom"`, `(n, len(elevation), len(azimuth))` |
| `"height"` | `site`, `x`, `y` (metres, site frame) | `"distance"` and `"geom"`, `(n, len(y), len(x))`, the travel along the site's -Z axis |
| `"depth"` | `camera=None` (one camera, or every camera) | `"depth"`, `(n, ncam, height, width)`, or `(n, height, width)` for one camera |

- `site` and `camera` take a full model name, an id, or in a scene the short name without the entity prefix.
- Lidar and height hits are clamped to `[minimum, maximum]` metres (default 0 and infinity). A beam that hits
  nothing is -1 in both arrays. Beams do not hit the geoms of the site's own body.
- On a Sim with contact `Options(nonconvex=...)`, `geom` is the MJCF geom id.
- An argument the scan kind does not use (`elevation` for a height scan, `minimum` or `maximum` for depth,
  `camera` for lidar, ...) raises `OptionsError`.
- Depth is the axial distance along each camera's viewing axis, as `camera.render(depth=True)` gives it.
- `env_ids` picks environments, in the order given.

```python
import numpy as np

# on the drone scene above: "imu" is the site of the drone's gyro
angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
ring = sim.query("range_scan", scan="lidar", site="imu", azimuth=angles)
ring["distance"].shape                            # (4, 1, 64)
offsets = np.linspace(-0.5, 0.5, 9)
grid = sim.query("range_scan", scan="height", site="imu", x=offsets, y=offsets)
grid["distance"].shape                            # (4, 9, 9)
```

## State

The readings are the simulation field `sensordata`, one row per environment, the readings of all sensors
side by side. `sim.sensor(name)` slices one sensor out of it; `sim.mjmodel.sensor_adr` and `sensor_dim` say
where each sensor starts and how wide it is (`sim.mjmodel` can be `None`, for example for a Sim made from an
engine model). With a schedule (`interval` or `delay`), each step copies the delivered readings
(`sensor_held`) back into `sensordata` after the schedule runs, so `sim.sensor(name)` and
`sim.read("sensordata")` return the delayed readings.

`sim.solver("sensors")` exists when `ns.sensors.Options` was given (without it, `NotAttachedError`). Its
`read`, `write` and `reset` work with a schedule or views:

- with a schedule, `read(*fields, env_ids=None)` returns the schedule state (`sensor_clock`, `sensor_held`,
  ...) and the state of the operators on the raw readings; `write(env_ids=None, **fields)` replaces that
  operator state (samples, bias, ...) and needs at least one such operator (a plain schedule has no write);
  `reset(env_ids=None)` restores both;
- with views, `read(*fields, env_ids=None, joint_ids=None, body_ids=None, slot_ids=None)` returns the
  published views, `write` commits a `sim.write` together with the refreshed views, and `reset` keeps the
  last publication until the next commit.

Without a schedule or views, `read` raises `NotImplementedError`; read the model sensors with
`sim.sensor(name)` or `sim.read("sensordata")`.

## Terms, queries and tools

The sensors topic has no terms. Queries work on the current state and need no option (a few of them need
an acceleration-stage sensor in the model, see Limits); state a query carries between calls (rings, ledgers,
estimates) is passed back in by you.

- `sim.query("tactile_taxels", grid=...)`: the taxel reading of a pad (above).
- `sim.query("range_scan", scan=..., ...)`: lidar patterns, height grids and camera depth (above).
- `sim.query("contact_report", geom_ids=None, capacity=None)`: the current contacts with world forces, and
  the signed net force on each of `geom_ids`. Geometry ids are MJCF geom ids, as `sim.read("contact_geom")`
  gives them: with contact `Options(nonconvex=...)` every convex piece of a mesh is reported on its mesh
  geom, `geom_ids` takes MJCF ids and `net_force` sums all pieces. `view_support_wrench` and
  `support_phase_view` take `geom_group` with one entry per MJCF geom.
- `sim.query("imu_specific_force", body_ids=..., mount_pos=..., mount_quat=...)`: IMUs mounted on bodies:
  point acceleration, specific force, gyro and angular acceleration. It reads the body accelerations that the
  step computes only for a model with an accelerometer, force, torque, framelinacc or frameangacc sensor; on
  any other model it raises `ValueError`: add such a sensor to the model (see Limits). `mount_quat` is scaled
  to unit length; a zero or non-finite one on an active IMU raises `InvalidArgumentError`. An environment whose
  body state is not finite reads NaN in its own rows only.
- One environment that blows up does not stop these queries for the others. `view_joint_margins` reports
  `valid` False and NaN margins for that environment. `view_imu_preintegration` (without `length`) keeps the
  previous delta of a row whose reading is not finite, and its `elapsed` does not grow. The default `valid` of
  `joint_load_envelope` is the set of finite loads, so a non-finite load counts as zero in its own row.
- `sim.query("body_group_momentum", membership=...)`, `sim.query("view_kinetic_partition", membership=...)`
  and `sim.query("gravity_energy_view", members=...)`: mass, centre of mass, momentum, kinetic energy and
  potential energy of body groups. With per-environment body records (`ns.rigid.Options(body_override=...)`
  or `ns.randomize` mass, centre-of-mass or inertia ranges) they use each environment's record mass, centre
  of mass and inertia, as the step does, on every device; a record mass changed between two
  `gravity_energy_view` frames shows in `mass_delta`. Its `valid` mask `(nenv,)` gates the frame commit on
  every device: a row where it is False reports its values and keeps its previous frame row.
- `sim.query("observation_stats", count=None, mean=None, m2=None)`: merges the current `sensordata` into
  running statistics and normalizes it; pass the returned fields back on the next call.
- `sim.tool("env_observation_layout", fields=..., groups=...)` and `sim.tool("observation_pack", routes=...,
  width=...)`: pack simulation fields into an observation frame per environment.

The body arguments of `task_velocity_view`, `task_wrench_view`, `observation_derivative`,
`orientation_history_view`, `group_wrench_view`, `trajectory_error_view`, `rolling_camera_projection`,
`rolling_shutter_view` and `view_frame_handover` (`frame_bodies`, `target_body`), the `reference` of
`depth_point_view`, and the sites of `sensor_mount_randomization` (one site or a list), take ids or names (a
full name or a unique short name). An id outside the model raises `OutOfRangeError` (also an IndexError), so -1 does not
read the last body.

The full list, with the status of each operator: [operator catalogue](../operators/sensors.md).

## Devices

`device="cpu"` is the reference device (NumPy on the host; `"reference"` is also accepted). `"simulator"`
runs the NKI kernels in the NKI simulator and `"trainium"` on a NeuronCore. See [devices](../devices.md).

- The model sensors, range scans (rangefinders), the schedule (`schedule`, `interval`, `delay`) and the batch
  views run inside the step on every device.
- The operators on the raw readings (`imu_noise_process` and the other fields of that group, the decimator
  and the clock randomization) run in the host stage `sensor_terms` inside the step, on every device: on `"cpu"`
  their NumPy references, on `"simulator"` and `"trainium"` their kernels. On `"trainium"` the stage runs between
  the resident launches: `sensor_raw`, `time` and the operators' state are copied off the resident batch and the
  frame and the changed state are copied back before the schedule's launch samples it
  ([host stages](../devices.md#host-stages-in-the-trainium-step)).
- `writeback` is a kernel: it runs on `"simulator"` and `"trainium"`; on the reference device it raises
  `NotImplementedError`.
- `tactile_taxels` runs its contact query on the Sim's own device; the binning into taxels is done on the
  host.
- `range_scan` lidar and height scans run on the Sim's own device. On `"trainium"` the poses are read back
  and the scan kernel runs on that copy. Depth images come from the batch camera.
- `actuator_work_view`, `drive_tracking_view`, `group_observation_stats`, `joint_load_envelope` and
  `support_phase_view` have no array-level device entry: on `"simulator"` and `"trainium"` their queries build
  the kernel and launch it on its ports, on `"cpu"` they run the NumPy reference, in the Sim's dtype.
- A few operators are reached only through `ns.ops`, and `ns.ops.run` refuses them on every device.
  `contact_unreduced_force`, `contact_geometry_unreduced` and `first_contact_wrench` are kernels without a
  cpu reference: on `"simulator"` or `"trainium"`, build one with `ns.ops.build(name, ...)` and run it with
  `ns.ops.launch(kernel, device=..., **ports)`. `sensor_frame_indices`, `sensor_input_versions`,
  `sensor_output_bindings`, `sensor_shared_derivations` and `sensor_stage_inputs` are host building blocks
  of resident observation programs: `ns.ops.locate(name, "host")` returns the module with their functions.

## Examples

- `examples/sensors/imu_readings.py`: the gyro and accelerometer of rocking drones, read by sensor name with
  `sim.sensor`; delayed delivery with `ns.sensors.Options(delay=...)`.
  `python examples/sensors/imu_readings.py --steps 400 --delay 0.01`
- `examples/sensors/tactile_pad.py`: a taxel grid on a pad (`ns.sensors.taxel_grid`,
  `sim.query('tactile_taxels')`) reads the force of a resting block. `python examples/sensors/tactile_pad.py`
- `examples/sensors/lidar_ring.py`: a spinning lidar ring (`sim.query("range_scan", scan="lidar", ...)`)
  scans the obstacles around it; a scan file and a top-down picture of the hits.
  `python examples/sensors/lidar_ring.py --beams 72`

## Limits

- A schedule needs a model with enabled sensors (`ValueError` otherwise). Intervals and delays are counted
  in whole steps: an interval is at least one step and a delay is rounded up to whole steps; a delay of
  2048 steps or more raises `ValueError`. With the model's own intervals, every sensor's initial phase must
  be zero (`NotImplementedError` otherwise).
- A schedule (or any operator on the raw readings) and batch views cannot be attached together.
- The operators on the raw readings are refused on `"trainium"`; `writeback` is refused on the reference
  device.
- `imu_specific_force`, `view_material_points`, `view_wrench_sensor`, `relative_acceleration_view` (without
  `linacc` / `angacc`) and `group_wrench_view` with `source="cfrc_ext"` read the body accelerations and forces
  (`cacc`, `cfrc_int`, `cfrc_ext`) that the step computes only for a model with an accelerometer, force,
  torque, framelinacc or frameangacc sensor and sensors enabled. On any other model they raise `ValueError`:
  add such a sensor to the model.
- Each model sensor family runs in the step only when the model has sensors of that family and sensors are
  enabled; selecting one with `Options(terms=...)` is refused with the sensor types that add it.
- A tactile reading counts the contacts of the last solved frame: call `sim.forward()` after changing the
  state by hand. A rangefinder skips the geoms of its own body.
