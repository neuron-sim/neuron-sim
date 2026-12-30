# Known limits

This page lists what the engine does not do today, by area. Each item says what to use instead where there
is a way. The topic and guide pages give more detail.

## Devices and platforms

- Trainium is the only accelerator. There is no GPU device.
- The simulator and trainium run float32 only. float64 runs on the reference device (`device="cpu"`) only.
- The simulator and trainium need Python 3.12, 3.13 or 3.14, the versions the Neuron toolchain is built for.
  The NKI simulator does not run natively on macOS or Windows (see [Install](install.md)).
- Many terms and step variants run on the host and are refused on trainium when they are attached. The
  message names them. [Devices](devices.md) lists them by topic.
- On trainium, calling one operator outside a step (`ns.ops.run(name, ..., device="trainium")`) uses a
  launch path of its own, apart from the step program. Terms, queries and tools on trainium use it too. The
  operator statuses describe the kernels, not that path.

## Models

- Models are MJCF or URDF files (or a `mujoco.MjModel` or `mujoco.MjSpec`), compiled by MuJoCo 4.1.x.
- These MuJoCo features raise `ns.errors.UnsupportedModelError` when the Sim is made. The message says what to
  use instead.
  - The `implicit` and `discrete` integrators. Use `Euler`, `implicitfast` or `RK4`, in the model or with
    `ns.rigid.Options(integrator=...)`, which replaces the integrator before the check (also with contact
    `Options(nonconvex=...)`).
  - The PGS solver in the model's `<option>`. Use Newton or CG there; PGS is available as
    `ns.solver.Options(method="pgs")`.
  - `noslip_iterations` in the model's `<option>`. Set it to 0; NoSlip is available as
    `ns.solver.Options(noslip_iterations=n)`.
  - Every `<flag>` enable setting except `energy` and `invdiscrete` (`invdiscrete` only with the Euler and
    `implicitfast` integrators).
  - MuJoCo `flex` bodies. Use `scene.add_deformable` (see [Deformable bodies](guide/deformables.md)).
  - Plastic joints and engine plugins.
  - The ellipsoid fluid model (`fluidshape="ellipsoid"`).
  - Fluid forces (`density` or `viscosity` above 0 in `<option>`) with the `implicitfast` integrator, unless
    both the spring and damper passive forces are disabled. Use `Euler` or `RK4`, or set both to 0.
  - Actuators with user, DC-motor or PID dynamics, gain or bias, SO(3) gain or bias, or an SO(3)
    transmission; actuator armature (move it onto the joint).
  - A spatial tendon that wraps two or more geoms in a row between two sites (or the idlers after a spool),
    unless every geom in that run is a cylinder.
  - Damped slack cables (a spatial tendon with springlength "0 L", L > 0, and damping) and plastic tendons
    with the `implicitfast` integrator, unless the damper passive force is disabled. Use `Euler` or `RK4`.
    The integrator checked is the one the Sim runs with, after `ns.rigid.Options(integrator=...)`. An
    engine `Model` given to the Sim, or rigid Options attached later, is checked when the Options are
    attached and raises `NotImplementedError`.
- These actuators raise `NotImplementedError` when the step is built: body and slider-crank transmissions
  (joint, joint-in-parent, tendon and site transmissions are supported), an actuator delay, and actuators
  with more than one control, output or activation value. With the `implicitfast` integrator an actuator
  delay is refused earlier, when the Sim is made.
- These passive-force features raise `NotImplementedError` when the step is built (the first step or
  forward), not when the Sim is made: polynomial stiffness or damping (`stiffnesspoly` or `dampingpoly` on
  a joint, tendon or actuator), actuator damping (`actuator_damping`), and geom or pair adhesion. With the
  `implicitfast` integrator, joint or tendon polynomial damping is refused earlier, when the Sim is made
  (unless the damper passive force is disabled).
- A compiled model whose tendon spring range has lower > upper raises `ns.errors.InvalidArgumentError` when
  the Sim is made, as MuJoCo's compiler does.
- A height field with a NaN or Inf height raises `ValueError` when the Sim is made; the message names the
  asset, the row and the column.
- Kernels are generated for one model. Sizes, kinematic tree levels and collision pair tables are fixed when
  the Sim is made.

## Contact

- The contact slots are fixed when the Sim is made: each geom pair has a fixed number of candidate contacts,
  and a `max_contact_points` numeric in the model caps the slots of each condim. On the simulator and
  trainium, a model without the numeric whose candidates' constraint rows do not fit one NeuronCore partition
  gets an automatic cap: the most slots that fit by a conservative estimate of the step's on-chip memory, at
  one environment per partition. The reference device keeps a slot for every candidate, so the two devices
  agree while no environment overflows; their states have different contact-slot counts, and a checkpoint of
  one does not load into the other. When an environment has more contacts than the slots hold, the deepest are kept, the
  others are dropped, and the `CONTACT_OVERFLOW` flag of that environment is set (`sim.flags()["decoded"]`).
  A model whose rows fit but whose step kernels still do not, and a model with so many dofs that not even one
  slot fits, raise `CapacityError` when the step is built; set a smaller `max_contact_points`, or use the
  reference device. The cap is sized for one environment per partition: inside `ns.envs_per_partition` above
  1 a capped model can still raise it.
- A `max_contact_points` numeric inside a file added with `Scene.add_robot` becomes the scene's at build: when
  every robot added that way has one, the scene's cap is the sum of theirs. A robot without the numeric leaves
  the scene without a cap. A numeric of the scene's own wins
  (`scene.spec.add_numeric(name="max_contact_points", data=[n], size=1)` before `scene.build`); add one when
  the scene's own shapes add many contacts, since the robots' sum does not count them.
- Some geom pairs have no contact routine: a cylinder or an ellipsoid against a box, a mesh or a height
  field; two height fields; and any SDF geom. A model that would collide such a pair raises
  `UnsupportedPairError` (an `ns.errors.UnsupportedModelError`, also a `NotImplementedError`, from
  `neuron_sim.runtime.layout_contact`) when the Sim is made. Exclude the pair with `contype`/`conaffinity`
  bitmasks or a body exclude. `ns.contact.pair_devices()` lists every pair of shapes with the devices its
  contact routine is verified on.
- A nonzero margin plus gap between a height field and a box or mesh is refused.
- Two ellipsoids, or an ellipsoid and a cylinder, need a zero margin and gap on every device
  (`NotImplementedError` otherwise).
- Height fields on the simulator and trainium: each pair works in a moving window of the field, and the
  window must fit in on-chip memory. A window that does not fit raises a `CapacityError` (a `ValueError`) that
  names the pair and the window; use a coarser field, a smaller solid or the reference device. A sphere window
  above 50 slots raises `CapacityError` too.
- Height-field contact: spheres, capsules, boxes and meshes collide with a height field on every device,
  within the window limits above; `ns.terrain.contact_shapes()` gives the devices on which each routine is
  verified. Ellipsoids and cylinders never collide with a height field (see above).
- Non-convex meshes are split into convex pieces only when `ns.contact.Options(nonconvex=True)` builds the
  model: from an MJCF or URDF path, MJCF text or a `mujoco.MjSpec`, or through `ns.Scene`. It needs SciPy
  (the `mesh` extra). A model may need at most 4096 cross-piece seam comparisons; more raise `ValueError`
  when the model is built (next to a 24-joint hand, about 7 pieces is already too many). A mesh that cannot
  be decomposed within the budgets also raises `ValueError` at build, naming the mesh.
- The queries `contact_without_force_rows`, `contact_adhesion_body_force`, `double_contact_body_wrench` and
  `resident_contact_origin` have no NumPy reference: they run on the simulator and trainium only.

## Constraints and solver

- Equality constraints of type connect, weld, joint and tendon are supported; other types raise
  `NotImplementedError`.
- The CG solver of the model runs only with islands disabled (`<flag island="disable"/>`) when the model has
  constraints. NoSlip and the cone groups also need islands disabled.
- With the RK4 integrator, a setting that replaces the solve (`ns.solver.Options(method="pgs")`, NoSlip,
  cone groups) raises when the step is planned.
- Every PGS, TGS and NoSlip variant of `ns.solver.Options`, and every `Sleep` choice that adds a hook to the sleep
  advance (`decision`, `wake`, `joints`, `source="noslip"`), runs inside the step in the host form of its stage:
  the reference solve or sleep step runs on the host (on trainium as a host stage between the resident launches)
  and only the variant's operators run their kernels. The TGS `load_steps` setting is the opposite: it runs in the
  resident TGS plan, on trainium only, and is refused next to a TGS variant.
- PGS and TGS fill `efc_force` with impulse / dt. TGS fills only the contact rows (normal and sliding) and
  the slide-limit rows; its spin and rolling rows stay zero. A `pgs_solve=...` hook leaves every row at zero
  and is refused next to touch, contact, force and torque sensors.
- The `pgs_solve` and TGS kernels invert a body inertia from its determinant. A record inertia that is not
  positive definite gets a zero inverse there, where the "cpu" solve inverts its positive principal moments.
- The query `mixed_contact_dim_force` has no NumPy reference: it runs on the simulator and trainium, and a
  `"cpu"` Sim raises `NotImplementedError`.
- Maximal-coordinate joints: joint kinds with parameters and sweeps other than the plain ordered sweep run on
  the reference device only. The loop methods `"moving"` and `"wake"` of `ns.constraint.Options` are refused
  on trainium.

## Actuation and robotics

- The PD gains of `scene.add_robot(kp=..., kv=...)` are fixed when the scene is built and are the same in
  every environment.
- The keyframes of a robot file are kept on its entity, not in the model: read one with
  `robot.keyframe(name)` and set it with `robot.set_qpos`. When added entities change the size of the state,
  the model keyframes of the scene source are dropped, with a warning. `keyframe=` of `sim.reset` and of
  `ns.GymBatch.reset` is an index into the model's keyframes, so it does not reach a robot file's keyframes:
  pass `qpos=` built from `robot.keyframe(name)` instead.
- On trainium the drive laws, the inserts and the PD laws other than `implicit_pd_ball` of
  `ns.actuation.Options` run on the host between the step's launches. They copy their fields from the resident
  batch and back in every step, and launch their kernels on the NeuronCore. This path has run only with every
  launch in the NKI simulator, not yet on a chip. The tools `general_actuator_restart` and
  `implicit_pd_restart` refuse trainium: they read and write a host batch.
- An explicit actuator channel delays by at most 64 steps; an MLP drive has 1 to 32 hidden units.
- Inverse dynamics (`sim.query("inverse")`) on trainium refuses a model with tendon armature or `INVDISCRETE`
  with a `NotImplementedError`; the cpu and simulator devices evaluate them.
- Inverse kinematics moves hinge and slide joints only; a ball or free dof raises `ns.errors.ControlError`.
- Inverse kinematics on trainium needs one environment per partition (`ns.envs_per_partition` 1). The state
  comes back exactly, and the derived fields (body poses, contacts, sensor values, forces) are recomputed by
  a forward pass. IK with `device="trainium"` needs a Sim on trainium, and IK with `device="simulator"` needs
  a float32 Sim.
- `ns.GymBatch` on trainium reads its `fields` back to the host on every step and reset, for the callbacks, and
  the per-environment `flags` with them (with an `action` callable also `ctrl`, when `fields` lack it).
  A reset or autoreset also runs the reset rows forward (`sim.forward(env_ids=...)`): their state is read,
  placed on the device as a batch of their own, run forward, read back and written into their rows.
- `info["bad_ctrl"]` of `ns.GymBatch` is a host check of the controls a step used, not a device flag: `sim.flags()`
  has no `BAD_CTRL`, and a `sim.step` outside `GymBatch` reports nothing when the guard zeroes a row's controls.
  `GymStep` (`neuron_sim.envs.gym_step_extension`) reports neither `bad_state` nor `bad_ctrl` and takes no `reset_policy` or `decimation`.

## Sensors

- A sensor schedule (`ns.sensors.Options(delay=...)` or `interval=`) needs enabled sensors. Delays are
  rounded up to whole steps and must stay below 2048 steps.
- A sensor schedule and batch views (`views=True`) cannot be attached together.
- `writeback` is refused on the reference device.
- Tactile readings (`sim.query("tactile_taxels", ...)`) use the contacts of the last step or
  `sim.forward()`. Call `sim.forward()` after changing the state by hand.

## Deformable bodies

- Cables have no NumPy step: the cable topic runs on the simulator and trainium only, and
  `add_deformable("cable", ..., attach=...)` needs one of those two devices too. Only the cable-rigid link
  used directly, `ns.coupling.Options(ns.coupling.Link("cable", "rigid", ...))`, also runs on the reference
  device, in float32.
- A cable that is not tied to rigid bodies binds its next frame on the host between steps. On the simulator
  `sim.step(n)` therefore runs it one step at a time.
- Only one deformable kind of a scene may couple or attach to rigid bodies: a Sim steps one coupling link.
- An MPM body cannot be pinned, attached (`attach=`) or coupled (`couple=`) to rigid bodies. It meets only
  the walls of its grid domain and the scene's ground planes. `MpmLiquid`, `MpmPlastic` and `MpmSand` run the
  host MPM advance on every device; on the simulator and trainium their frame keeps one environment per SBUF
  partition, so they have no wide, bricked or streamed step for large scenes. Their trainium scenes are checked on
  the NKI simulator (`tests/support/simulated_trainium.py`); the chip test has not run yet. `MpmPlastic` has no
  volumetric stiffness.
- On trainium a selected MPM stage (`ns.mpm.Options` `transfer`, `stress`, `grid_solve`, `gradient` or a force,
  velocity or particle term) runs the host advance between the resident segments: every step copies the MPM
  frame from the device and back, and each stage launches its kernel as a standalone operator. Checked on the
  NKI simulator (`tests/support/simulated_trainium.py`); the chip test has not run yet.
- SPH: mesh, height-field and SDF geoms are not boundaries; they are skipped with a warning. Coupled
  (`couple=`) and uncoupled SPH bodies cannot share a scene. `couple=` needs the Euler integrator, no
  constraints between rigid bodies, bodies that hang directly from the world with aligned inertia axes, and
  no mocap body, so a coupled scene has no camera.
- On the simulator and trainium an MPM (`MpmElastic`) scene that fits one SBUF partition of 212,984 bytes
  keeps one environment per partition: a few hundred particles on a small grid (at most 434 on the smallest
  grid; 125 particles on grids of up to about 1,350 nodes). `scene.build` spreads a larger scene over the 128
  partitions of a NeuronCore, one environment per launch: at most 25,600 particles on the smallest grid, 125
  to 1,000 particles on grids of up to 59 x 59 x 59 nodes, and fewer nodes for more particles (10,000
  particles on up to 32 x 32 x 32), because the particle-grid exchange is limited to 1,000,000 instructions
  per step. When the spread step does not fit, `scene.build` cuts the grid into bricks planned from the
  particles if a plan fits, and the step keeps each particle in the bucket of its brick: 8,000 particles then
  fit on 43 x 43 x 43 nodes, and compact bodies reach about 27,000 particles (on 20 x 20 x 20 nodes). The
  buckets have spare slots, which also take HBM, and the bytes counted for this path are an upper bound. A
  scene too large for that keeps its particles in HBM and streams them through the grid a block at a time:
  grids of up to 59 x 59 x 59 nodes, and particles bounded by the HBM of a core (about 1.2 kB per particle and
  environment, est.: up to about ten million in one environment on a small grid) and by 100,000,000 exchange
  instructions per step (about one million particles on 32 x 32 x 32 nodes, 162,688 on 59 x 59 x 59).
  `examples/mpm/jelly_on_ground.py --huge` streams 97,336 particles, at most 96 environments. The bricked and
  streamed paths have not yet run on the simulator or a chip, and like the spread path they take the default
  step only. On the bricked path a particle that moves more than about one cell in a step, or finds its new
  bucket full, keeps its slot; if its stencil has left the window it is flagged in `abnormal` and loses part of
  its exchange for that step, until `sim.solver("mpm").rebucket()` (or a write of the positions) moves it on
  the host.
- The elastic FEM step keeps one environment in one partition up to about 380 tetrahedra on the simulator and
  550 on trainium; a larger mesh takes the wide path, one environment over the 128 partitions of a launch (one
  launch per environment), up to 73,216 tetrahedra, with gravity and material damping but without FEM terms or
  step options, and with `attach=` on the simulator only (refused on trainium). A still larger elastic mesh
  without `attach=` takes the streamed path: its fields stay in device memory and pass through SBUF a few rows
  at a time. Its limits are that memory (about 824 bytes per tetrahedron and 184 per node per environment, plus
  200 bytes per tetrahedron once, against about 12 GiB per NeuronCore, an estimate; about 12 million tetrahedra
  for one environment), the mesh order (neighbours must have close numbers; a voxel cross-section up to about
  100 x 100 cells) and time. `FemPlastic` and `FemViscoelastic` have no wide path: on the simulator a mesh
  whose history tables pass one partition (204 bytes per tetrahedron and 48 per node) is refused.
- The all-pairs SPH step keeps one environment in one partition: at most 32 SPH particles without boundary
  samples (31 on trainium; about a dozen with a small box container). A larger uncoupled liquid takes the
  cell-sorted step, one environment over the 128 partitions of a launch, with its particles in device memory: up
  to about 300,000 fluid and boundary particles per environment (an estimate), about 690 bytes each. That step
  has not yet run on the simulator or a chip. It runs the default step only (no terms, variants, term state,
  frame, or the sph-rigid link), and on the simulator and trainium it needs the same external force on every
  particle. A coupled (`couple=`) scene must fit the all-pairs step on those devices. Its per-list-slot pair
  outputs (`ns.sph.SortedConfig(pair_outputs=True)`) run on cpu only; the simulator and trainium refuse such a
  Config when it is attached.
- The MPM wide path, the FEM wide and streamed paths and the SPH cell-sorted step have not yet run on the
  simulator or a chip. Their sums add in another order, so they are expected to match the reference device to
  float32 rounding, not bit for bit. `scene.build` counts the bytes (and, for the MPM wide path, the
  instructions) each step kernel needs, temporaries included, and refuses a larger scene with a `SceneError`
  that gives the sizes and what they need. For MPM and SPH the count is the one the kernel build refuses on;
  for FEM it is the SBUF the kernels declare, a little stricter than their build. The trainium compile checks
  its own allocation on top. cpu has no such limit. The topic pages (MPM, SPH, FEM) give the numbers.
  [Device scene size](design/device-scene-size.md) explains the limit and the plan to lift it.
- PBD, FEM, cloth and cable bodies have no contact with the ground, with rigid geoms or with themselves. They
  meet rigid bodies only through `attach=`.
- PBD: `PbdElastic` and `PbdCloth` bodies cannot share a scene. `attach=` is refused on trainium, and needs a
  float32 Sim, the Euler integrator, no actuator activation state and bodies that hang directly from the
  world. It cannot be used with `ns.randomize.Options` or `ns.rigid.Options(body_override=True)`, on any
  device.
- `FemPlastic` and `FemViscoelastic` run on the reference device and the simulator only. They get no gravity
  and no material damping, and cannot be mixed with `FemElastic` bodies. `FemPlastic` uses small strains, so a
  large rotation reads as strain.
- Cloth runs in float32 only. `attach=` needs `weight=False`. Cloth positions can be set on trainium only;
  velocities cannot be set. Cloth cannot tear.
- On the simulator and trainium the cloth program runs one environment's cloth in one SBUF partition and keeps
  the tables of a large sheet in device memory, read a block at a time. Flat sheets of up to 64 x 64 vertices
  (4,096 vertices, 7,938 triangles) are checked, with and without weight; 128 x 128 builds. A larger sheet costs
  more instructions per step: about 0.13 million per launch batch for 64 x 64, 1.6 million for 128 x 128. A
  cloth with a step variant runs the host step on the simulator and has no such limit there. On a chip
  (2026-12-29) the cloth wiring cases and the cloth operator tests ran on trainium; on 2026-12-30 the weighted
  11 x 11, 32 x 32 and 64 x 64 sheets stepped there within the cpu bound.
- On trainium a large cloth sheet is slower per step than on cpu. On a chip (2026-12-30, 2 environments) the
  cloth step of a 64 x 64 sheet took 626 ms (2,029 ms before the block schedule below; cpu about 255 ms) and the
  cloth-rigid step 674 ms (2,085 ms; cpu 239 ms); the cloth step of 32 x 32 94 ms (155 ms; cpu 69 ms). The fan sums of a sheet whose tables
  stay in device memory read only the table blocks the sheet's own layout reaches, worked out when the model is
  built: 236 ms at 64 x 64 (1,645 ms reading every block). A state whose faces, hinges or seams are stored in
  another order (a restored or set state of another layout) needs rows outside those blocks; the runtime reads a
  512-byte count from the device after each sums launch and runs the full kernel again on that batch
  (`repair=True` in `Sim.last_run()`), so such a state steps at the old speed. Smaller node chunks would cut the
  sums further (148 ms at chunks of 128) but cost more instructions a step than the 64 x 64 budget allows.
- The cloth restore kernel (`cloth_batch_state.restore` on the simulator and trainium) is one kernel for sheets
  of up to 21 x 21 vertices. A larger sheet runs as a sequence of leaf kernels (about 30 launches per batch)
  that keep its tables in device memory; 64 x 64 gives the reference's bits on the NKI simulator (about ten
  minutes there) and on a chip (2026-12-29, about thirteen minutes with the compiles).
- Cables run in float32 only. A cable takes new positions and velocities only as a new frame target of its
  solver; the handle's `set_positions` and `set_velocities` raise.
- The cable step variants (`ns.cable.Options` `axial`, `node_step`, `chain`, `bending` and `reel` other than their
  defaults) and the cable operators that need added step fields other than `cable_node_temperature` and those of
  `transport="material"` run on the simulator only: the resident cable program of trainium has no place for them,
  and attach refuses them there (`NotImplementedError`). See [Cable](topics/cable.md).
- On trainium `transport="material"` binds a frame on the host before every step that follows a step, as the
  simulator does, so `sim.step(n)` steps such a cable one step at a time there. It is checked on the NKI simulator
  only; the chip test has not run yet.
- Not available: corotated and Neo-Hookean materials (MPM and FEM), MPM snow and muscle, a position-based
  liquid, and a divergence-free SPH solver (`ns.sph.Options(pressure="dual")` is the projection that exists).
  `ns.deformables.NOT_AVAILABLE` lists them with the reason.
- The MPM step uses one grid level. The query `mpm_grid_transfer` returns the grid moved to a finer or
  coarser level; no step runs on it.
- Tetrahedral mesh files go through `file=`; `mesh=` takes surface meshes only. Surface meshes other than
  OBJ and STL need the optional `trimesh` package.

## Coupling

- The terms, temperature, variant and slider of a link with a coupling step are refused on trainium.
- The cloth-rigid link (`attach=` on a cloth) on trainium takes sheets of up to 64 x 64 vertices, with or without
  seams (a sheet from `add_deformable` has none). Measured on a chip (2026-12-29), against cpu within 16 float32
  eps of 1 + |value|: flat sheets with one seam of 12 x 12, 32 x 32 and 64 x 64 vertices over two steps, and
  sheets without seams of 5 x 5 (six steps), 21 x 21 and 63 x 63 (two steps). The 64 x 64 sheet took about 33
  minutes with its compiles, the 63 x 63 sheet about 29. A NaN on a link to a body without degrees of freedom is quieted by the simulator's
  commit but not by trainium's.
- Every term of a joined link runs on trainium. That is checked on the simulator, and the chip test has not run
  yet. `rigid_fem_cable_joint` and `rigid_cloth_cable_joint` were also checked over twenty coupled steps on
  trainium code whose launches ran in the NKI simulator (`tests/support/simulated_trainium.py`).
- The links fem-cloth, cloth-pbd, cable-pbd, sph-cloth, sph-fem and sph-pbd, and the triples, run on the reference
  device and the simulator only.

## Rendering

- All cameras of a scene share one resolution.
- Cameras are added before the build (`scene.add_camera`). After the build a camera can be moved with
  `camera.set_pose`, and only when it sits on a mocap body (every camera of `add_camera` does).
- There is no interactive viewer. `ns.preview` draws one environment with MuJoCo's own renderer; it shows
  the rigid bodies only and needs OpenGL.
- The batch camera (`camera.render()`) shades the geom colours flatly: no material colours, textures or
  shadows. It refuses geoms with an alpha strictly between 0 and 1, material alpha other than 1, and
  orthographic cameras (`NotImplementedError`).
- On the simulator and trainium, in a model with a height field, the batch camera draws at most 16,384
  triangles in all, the terrain's triangles included (`CapacityError`). The reference device has no such
  limit.
- On trainium the batch camera's time grows with the pixels times the scene's primitives: the quick start's
  hand (1,191 flat triangles, 21 curved geoms) at (320, 240) takes about 0.9 s per 8 environments on a trn2
  chip. A batch is drawn by several launches of 8 environments or more, each estimated to stay under 10 s, as
  the Neuron runtime stops one launch after 30 s (`NRT_TIMEOUT`); a scene whose 8 environments alone take
  longer than 30 s still stops there. The lit frame of `ns.render.Options(lighting=True)` draws a batch in one
  launch.
- A tile of the batch camera holds the nearest 128 triangles and planes reaching it. More set the environment's
  `RASTER_OVERFLOW` flag, add the dropped count to its `raster_overflow` counter, and draw the tile again from
  every primitive (slower, same image). Curved geoms (spheres, capsules, ellipsoids, cylinders) are intersected
  exactly and do not count: their tessellation triangles are not binned.
- Where two curved geoms (or a curved geom and a flat surface) are within float32 rounding of each other in
  depth, as at the seam of two touching capsules, the batch camera on the simulator or trainium may show the
  other one than the reference does: its ray intersections round differently. The test suite finds such pixels
  with a derived float32 bound (`tests/support/raster_ambiguity.py`); the quick start's hand with the arm's
  poses spread over 128 environments has about one in 50,000 pixels.
- On trainium, `camera.render` writes into the published raster fields, so it replaces the lit frame of
  `ns.render.Options(lighting=True)` for that step.
- Images show the poses of the last step or forward. After a `sim.reset`, `sim.write` or `camera.set_pose`
  without a step, pass `refresh=True` to `camera.render`. A path-traced frame made by the step loop before a
  `sim.reset` is returned until the next step unless `refresh=True` is given.
- The tool `render_world_pose` has no NumPy reference: it runs on the simulator and trainium, and a `"cpu"`
  Sim raises `ns.ops.DeviceUnavailable`. On `"cpu"`, `sim.tool("render_pose")` gives every world pose.
- On the simulator and trainium the shadow maps (`shadow_map` other than `"ray"`), `spotlight="shadow_map"` and
  the `projector_light` term launch their kernels at any `shadow_size` (64 to 2048 checked). No partition holds a
  whole map: the depth pass renders bands of map rows, each from only the triangles that can cover it, in chunks
  of a quarter of the scene's triangles joined by nearest depth, and the shading kernels fetch the texels their
  pixels sample between launches. Each shading kernel launches twice per tile of pixels (`soft_shadow`
  three times), and the maps travel through the host: on trainium the shadow step with a map runs on the host
  between the resident passes. The NKI simulator is slow at this: one step of a 16 x 12 frame with a 256 map takes
  about 15 s; use small images and few lights there.
- The other lighting and texture selections launch their kernels, on the simulator and on trainium. Their
  tables (texture atlases and frames, light profiles, decal atlases, the `material_layer_blend` weight texture and
  the `environment_light` mip chain) are kept in every partition next to a tile of pixels; one that does not fit
  raises `CapacityError` when the options are attached (the mip chain also in `sim.configure`), with the bytes the
  kernel build needs.
- On trainium the render pass that composes such a selection (raster with `clip`, the lighting step with an
  insert or `samples`, the texture step with a `texture_lookup`) runs on the host between the resident passes:
  every step copies the batch fields from the device and the pass's images back, as does the shadow step with a
  shadow map, `clip` or a fitted cascade. Checked on the NKI simulator (`tests/support/simulated_trainium.py`);
  the chip tests have not run yet.

Path tracer:

- There is no headlight and no ambient light, and the default background is black. A model with no light,
  no emissive material, no environment and no background renders black.
- Point and spot lights fall off as 1/r²; the model's `light_attenuation` is not used. A scene holds at most
  64 lights, counting active model lights, `PathLight` lights, sampled emissive geoms and the environment.
- Visible height-field and SDF geoms are refused. Put them in a geom group the path tracer hides (groups 3 to
  5 by default). A scene with no camera, with cameras of different sizes, with MuJoCo flex bodies, or with a
  light type the path tracer does not know is refused too.
- Textures and alpha cutouts apply only on planes and on meshes with texture coordinates.
- On the simulator and trainium every texture is held in on-chip memory in each lane, so all textures
  together must be small. Too much texture data raises a `CapacityError`; use smaller images or the
  reference device.
- The primitive table is held whole in on-chip memory: many hundreds of primitive geoms raise a
  `CapacityError` on the simulator and trainium.
- The mesh-bounds result is dense over rays and mesh tiles, so its memory grows with rays times tiles.
- `PathTrace(resident=True)` takes at most 256 mesh instance tiles; more raise a `ValueError`.
- Emitters with an emission texture or an alpha cutout are not sampled as lights. Paths still find them, so
  the image is unbiased, but noisier.
- MuJoCo's `tex_colorspace` is not read: colour textures are always decoded as sRGB.

## State, resets and randomisation

- A saved state holds no model. It is restored into a Sim with the same model, dtype and attached Options,
  including the terms with their constants as `sim.configure` left them. `remap=True` restores into a model
  whose named elements were re-ordered, for the integration state only. A state saved by 0.1.0 from a Sim with
  terms does not restore: it does not record their constants; save it again.
- A model with MuJoCo history or userdata (sensor delays, `<size nuserdata>`) cannot be saved or restored. On
  trainium, `sim.warmup()` (and so `scene.build`) then skips its warm-up with a warning, and the first step
  compiles the step program.
- The reset counts that a reset policy sees (`sim.reset_counts()`) belong to one Sim and are not saved.
  `sim.restore` and `sim.set_state` keep the target's counts; `sim.fork` and `ns.load` copy the counts of the
  Sim they are called on.
- `sim.clone` does not copy the reset values of the destination rows.
- `sim.fork` and `ns.load` need a file saved from a Sim with the same number of environments.
- `remap=True` restores no topic state, so it cannot be used with `ns.randomize.Options`.
- `ns.randomize.Options` and `ns.rigid.Options(body_override=True)` cannot be attached to the same Sim.
- `ns.rigid.Options(body_override=...)`, and `ns.randomize.Options` with body mass, centre of mass or inertia
  ranges, raise `ns.errors.UnsupportedSettingError` on the simulator and trainium when the model has gravity
  compensation or fluid forces (density or viscosity). Their kernels there take the model's body mass and
  inertia. Use `device="cpu"`, where those forces follow the per-environment records.
- The `reset` of a topic handle (`sim.solver(topic).reset(env_ids)`) resets whole environments, as
  `sim.reset(env_ids)` does: the rigid state and every attached topic. The cloth handle's `reset` is the
  exception: it restores the cloth rows only and leaves the rigid state and other topics as they are, and it
  works on trainium only. Use `sim.reset` to reset whole environments, and on the other devices.

## Speed settings

- The reference device ignores the speed settings (`ns.fused`, `ns.substeps`, `ns.shards`,
  `ns.envs_per_partition` and the solver switches). `ns.fused()` and `ns.shards()` act on trainium only.
- `ns.substeps(K)` has no effect on a Sim with topic extensions, terms or renders: their steps run one by one.
- On trainium the number of environments per partition is fixed when the state is placed, so
  `ns.envs_per_partition` goes around the creation of the Sim.
- `ns.envs_per_partition(G)` with G above 1 is refused wherever it cannot run: a step that does not fit
  on-chip memory (the error names the largest G that fits), a model the fused step cannot build, and topic
  extensions and renders. On trainium, dynamics queries, inverse dynamics, inverse kinematics and indexed
  resets with a pose stream also need 1.
- On trainium state packed with G above 1, `sim.forward()` (and so `scene.build`) copies the state through
  the host. So do `sim.restore`, `sim.set_state`, `sim.fork` and `sim.warmup()` on packed or sharded state;
  they keep the Sim's own cores and packing. Use them for setup and checkpoints, not every step.
- `ns.convergence_exit()`, `ns.balance_engines()`, `ns.dense_inertia()` and `ns.matrix_engine_hessian()`
  are dropped where they cannot act; `sim.last_run()["settings_ignored"]` says why.
  The Newton switches need the Newton solver without islands, and MuJoCo models solve with islands by
  default.

See [Speed and benchmarks](guide/speed.md).

## USD import

- Only the text form of USD (`.usda`) is read. `.usd`, `.usdc` and `.usdz` files raise
  `ns.errors.UnsupportedModelError`; export the stage as `.usda` first.
- A rigid stage holds Cube, Sphere and Cylinder bodies, fixed, revolute, prismatic and six-axis joints with
  their limits and force drives, collision groups that filter whole body pairs, and at most one physics scene.
  Meshes, physics materials, acceleration drives and collision groups that filter only part of a body pair
  are not read. The model uses the CG solver with islands disabled.
- `ns.Scene` does not read USD; use `ns.Sim` or `ns.usd.load`.
- The deformable readers other than `ns.usd.cable_materials` refuse composition, instancing, animation and
  transform operations. `tet_meshes`, `meshes` and `curves` return the stage's own units, and need
  `metersPerUnit` 1 when the stage gives it; a stage without it is read as authored by them and as
  centimetres by `ns.usd.compile`.
- The deformable readers return authored axes, so `upAxis` must be `"Z"`. They read the text of one layer:
  sublayers are not opened. `cloth_materials`, `cloth_layout(material=None)` and `cable_materials` do not skip
  prims of other kinds or accept layer metadata.
- `scene.add_deformable(tets=...)` refuses a node that no tetrahedron uses; `file=` sources drop such nodes.

See [USD import](guide/usd.md).
