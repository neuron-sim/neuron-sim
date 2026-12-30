# Changelog

All notable changes to neuron_sim are listed in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the major version is 0, a minor release may
change the public interface; a patch release contains fixes only. `docs/release-process.md` describes how a
release is made.

## [Unreleased]

### Added

- `prim_rsqrt.emit_rsqrt_rounded`: the correctly rounded float32 `1 / sqrt(x)`, the same bits on `"simulator"` and
  `"trainium"` (122 Vector and 2 GpSimd instructions). `emit_rsqrt(exact=True)` stays as it was: within an ulp of
  it, 13% of inputs an ulp off on trn2 and about a quarter on the simulator.

### Changed

- On `"simulator"` and `"trainium"` the fan sums of a cloth sheet whose tables stay in device memory (above about
  20 x 20 vertices) read only the table blocks the sheet's own layout reaches, worked out when the model is built.
  A batch whose state needs other blocks (faces, hinges or seams stored in another order, as a restored or set
  state of another layout can be) runs the full kernel again; `Sim.last_run()` marks that launch `repair=True`
  and each checked sums launch `missed`. The bits are unchanged. On a chip the 64 x 64 cloth step takes 626 ms
  (2,029 ms before), its sums kernel 236 ms (1,645 ms). On a chip (2026-12-30) the schedule's own tests, the
  cloth sheet and cloth step tests, the cloth-rigid seamless sheets and the 12 x 12 cloth-rigid sheet passed. Still
  pending on a chip (checked on the simulator only): the cloth-rigid step tests, the cloth-rigid sheets of 32 x 32
  and 64 x 64, and `test_cloth_with_weight_on_trainium`.
- On `"trainium"` a cloth with weight (the `cloth_mass_load` term, the default of `add_deformable`) builds its
  weight kernel once per mesh: it was built, and before content build keys compiled, again on every step (a
  weighted 11 x 11 sheet of 2 environments took 5.7 s a step on a chip, 32 x 32 44 s, 64 x 64 9.5 min).
- On `"trainium"` `sim.solver("cloth").read(name)` copies only the fields named from the device, not the whole
  cloth state; the weight term reads seven fields a step this way.
- The cloth weight term (`cloth_mass_load`) runs its kernel once a step for all environments whose sheet has the
  same faces, not once per environment; each environment gets the same bits as before.
- The cloth-rigid link (`attach=` on a cloth) on `"trainium"` is measured on a chip: sheets of 12 x 12, 32 x 32 and
  64 x 64 vertices with a seam and of 5 x 5, 21 x 21 and 63 x 63 without one step as on cpu
  (`docs/known-limits.md`).
- On `"trainium"` the batch camera skips, per 128-pixel tile, each batch of up to 8 curved geoms (spheres,
  capsules, ellipsoids, cylinders) when no ray of the tile passes within a geom's bounding sphere: a run-time
  branch around the batch's intersection and shading. The quick start's frame runs 48 Vector instructions per
  pixel when no branch is taken, from 61; images are unchanged.
- A step with a shadow map (`shadow_map` other than `"ray"`) runs faster on `"trainium"`, with the same images and
  fields on every device: the shadow step's receiver queries and shading go up to 16 tiles of pixels to a launch
  (were one; a step of two 64 x 48 images with three light slots made 199 launches, now 19), and the depth pass
  gives each band of map rows only the triangles that can cover it, in chunks of a quarter of them, and returns
  only the depths. On the chip, two environments: 45 ms a step with 256-texel maps (was 180 ms under the same
  load) and 94 ms with 1024-texel maps (was 258 ms; the first step compiles in 112 s, was 383 s).
- Point-light shadow maps and the fitted cascades (`cascade={'fit': 'stable'}` or `'union'`) run faster on
  `"trainium"`, with the same images and fields on every device: a band of a point light's cube face takes only the
  triangles in front of the face that can cover it (a triangle crossing the light's plane went to every band), the
  receiver queries of the host shadow step trace all tiles of pixels at once per light, and the cascade-fit kernels
  are built once. On the chip, two environments, 64 x 48: point light with 1024-texel maps 214 ms a step (was 516
  ms under the same load), stable fit 133 ms (was 396 ms), union fit 160 ms (was 420 ms).
- The raster bins only the primitives it draws as triangles or planes: the tessellation triangles of curved
  geoms (spheres, capsules, ellipsoids, cylinders), which the pixel stage intersects exactly, no longer take a
  tile's bucket slots. `raster_overflow` (`overflow_count`) and `RASTER_OVERFLOW` now count only those
  primitives, on every device and with `clip`; a scene of curved geoms alone never overflows. Images are
  unchanged. The quick start's frame runs 37 Vector instructions per pixel when no branch is taken, from 48, and
  takes 0.89 s per 8 environments at (320, 240) on a trn2 chip, from 2.35 s.
- `ns.GymBatch` takes `decimation=K` (default 1): one `step` writes the action once and makes `sim.step(K)`, so
  `ns.substeps(K)` can run the whole control interval as one device program; rewards, `elapsed_steps` and
  `max_episode_steps` count decisions. It takes `reset_policy=` (any `ns.reset` policy), used on explicit and
  automatic resets. `info` holds `bad_state` (reset and step) and `bad_ctrl` (step): the diverged rows and the rows
  whose controls the step set to zero (NaN, infinite or above 1e10 after clamping, MuJoCo's `mjWARN_BADCTRL`).
- On `"trainium"` `sim.query("inverse")` now answers a model with constraint rows (joint limits, contacts,
  equalities, friction loss; was refused with `NotImplementedError`) with the rows' reaction at the requested
  acceleration, as `"cpu"` and `"simulator"` do. The passes of the forward pass the rows come from (collision,
  contact material, constraint assembly and its row extensions, with the smooth passes; not the factorization,
  actuation or solver) run on the resident state into storage of the query's own, so no tensor of the Sim is
  written. The `inverse` kernel evaluates only the reaction (no solver cost, Gauss term or cone Hessian), frees
  its other inputs first and keeps 16 KiB of SBUF out of its product blocks: per partition at four environments
  per partition the 211-row `constraints` model takes 196,576 bytes (was 212,896 of 212,984), and instructions
  per launch about halve (`humanoid` 1,824 to 919). Bit for bit with the simulator on trainium code whose
  launches run in the NKI simulator; `tests/chip/rigid/test_inverse_constraint_rows.py` has not run on a chip yet.
- The cloth program of `"simulator"` and `"trainium"` runs fewer instructions per step for a large sheet, with the
  same bits: 0.13 million for 64 x 64 (was 0.65 million) and 1.6 million for 128 x 128 (was 3.1 million). The
  faces and history leaves read and sum the corners and hinge ends of a block as runs of rows (corner-major
  private nodes, one reshape back to storage order) instead of one copy or add a row; the gathers from tables in
  device memory share each block's row masks and element numbers across the tables they read with the same rows;
  and the layouts try larger element blocks first. Per leaf at 64 x 64: faces 193,667 to 34,053, history 187,627
  to 54,053, sums 265,327 to 38,907, nodes 1,201 to 601.
- The cloth restore kernel (`cloth_batch_state.restore`, simulator and trainium) now takes sheets of 64 x 64
  vertices and more (was: refused from 21 x 21, "bytes per partition"). A sheet whose restore does not fit one
  kernel runs as a sequence of leaf kernels (`cloth_batch_state._leaves`: identities, fan labels, ranks, keys, the
  assignment, then nodes, faces, hinges and seams), each reading the sheet's tables a block at a time from device
  memory. Bit for bit with the reference on the simulator for 24 x 24 and 64 x 64 and on the shuffled strip;
  `tests/chip/cloth/test_cloth_restore_sizes.py` has not run on a chip yet.
- On `"trainium"` `ns.cable.Options(transport="material")` now attaches (was refused: "not in the resident cable
  program"). The resident cable program reads the transported mass and momentum (`cable_transported`), and the host
  binds a frame before every step that follows a step, as on the simulator, so the transport runs there and
  `sim.step(n)` steps such a cable one step at a time. Bit for bit with the simulator over fifteen steps with grid
  changes, a reset and a restore, on trainium code whose launches run in the NKI simulator;
  `tests/chip/cable/test_cable_material_transport_trainium.py` has not run on a chip yet.
- On `"trainium"` the drive laws and inserts of the actuation drive chain and the PD laws other than
  `implicit_pd_ball` now attach (were refused because "the trainium step program does not include them"). They run
  on the host between the step's launches, after `transmission` and `velocity`: they read the resident batch,
  launch their operators' kernels on the NeuronCore and write back before `acceleration`. The transmission of a
  replaced force (`transmit` of `actuation`) now has a kernel on `"simulator"` and `"trainium"`; it was NumPy.
  Checked on trainium code whose launches run in the NKI simulator, bit for bit against the simulator over three
  steps; `tests/chip/actuation/test_on_trainium.py` has not run on a chip yet.
- The quick start (README, `docs/quickstart.md`) raises the hand 0.15 m above the ground with `world=False`;
  before, the ground plane cut through the fixed hand and every contact was the hand pressed into the ground.
- A `max_contact_points` numeric in a file added with `Scene.add_robot` is now used: the scene takes it over
  (the sum over the robots when every robot has one; a numeric of the scene's own wins). It was attached as
  `<name>/max_contact_points` and ignored. The shipped hand (`ns.asset("arm")`) now has 15 contact slots.
- On `"trainium"` the MPM host composition (`ns.mpm.Options` with a transfer, stress model, grid solve, gradient or
  force, velocity or particle term) now attaches (was: refused). It runs on the host between the resident segments,
  on the frame read from and written back to the device, and its stages launch their kernels on the core. Render on
  `"trainium"`: the lighting inserts, the texture lookups, `clip`, `samples` and the `environment_light` term now
  attach too (were refused); their pass runs on the host between the resident passes. Checked against
  the simulator (bit for bit) on the simulated trainium; the chip tests `tests/chip/mpm/test_host_advance_resident.py`
  and `tests/chip/render/test_host_passes_resident.py` have not run on a chip yet.
- Render shadow maps (`shadow_map` other than `"ray"`, with the cascade fits), `spotlight="shadow_map"` and the
  `projector_light` term now launch their kernels on `"simulator"` and `"trainium"` at any `shadow_size` (was: NumPy
  references on the simulator's host, refused on trainium, together with `clip` next to `shadows`). The depth pass
  renders bands of map rows per partition and the shading kernels fetch only the texels their pixels sample, so the
  default 256 map (262,144 bytes, over one 212,984-byte partition) and maps up to 2048 fit. Checked on the
  simulator and the simulated trainium; `tests/chip/render/test_shadow_maps_resident.py` has not run on a chip yet.
- A render table (`light_profiles`, `decals`, `texture_tables`) too large for one partition now raises
  `CapacityError` when the options are attached on `"simulator"` and `"trainium"`, with the bytes of the kernel
  build (was: at the first step).

- On `"trainium"` 19 of the 38 joined-link terms now attach (was: all refused, with a wrong reason: the topic handles do
  copy the joined state to and from the device); the other 19 are refused with what trainium lacks (cloth load or
  thermal fields, cable node temperatures, `pbd_fem_interface`'s host stage, `rigid_fem_cable_joint`'s state copy).
  Checked against cpu on the simulator; `tests/chip/coupling/test_joined_resident.py` has not run on a chip yet.

- On `"trainium"` `rigid_fem_cable_joint`, `rigid_cloth_cable_joint` and the seven rigid load terms now attach (were
  refused), so every joined-link term runs there. They take the bodies as the coming step starts from the
  kinematics, centre-of-mass and com_vel passes of the step (`launcher.kinematics`). On trainium those passes run
  on the device state with their outputs in scratch device memory (three launches per term and step, 11 to 17% of
  a humanoid or quadruped step's instructions). Before, the terms ran a whole forward pass on a copy of the state.
  On cpu and the simulator they now run those passes on a copy too. The values are bit-identical to the forward
  pass's on cpu, at a third to a quarter of its time. Checked on trainium code whose launches run in the NKI
  simulator, against cpu (the simulator for the cable terms) over several steps. The chip tests have not run yet.
- `sim.step(n)` advances a free cable (the cable topic) from its last commit on every device. Before, a step with
  no `sim.solver("cable").write()` before it repeated the bound frame on `"simulator"` while `"trainium"` went on
  from its last commit, and on trainium a term's one-step loads (`cable_buoyancy`, `Solver.load`) piled up from
  step to step. Now a step that no write preceded binds the next frame from the last commit first, as `write()`
  does (on the simulator always, so `sim.step(n)` runs a free cable one step at a time there; on trainium only when
  loads changed the frame). `scene.step`, `advance` and an explicit `write()` give what they gave. Checked on the
  simulator and on trainium code whose launches run in the NKI simulator; the chip test has not run yet.
- `scene.step(n)` and `entity.advance(n)` are now one `sim.step(n)` for a scene with a free cable too (`sim.step`
  binds the next frame itself), and `scene.build` no longer skips its warm-up step for such a scene (the default on
  trainium). Results are bit-identical to before on the simulator and on trainium code whose launches run in the NKI
  simulator (scene steps, advance, save and restore, fork, `examples/cable/cable_hang.py`, the gym adapters). After
  them no frame is bound yet, so `sim.solver("cable").write(...)` with new controls or a new grid now works (it
  raised `RuntimeError` "has not advanced"), and `read()` works. The chip test has not run yet.
- `step_cable.enable` (the lower-level cable route, `ns.ops.locate("step_cable", "host")`): `sim.step` now reaches
  its frame owner, so a step with no `cable.prepare()` before it goes on from the last commit on every device, as
  the public route does; before, the simulator repeated the bound frame and trainium went on.

- On `"trainium"` the sleep before terms (`Sleep(supports=...)`, `contacts`, `targets`, `gravity=True`: the terms
  `sleep_moving_frame`, `island_impulse_wake`, `sleep_support_loss`, `sleep_constraint_target`,
  `sleep_gravity_change`) now attach (were refused). They run on the host before the step through the solver
  handle, which reads and writes the resident batch, and launch their kernels on the device; the plain resident
  sleep advance carries their state. Checked on trainium code whose launches run in the NKI simulator, against cpu;
  `tests/chip/solver/test_sleep_terms_trainium.py` has not run on a chip yet.
- On `"trainium"` every PGS, TGS and NoSlip variant of `ns.solver.Options` (`pgs_contact`, `pgs_warmstart`,
  `pgs_solve`, `pgs_rows`, `clutches`, `motors`, `tgs_contact`, `tgs_friction`, `tgs_warmstart`, `distance_pairs`,
  `joint_loss`, `rotational_friction`, `tgs_exit`, `noslip`, `conveyor`), the `Sleep` decision, wake and joint
  hooks, `Sleep(source="noslip")` and the in-step sensor operators (`observation_noise`, `imu_noise_process`,
  `sensor_digitizer`, ...) now attach (were refused: the trainium step had no host stage). Their stage (the
  reference solve or sleep step with the variant's hooks, `sensor_terms`) runs on the host at its place in the step,
  on fields read from the resident batch and written back before the next launch; the hooks launch their kernels
  on the NeuronCore. Checked on trainium code whose launches run in the NKI simulator: each variant's simulator
  test passes with its Sim on trainium and gives the simulator's records bit for bit over its steps and two more;
  `tests/chip/solver/test_variants_trainium.py` and `tests/chip/sensors/test_sensor_terms_trainium.py` have not
  run on a chip yet.

- SPH, cloth, FEM and coupling glue no longer runs NumPy references on `"simulator"` and `"trainium"` where the
  operator has a kernel (audit: `docs/design/wiring-audit-sph-cloth-fem-coupling.md`, 110 call sites, 95 routed).
  Before, they ran the reference on the host on every device. They now run on the Sim's device: the NumPy reference
  on `"cpu"`, the kernel elsewhere.
  - SPH: every term, query and tool (46 operators, the `sph_fluid_step` frame included). `sph_thermal_buoyancy`
    gets its material table built from the per-particle values. `sph_topology_transfer` shifts the particle ids
    (numbered from 2**34) into the kernel's int32 range and back. The periodic forms of `sph_adaptive_support` and
    `sph_volume_sources` (`advance='periodic'`) pass the Config's box to their kernels: both operators take
    `box=(box_size, periodic)` (reference and kernel) and give the offsets minimum images.
  - Cloth: the terms and the step variants (40 operators). `cloth_seam_vent` is built per slot topology and
    launched with `ops.launch`. `membrane='tension_field'` runs the `cloth_orthotropic` kernel in its new
    tension-field mode (`tension_field=True`, the stress relaxed by the `cloth_tension_field` emitter).
  - FEM: the Green strain and StVK stress of `sim.query("fem_stress_recovery")`, and the `fem_linear_implicit`
    advance option (built for the rest mesh, launched with `ops.launch`).
  - Coupling: the fluid-only `sph_density` of the sph-pbd, sph-cloth and sph-cable links and joined SPH terms, and
    the `mpm_grid_to_particle` gather of the joined MPM terms.

  On the simulator each case builds or launches its kernel, never calls the reference, and agrees with it within 16
  float32 eps of 1 + |value| (`tests/<topic>/wiring/test_wiring_on_device.py`). The chip rerun files
  `tests/chip/<topic>/test_wiring_on_device.py` have not run yet.
- On `"trainium"` `add_deformable` now takes a cloth with weight (`Cloth.weight_devices` is every device; was cpu
  and simulator) and the materials `MpmLiquid`, `MpmPlastic` and `MpmSand` (their `devices`; were cpu and
  simulator). The refusals were older than the solvers: the cloth solver takes the `cloth_mass_load` term on trainium
  (the resident cloth program adds its force) and the MPM host advance runs their stress models there.
  `build_mpm` gives those three materials the one-environment-per-partition frame on trainium too, as on the
  simulator. `examples/cloth/hanging_cloth.py` runs on trainium, with a 5 x 5 vertex sheet: the trainium cloth
  program keeps an environment per SBUF partition, and a 6 x 6 sheet does not fit (with or without weight).
  Checked on trainium code whose launches run in the NKI simulator (`tests/api/deformables/test_trainium_materials.py`:
  MPM bit for bit with the simulator, cloth and MPM against cpu); `tests/chip/api/test_trainium_materials.py` has
  not run on a chip yet.
- The cloth program of `"simulator"` and `"trainium"` now fits a flat sheet of up to 18 x 18 vertices per
  environment (was 5 x 5; 6 x 6 raised `CapacityError`). The program read faces, hinges and seams through dense
  slot-match tables, rows x rows bytes in one SBUF partition (3.3 MB for 11 x 11); it now gathers them by slot
  number on the GpSimd engine and sums their forces back over the static material fans, evaluating them in blocks
  when a sheet needs it: 76 KB for 11 x 11, 208 KB for 18 x 18 (the partition holds 213 KB). A 19 x 19 sheet is
  refused at the build. `examples/cloth/hanging_cloth.py` runs its 0.5 m (11 x 11) sheet on every device. Checked
  on the simulator and simulated trainium, bit for bit with each other and against cpu within the existing bounds;
  `tests/chip/cloth/test_cloth_sheet_sizes.py` has not run on a chip yet.
- The cloth program of `"simulator"` and `"trainium"` now takes flat sheets of 64 x 64 vertices and more (was 18 x 18;
  19 x 19 raised `CapacityError`). A sheet too large for one SBUF partition leaves its node, face, hinge and sum
  tables in device memory and its leaves read them a block at a time; the weight term (`cloth_mass_load`) does the
  same. 32 x 32 and 64 x 64 are checked against cpu within the existing bounds on the simulator, and bit for bit
  on trainium code in the NKI simulator; 128 x 128 builds. The cloth restore kernel (`cloth_batch_state.restore`)
  now reads slots by number too and fits sheets of up to 20 x 20 (was: refused from 5 x 5). The cloth-rigid link
  on trainium takes sheets of 64 x 64 (was 8 x 8): its fused load leaf is now the cloth program's leaves, and its
  exchange and commit keep the sheet's tables in device memory. `tests/chip/cloth/test_cloth_sheet_sizes.py` and
  `tests/chip/coupling/test_cloth_rigid_sheet_sizes.py` have not run on a chip yet.
- On `"simulator"` a cloth with a term that adds force (a load term, the weight of `add_deformable`) and no step
  variant now runs its step in the kernels of the trainium cloth program (was: the step's NumPy reference on the
  host, only the term's operator in a kernel), so the simulator and trainium give the same bits. A step variant
  still runs the wired NumPy step on the host.
- `ns.usd.load` (`load_usd`) takes a stage without a moving degree of freedom on `"simulator"` and `"trainium"` (was:
  `UnsupportedModelError`, "the NKI step requires at least one moving degree of freedom"); the step runs without
  one.
  Checked against cpu on the simulator and on simulated trainium.
- `ns.terrain` `stepping_stones` (and `grid` and `generate` with it) does work in proportion to the samples of the
  tile, also with one stone per sample (was: a full-grid mask per stone, so a dense N x N tile cost N^4): 256 x 256
  at one stone per sample takes 8 ms instead of 2.7 s. The heights and the random draws are the same bits as before
  (3,315 seeds and parameter sets compared).
- The benchmark table (`tools/release_run/bench_table.py`) gives each row its peak rate and its best eligible rate
  (a run without `BAD_STATE` and without a non-finite environment), marks flagged runs `(flagged)` and runs without
  those diagnostics `(unknown)`, and states the check's environments and steps. `tools.bench.bench` records
  `nonfinite_envs` for every run, and `tools.bench.mujoco_baseline` takes `--hold-steps K` to hold each action for
  K steps as `--steps-per-call K` does on the engine; both draw the same time-major float32 actions for a seed.

### Fixed

- Divisions through `prim_recip.emit_div_rounded` (capsule-capsule contact, `joint_state_delta`, sensor clock tick
  times, PBD frame history, face orientation and compliance switch, `drive_dc_bus`, `drive_power_window`, cable
  remesh and batch-state transfer weights, cable viscoelastic `dt / relaxation_time`) now give
  float32 division's quotient bit for bit with NumPy on `"simulator"` and `"trainium"`, every sign, zero,
  subnormal, infinite and overflowing case included (a NaN's sign and payload aside); the residual correction it
  replaces was an ulp off for 12% of random quotients on trn2.
- On `"trainium"` a step with a host stage (an actuation drive chain or PD law, a sensor term, a PGS, TGS or NoSlip
  variant, a sleep hook) takes 11 to 46 ms after its first step on a trn2 chip (median per test file), was 1.6 to
  1.9 s (up to 37 s for TGS variants): the stage's operators build a new kernel function on every call, and the
  compiled program was keyed by that function object, so every step compiled and loaded the operator's program
  again. A kernel's build key (`Kernel.build_key`) now names its function by what the trace reads (code, globals,
  defaults, every closure value, the jit options), so a rebuilt kernel launches the program compiled for the first;
  the same holds for the resident segments and leaves and the standalone `ns.ops` launches (every operator that
  built per call, such as the PBD constraint operators, compiles once). A changed constant still compiles its own program; results are
  unchanged. The key carries its hash and equal functions share one key object, so a launch does not walk it (a
  bare content tuple, rehashed on every launch, cost the fused trn2 bench about 11% at G2).
- `ops.run("pbd_tet_shear", ..., device="trainium")` compiles its kernel once per model (reference, tets, axis pairs,
  iterations) instead of once per call: each call built a new kernel function, which the executor compiled
  again, so a 96-tetrahedron box stepped 50 times compiled its 23,000-instruction kernel 50 times.
- `pbd_compliance_switch` on `"trainium"` now divides with the float32 quotient: correctly rounded reciprocal,
  exact residual and one correction. The table reciprocal left the warm-start time ratio an ulp or two off, so
  the committed seed missed the step state's exact check (`ValueError: incorrect multiplier seed`).
- `transport="material"` cables on `"trainium"` compile the material transport program once per segment count
  instead of at every step (each call built a new kernel, and the device caches its programs by kernel).
- The cable step on `"trainium"` takes its quotients, reciprocals and reciprocal square roots from the exact
  engine instructions instead of the Scalar-engine table with Newton steps, which is 1 to 2 ulp off on the chip
  even for exact quotients: segment lengths and units (`cable_bending_geometry`, used by every cable kernel that
  normalizes), the bending inverse length, the remesh and batch-state transfer weights (correctly rounded,
  `emit_div_rounded`) and the viscoelastic `dt / relaxation_time`. The chip's cable trajectories stay closer to the
  simulator's; simulator results may change in the last bit.
- A free cable on `"trainium"` binds the rows of `Sim.reset` (only when its controls are no longer those of
  `Options`) and of a restore, `set_state`, fork or load with the current controls when that call runs, not in the
  next step: the resident step after a reset or a restore no longer reads the bound frame back from the device or
  writes it. Results are unchanged.
- On `"trainium"` the quick start's camera (`camera.render()` of the page's (320, 240) camera, 16 environments)
  stopped after 30 s with `NRT_TIMEOUT` (a 142 s launch, not a hang): the batch camera's launch drew all 128 rows
  of the batch, and every 128-pixel tile picked its flat primitive's normal with one masked copy per primitive
  (1,191 in the hand) and drew every flat primitive again for an overflow replay. The launch now draws only the
  Sim's environment rows (2 packs of 8 for 16 environments), looks the normal up with one-hot products on the
  Tensor engine, and runs the replay as a run-time branch taken only when one of the tile's frames overflowed:
  the frame takes 5.4 s on a trn2 chip (Vector instructions per pixel 349 to 137, about 75 when no tile
  overflows); images are unchanged. A batch whose launch would run longer than about 10 s is drawn by several
  launches of whole packs of 8 environments (the page's camera: one launch per 8), so 128 environments render.
- On `"trainium"` the cloth program and the cloth couplings compile again, with the same bits as the simulator:
  the cloth gather read its source as (rows, width), which neuronx-cc 2.29 refuses for more than 22 rows
  (`ISA validation failed: PoolBufferLoad`), and kernels embedded read-only constant tables, which the trn2 trace
  of NKI 0.8.1 refuses (`TypeError: shared_constant(): incompatible function arguments`); every kernel now embeds
  its constants as a writable copy.
- The streamed MPM step (`mpm_stream_rows`) did not compile for trn2: its block loops ran inside one
  `nl.no_reorder()` region, where neuronx-cc refuses a runtime loop. Each straight run between the loops and each
  block is now its own ordered region; the simulator results are the same bits.
- `pbd_face_orientation` on `"trainium"` divides with the float32 quotient the reference takes, so a face whose change
  reaches exactly minus its multiplier is released to a multiplier of exactly zero; the chip's approximate quotient
  left it at an ulp of the old multiplier (1.49e-8 for 0.125).
- PBD frame mode (`Plan(mode='frame')`, also the distance stage of the PBD-rigid coupling) on `"trainium"` now
  divides with the float32 quotient (correctly rounded reciprocal plus one residual correction) and takes the
  GpSimd inverse square root, as the reference and the simulator do. The table reciprocal was 1 to 2 ulp off. Where
  a warm-start seed nearly collapses a free rigid row before the sweeps take its direction, that put the chip 2.2
  single-value bounds from the float32 reference.
- On `"trainium"` a step with a shadow map (`shadow_map` other than `"ray"`), and the host render passes that
  raster a frame (lighting inserts, texture lookups, `samples`, the `environment_light` term), failed at their first
  step with `ValueError: zip() argument 2 is shorter than argument 1`: the raster kernel they launch from the host
  takes 11 inputs and names 7. A kernel launched on its own on the device now takes its inputs in order, as on the
  simulator; `input_names` that miss or add inputs are refused with both lists.
- `sensors.Options(sensor_clock_randomization=...)`: the tick times (`sensor_clock_last_local`,
  `sensor_clock_last_sim`) on `"simulator"` and `"trainium"` are now bit for bit the reference's. The kernel
  divided with a reciprocal product (on Trainium2 the 1 to 2 ulp table reciprocal), and `last_sim`'s subtraction
  from the step's end doubles an ulp: on chip day r2 the simulator read 0.00049810146 where the chip and the
  reference read 0.00049810135. It now divides correctly rounded (exact residuals and a midpoint test), the same on
  every device.
- A calibrated camera (MJCF `sensorsize` with `focalpixel="120 60"`, for example) was drawn with one pixel pitch
  from its vertical field of view, so a `camprojection` keypoint, which uses both focal lengths as MuJoCo does,
  landed on background (a sphere's centre projected to column 94, drawn at columns 76 to 81). The raster camera
  (`camera.render()`, the batch camera, the lit frame) now draws each camera with its two focal lengths and, as
  MuJoCo's renderer, its principal point, on cpu, simulator and trainium; for a `fovy` camera the images and the
  kernel instruction counts are unchanged. The queries that use the raster's cameras (`depth_point_view`,
  `marker_camera_view`, `rolling_camera_projection`, `rolling_shutter_view`, `render_pick`,
  `render_lens_distortion`, `camera_distortion`, `temporal_resolve`, `external_camera_packet`,
  `render_visibility`, `render_instance_lod`, `render_occlusion_hierarchy`, `render_basis_exchange`) take the same
  calibration, and the shadow cascades enclose the calibrated frustum. Checked on cpu, the simulator and simulated
  trainium; `tests/chip/render/test_raster_calibrated_camera.py` and `test_calibrated_camera_trainium.py` have
  not run on a chip yet.
- The path tracer (`camera.render(mode="pathtrace")`, `sim.query("pathtrace")`, its rays from `camera_lens`, the
  temporal reprojection) and `screen_occlusion` now draw a calibrated camera (`sensorsize`) with its two focal
  lengths and principal point, as the raster does, on cpu, simulator and trainium; they drew by `fovy` alone and
  refused a camera with two focal lengths or an off-centre principal point (`UnsupportedModelError`). With
  `focalpixel="120 60"` the path-traced sphere's middle is the raster's and the projected centre lies in it; for a
  `fovy` camera the images and the kernel instruction counts are unchanged. Checked on cpu, the simulator and
  simulated trainium; `tests/chip/render/test_camera_lens_calibrated.py`, `test_screen_occlusion.py`,
  `test_raster_calibrated_camera.py` and `test_calibrated_camera_trainium.py` have not run on a chip yet.
- `camera.stop_recording` dropped the captured frames before writing them, so a wrong `fps` (or any failed write)
  lost the recording and the corrected retry raised "not recording". The camera now keeps its frames, and stays
  recording, until a writer has written them all.
- `ns.VideoWriter` (and so `camera.stop_recording`) wrote into a PNG folder that already held numbered frames, so a
  shorter second recording left the first one's trailing frames behind it, a mixed sequence. A folder (`path`, or
  `<stem>_frames` when a video falls back to PNG frames) that holds `frame_<digits>.png` files is now refused with
  `CameraError` naming it, before anything is written.
- `ns.GymBatch`: a diverged row (the engine's `BAD_STATE`) returned NaN observations and rewards on every step and
  never restarted unless a callback caught it. It is now terminated with reward 0.0 and, with `autoreset=True`,
  restarted; the other rows step bit for bit as before. `reset_noise` started limited joints outside their range
  (473 of 1,000 rows for a start on a limit); its interval is now cut to the range, as `ns.reset.JointUniform`
  does. An autoreset started from `qpos0` even after `reset(keyframe=k)`; it now starts from the row's keyframe.
- A free cable environment reset with `Sim.reset(env_ids)` stepped with other controls on each device: the simulator
  used the attach-time controls for its first step after the reset and the Sim's current ones after that, trainium
  the attach-time ones until the next `write` (positions 0.18 apart after two steps). Now, as after a restore, a
  reset row steps with the Sim's current cable controls from its first step on every device (the same row of a
  fresh Sim attached with those controls); `step_cable.enable` owners hear the reset too. Bit for bit between the
  simulator and trainium code whose launches run in the NKI simulator, six reset patterns, both transports;
  `tests/chip/cable/test_solver_reset_controls.py` has not run on a chip yet.
- `drive_dc_link` on `"simulator"` and `"trainium"` now refuses what its NumPy reference refuses (a NaN, Inf or
  negative current on a connected channel, a link voltage outside `[0, voltage_limit]`), so the chain keeps an
  environment with a non-finite state to itself as on cpu: it keeps its state and gets the standard actuation.
  Before, the kernel gave that link a full charge (sag 0) and the drive a NaN force, and stepped a sag out of range
  that cpu refuses. The kernel never mixed environments; the attach-time NaN `torque_constant` that changed every
  environment's sag is a constant of every environment. Trainium checked on code whose launches run in the NKI
  simulator; `tests/chip/actuation/test_drive_dc_link_environments.py` has not run on a chip yet.
- On `"trainium"` the cloth-rigid link (`attach=` on a cloth) refused every sheet without seams, which is every
  sheet `add_deformable` makes ("expected positive face, seam, body and attachment capacities"). The exchange
  kernel now has a variant without the seam ports, and the trainium program wires it. Trainium now computes the
  coupling force on the rigid bodies (`qfrc_coupling`) with the same merge and projection kernels as the
  simulator, which also removes a difference of about one float32 ulp between them on free bodies. The simulator
  now runs a sheet without seams through the same seamless exchange kernel. A 5 x 5 sheet over six steps and a
  21 x 21 sheet: simulator and trainium code (launches in the NKI simulator) bit for bit, both within the bounds
  of cpu; `tests/chip/coupling/test_cloth_rigid_seamless.py` has not run on a chip yet.
- A diverged environment under the actuation drive chain or a PD law now gets the same result on every device. One
  rule in the chain (`chain.per_environment`), on cpu, `"simulator"` and `"trainium"` alike: an environment with a
  NaN or an infinity in a field the chain or law reads, or whose member outputs or state come out non-finite, keeps
  its member state and gets the standard actuation (under a PD law: the forces of ordinary actuation), and no
  member's reference or kernel sees the value. Before, cpu did that only when a member's NumPy reference refused
  the batch, and on the simulator and trainium 35 members (`drive_slew`, `pd_rotation_slew`, ...; listed in
  `docs/design/wiring-audit-actuation.md`) gave that environment their kernel's output; `implicit_pd_ball`'s
  resident kernel makes the same check in each row (60 vector instructions and 3 DMAs more per launch on a one-ball
  model). This changes cpu too: a member whose reference took the NaN (a clip, a comparison) no longer computes that
  environment, and an infinity written into a member input refuses its environment unless the member declares that
  field (`INFINITE`). The other environments are unchanged, bit for bit. `pd_async_measurement` declares its held packet times,
  -inf before the first packet, as allowed infinities. `drive_dc_link`'s own refusal of non-finite currents is now
  the chain's. Checked on the simulator and on trainium code whose launches run in the NKI simulator;
  `tests/chip/actuation/test_bad_environment.py` has not run on a chip yet.
- Without the NKI toolchain, attaching render Options with a table (`light_profiles`, `decals`, `texture_tables`)
  to a `"simulator"` Sim raised a bare `ModuleNotFoundError` from the attach-time capacity check. The options now
  attach, as every other selection does without the toolchain, and the first step raises `ns.ops.ToolchainMissing`
  with the install command.
- On `"simulator"` a step whose declared implementation builds a plan of kernels (`conv.LocalPlan`) stopped at the
  first `sim.step()` with "kernel binding mismatch": the cloth-rigid link with `variant='cloth_wet_anchor'`, the
  cable-rigid link with `slider` and every PBD `advance=` variant. The launcher now runs the plan and its kernels on
  the simulator; each agrees with cpu within 16 float32 eps of 1 + |value| (simulator only; the chip rerun files
  have not run).
- 16 actuation inserts, drive laws and PD laws (`actuator_bus_network`, `drive_mutual_inductance`,
  `pd_voltage_envelope`, ...) now refuse out-of-range constants (a negative resistance, unordered force limits, a
  non-boolean mask) with `ns.errors.OptionsError` at attach on every device. Before, only the cpu reference refused
  them at the first step, and the simulator kernels ran with them.
- On `"simulator"` the actuation drive chain (`Options(drive=...)`, `Options(inserts=...)`) and the PD laws
  (`Options(pd_law=...)`) ran their operators' NumPy references on the host. Each of the 116 operators now runs its
  kernel there: `ops.run` on the Sim's device, or for the 21 port-only operators a kernel the wiring builds and
  launches; the chain's standard `actuation` runs its segment kernel. Checked against cpu per operator
  (`tests/actuation/wiring/test_on_simulator_*.py`, table in `docs/design/wiring-audit-actuation.md`); chip rerun files
  written, not yet run on a chip. The transmission of a replaced force is still NumPy.

- MPM host composition (`ns.mpm.Options` with a transfer, stress model, grid solve, gradient or force, velocity or
  particle term) on `"simulator"`: 20 stages whose operators have no array-level entry (the stress models
  `mpm_phase_stress`, `mpm_yield_fluid`, `mpm_fluid_stress`, `mpm_deviatoric_plasticity`, `mpm_frictional_yield`
  with its `mpm_stress_scatter`; the terms `mpm_volume_plastic`, `mpm_spatial_load`, `mpm_surface_traction`,
  `mpm_interface_dissipation`, `mpm_viscous_stress`, `mpm_porous_region`; the grid solves `mpm_multimaterial` and
  `mpm_phase_exchange`; `mpm_gradient_fit`; the transfers `mpm_flip_transfer`, `mpm_adaptive_transfer`,
  `mpm_moving_grid`, `mpm_moving_domain` and the advection of `mpm_grid_recenter` and `mpm_active_grid`) and the
  default sub-stages the selection keeps (stress, grid update, boundary, gather, advection, F update) ran their
  NumPy references. They now build their kernels for the step's sizes and launch them on the Sim's device. The
  state after a step matches cpu within 64 float32 ulps of each field's largest magnitude (it was the cpu state bit
  for bit). The trilinear deposit and the per-phase deposits stay host code (`mpm_particle_grid` has no kernel).
  Simulator only; the chip files rerun the cases, not yet run on a chip.
- MPM after terms `mpm_phase_enthalpy`, `mpm_moving_heat`, `mpm_volume_projection`, `mpm_inlet_spawn`,
  `mpm_thermal_inlet`, `mpm_open_port` and `mpm_recirculation`, the queries `mpm_grid_transfer`,
  `mpm_angular_ledger` and `mpm_boundary_reactions`, and the tools `mpm_affine_resample`, `mpm_cell_resample`,
  `mpm_material_coarsen`, `mpm_joint_resample`, `mpm_particle_refine`, `mpm_frame_remesh`, `mpm_fiber_remesh`,
  `mpm_history_remap` and `mpm_thermal_remesh` ran their NumPy references on every device. They now launch the
  operator's kernel on the Sim's device (`"simulator"`, `"trainium"`); results match cpu within the kernel tests'
  bounds. Checked on the simulator; not yet run on a chip.
- Render on `"simulator"`: the lighting inserts (`layers`, `decals`, `light_profiles`, `two_sided`), the texture
  lookups other than `"mip"`, `clip`, `samples`, the cascade fits `"stable"` and `"union"` and the
  `environment_light` term (through `environment_lighting`) ran their NumPy references inside the passes composed on
  the host. They now launch their kernels on the simulator, per-pixel kernels on tiles of pixels (untiled, a
  frame overflowed on-chip memory). The shadow maps, `spotlight="shadow_map"` and `projector_light` stay host
  references (their kernels hold a whole map per partition; `docs/known-limits.md`). Simulator only.
- A free cable restored with `Sim.restore`, `set_state`, `fork` or `ns.load` into a Sim whose cable controls
  differ from the saved ones stepped first with this Sim's controls on `"simulator"` and with the saved ones on
  `"trainium"`, for a state saved after a step. Now the first step binds the restored rows with this Sim's
  controls on every device, whatever point the state was saved at (a state saved between a `write` and the next
  step, or before the first step, also took the saved controls before). A fork of a file saved after a step, made
  while the Sim waited for its step, repeated the bound frame on the simulator; it now goes on. Checked on the
  simulator and on trainium code whose launches run in the NKI simulator; the chip test has not run yet.
- On `"simulator"` and `"trainium"`, `camera.render()` (the batch camera) raised `ValueError` for a side above
  256 pixels, the default `(320, 240)` included. The limit had no cause in the kernel, which draws 8 x 16 pixel
  tiles in a device loop; it is gone, and images of any size match the cpu device within the raster tolerances.
- The `mpm_heat_transfer` after term of `ns.mpm.Options(terms=...)` ran the operator's NumPy reference on the host
  on every device. It now runs on the Sim's device, as the `sph_mpm_heat_exchange` coupling already does: on
  `"simulator"` one build of the operator's kernel per step and no reference call
  (`test_mpm_heat_transfer_after_term_on_simulator`, which also compares the temperature with the reference on the
  same stencil within 16 float32 eps of 1 + |value|). The chip file reruns that test on a NeuronCore; not yet run
  on a chip.
- The `mpm_directional_heat` after term of `ns.mpm.Options(terms=...)` ran the NumPy references of
  `mpm_directional_heat` and of `mpm_heat_transfer` (its nodal temperature) on the host on every device. Both now
  run on the Sim's device: on `"simulator"` one build of each kernel per step and no reference call
  (`test_mpm_directional_heat_after_term_on_simulator`, temperature within 16 float32 eps of 1 + |value| of the
  references on the same stencil). The chip file reruns that test on a NeuronCore; not yet run on a chip.
- The MPM step kernels (`mpm_step_entry` with and without fibres, `mpm_wide_step`, `mpm_stream_step`,
  `mpm_elastic_step`, through `mpm_grid_update` and `mpm_grid_boundary`), the transfers `mpm_quadratic_transfer`,
  `mpm_domain_transfer` and `mpm_convected_domain`, and `mpm_porosity_evolution`, `mpm_porous_region`,
  `mpm_multimaterial`, `mpm_interface_dissipation`, `mpm_phase_exchange` and `mpm_velocity_constraints` on
  `"simulator"` and `"trainium"`: a grid node (or phase, or heat capacity) with a subnormal mass got an infinite or
  NaN velocity (or temperature change), because the kernel multiplies by a reciprocal that overflows, while the
  reference divided. A node of mass at or below the smallest normal float32 (2**-126) is now empty on every device,
  the reference included: velocity 0 (`mpm_grid_update.static.held`). Its weight on any particle heavier than
  2**-57 kg is below 2**-69, so nothing else moves by more than rounding; the default mass floor already kept such
  nodes from taking force. No instruction is added to the step kernels (the comparison reads the threshold instead
  of 0); `mpm_multimaterial` takes two more. The reference of `mpm_porosity_evolution` also returned an undivided
  sum for an empty bulk node instead of 0. Tested on cpu and the simulator; the chip files rerun the cases, not yet
  run on a chip.
- The same subnormal overflow, on `"simulator"` and `"trainium"`, in 33 more operators that invert a node quantity:
  the grid mass of `mpm_grid_transfer`, `mpm_affine_transfer`, `mpm_grid_recenter`, `mpm_moving_grid`,
  `mpm_moving_domain`, `mpm_active_grid`, `mpm_boundary_reactions` and of the couplings `mpm_cloth_exchange`,
  `mpm_cloth_body`, `mpm_cable_exchange`, `mpm_cable_body`, `sph_mpm_body`, `sph_mpm_drag`, `mpm_pbd_exchange`,
  `mpm_fem_coupling` (and the reference of `mpm_rigid_coupling`); the node heat capacity of `mpm_heat_transfer`,
  `mpm_directional_heat`, `mpm_phase_enthalpy`, `mpm_thermal_boundary`, `mpm_plastic_heat`,
  `mpm_contact_heat_network`, `mpm_radiative_boundary`, `mpm_gap_conductance`, `mpm_combined_heat_boundary`,
  `mpm_fem_heat_exchange`, `mpm_pbd_heat`, `mpm_cable_heat`, `mpm_cloth_heat` and `mpm_rigid_heat`; the phase mass
  and species stock of `mpm_species_transport` and `mpm_species_partition`; the slot weights of `mpm_gradient_fit`.
  Each got an infinite or NaN velocity, temperature or impulse at a node of subnormal mass or capacity (several
  references did too). They now apply `mpm_grid_update.static.held` on every device. No instruction is added except
  one in `mpm_gradient_fit` (`mpm_moving_domain` takes one fewer). Tested on cpu and the simulator, each case
  failing on the previous code; the chip files rerun the cases, not yet run on a chip.
- MPM operators of `ns.mpm.Options` ran their NumPy reference on the host on `"simulator"` (and, for after
  terms, on `"trainium"`) although they have a kernel. They now launch it on the Sim's device: the
  `mpm_affine_transfer` deposit and fit (one build per grid geometry), 21 more host-advance stages whose operator
  has an array-level entry (`mpm_active_grid`, `mpm_aniso_expansion`, `mpm_convected_domain`,
  `mpm_cyclic_material`, `mpm_damage`, `mpm_domain_transfer`, `mpm_gas_energy`, `mpm_grid_recenter`,
  `mpm_mixed_boundary`, `mpm_particle_domain`, `mpm_periodic_transfer`, `mpm_plastic_heat`,
  `mpm_porosity_evolution`, `mpm_pressure_work`, `mpm_return_energy_limit`, `mpm_solutal_strain`,
  `mpm_thermo_relaxation`, `mpm_thermo_visco`, `mpm_thermoelastic`, `mpm_velocity_constraints`,
  `mpm_viscoelastic_history`) and 10 after terms (`mpm_gap_conductance`, `mpm_contact_heat_network`,
  `mpm_radiative_boundary`, `mpm_combined_heat_boundary`, `mpm_convective_heat`, `mpm_source_boundary_path`,
  `mpm_thermal_subcycle`, `mpm_thermal_boundary`, `mpm_species_transport`, `mpm_species_partition`). Simulator
  tests check that each builds its kernel and never calls the reference. Operators with only a port-level kernel
  (the other transfers, `mpm_gradient_fit`, the stress and phase operators that launch through ports) still run
  their reference. The chip files rerun the tests, not yet run on a chip.
- A particle heat capacity at or below the smallest normal float32 gave an infinite or NaN temperature on
  `"simulator"` and `"trainium"` in `mpm_phase_enthalpy`, `mpm_combined_heat_boundary`, `mpm_convective_heat`,
  `mpm_thermal_subcycle`, `mpm_moving_heat`, `mpm_phase_stress` and `sph_enthalpy_phase` (the shared phase
  helpers took its reciprocal; the mass alone was checked). Such a capacity now has no reciprocal on every device:
  temperature 0 off the melting interval, the interval's temperature on it; a melting span at or below that
  number is 0. Two to seven more Vector instructions per kernel.
- `mpm_adaptive_transfer` on `"simulator"` and `"trainium"`: a particle whose only positive weight is subnormal got
  a NaN FLIP change (the reciprocal of its weight total overflows) while the reference stayed finite. A weight total
  at or below the smallest normal number is now no support on every device: no change. Two Vector instructions
  fewer.
- `sph_mpm_drag` on `"simulator"` and `"trainium"`: the reciprocal of a subnormal particle mass overflowed. Such a
  particle now takes no part on every device. One Vector instruction fewer.
- `mpm_directional_heat` lost energy where a conducting particle reached a node of subnormal capacity: that node
  keeps its temperature, but its conduction change was dropped. The node is now left out of the particle's
  conduction stencil, with the weights and gradients renormalised over the other nodes, on every device; the
  conduction of each particle and of the nodes sums to zero again. 27 Vector and 3 Scalar instructions more.
- `mpm_gradient_fit` decided the rank of the fit by an absolute floor in m**2, so it depended on the length unit,
  and near the floor gradual underflow decided it differently on the simulator and in the reference (weights
  2**-106 next to the anchor on 2**-12 m cells: rank 0 or 1). The fit is now made in units of the stencil's
  reach, and a fit whose rank cutoff squared is at or below the smallest normal number has no gradient support
  (rank 0) on every device. 37 Vector and 6 Scalar instructions more (2%).
- `mpm_mixed_boundary` and `mpm_periodic_transfer` on `"simulator"` and `"trainium"`: a grid node with a subnormal
  mass (a stencil that just reaches the node, light particles; 1.25e-43 kg in the clipped mixed-boundary case at
  spacing 0.1) got an infinite velocity, because the kernel multiplies the momentum by a reciprocal of the mass
  that overflows, and the particle velocities and affines sampled from it were infinite too (75 values in each
  new test case), while the reference divided. A node whose mass is at most eps**3 (2**-69) of the lightest
  scattering particle of its environment, or below the smallest normal float32, is now empty on every device:
  velocity 0 (`mpm_grid_update.static.node_floor`). Its weight on any particle is below 2**-69, so nothing else
  moves by more than rounding. Tested on cpu and the simulator at spacings 2**-4 to 2**-13, 0.1,
  0.01 and 0.001.
- `mpm_mixed_boundary` and `mpm_periodic_transfer`: the reference formed the stencil coordinate as the quotient
  `local / spacing`, the kernel as the product with the reciprocal of the spacing rounded to float32. They are an
  ulp apart, and a particle at a half node (local x 0.65, spacing 0.1: 6.5 or 6.4999995) got a stencil a node
  apart on the simulator. The reference now forms the kernel's product. Found by the new seam-fold cases: on a
  mixed boundary (one axis periodic, walls on the others) particles that start on the seam, cross it or whose
  path ends on it while standing at a wall land in [origin, origin + period) on every device, with the stencil of
  the lower face on the upper one and the bounded coordinates unchanged (`test_seam_fold` of both units, cpu and
  simulator; not yet run on a chip).
- On `"trainium"` 17 of those 19 now attach too, 36 of 38 in all: the resident cloth program takes `cloth_applied_force`
  and the resident batch carries the optional cloth fields (so the cloth load, thermal, chamber and seam terms that
  write only those attach there), the resident cable batch carries `cable_node_temperature` (`cable_heat`,
  `cable_convection`, `cable_radiation`, `cable_dissipation_heat`, `cable_bending_heat`), each only when a term needs
  it, and `pbd_fem_interface`'s start stage has a kernel (it also runs on the simulator). `rigid_fem_cable_joint` and
  `rigid_cloth_cable_joint` stay refused: they need the bodies at the start of the coming step, and the poses a
  trainium step leaves in the batch are one step behind. The resident cloth program is checked against the host
  step on the simulator; the chip tests have not run yet.
- PBD modes `mixed` (`PbdCloth`) and `distance` (`PbdElastic(mode="distance")`) scale each row of a synchronous
  group by one over the largest number of the group's rows at any of its movable nodes, multiplier and motion
  alike, instead of summing the corrections. The sum over-shot at every node with more
  than one row: the default `PbdCloth` sheet went NaN within ten steps and a distance-mode bar flew apart in
  one, on every device, and the simulator and chip runs parted from the reference by hundreds of float32
  bounds within a few steps. The tests ran four- and five-node scenes, too small for the over-shoot to diverge.
- On the simulator and trainium, a model whose contact slots' constraint rows do not fit one NeuronCore
  partition, and that has no `max_contact_points` numeric, gets an automatic cap (the most slots that fit; the
  deepest contacts are kept and `CONTACT_OVERFLOW` is set past it) instead of a `CapacityError` at build.
- The 32 PBD operators that project their rows in synchronous rounds scale each row's change by one over the
  largest number of rows with a response at any of its nodes (binding or not), for its multiplier, reaction, load
  and motion alike, instead of summing the corrections; compliant rows settle at their compliance (a per-node mean
  with full multipliers, tried first, left a compliant chain up to 1.5 times too stretched). Area, volume, angle, dihedral, hinge, shear, strain, tet, fiber,
  weave, region, frame, layer and anchor terms, `pbd_mixed_step`, `pbd_multirate`, `pbd_cloth_anchor` and
  `pbd_fem_interface`. With stiff rows on a 10 x 10 sheet or a small tet box every one but `pbd_face_orientation`
  diverged within 1 to 125 steps (most within 5); all stay finite over 200 steps now. `pbd_strain_limit`'s
  `correction` output is the move it applied. `tests/pbd/core/test_pbd_term_trajectory.py` follows twelve of them
  (now with `pbd_dihedral`) over 50 steps of a sheet or box on the simulator; its chip twin has not run on a chip
  yet. A one-sided row (a fiber tension, a weave band) now releases over several rounds, halving toward zero.
- PBD `Plan(mode="batch")`, `mode="frame"` with `warm_start=True`, `pbd_cloth_anchor` and `pbd_fem_interface` seed
  each row with half its last multiplier times its synchronous-round fraction, not all of it: the full seed made
  the step grow every mode the rounds left more than half unconverged, and a 10 x 10 cloth or 5 x 5 x 5 box with
  stiff rows diverged after about 100 steps, in float64 too. They stay bounded over 300 steps now; the known
  limit is gone.
- `pbd_principal_limits` builds meshes of any size on the simulator and trainium: past about 26 tetrahedra a call
  is solved in chunks of 16, 8, 4, 2 or 1 tetrahedra (a 200-tetrahedron mesh builds and matches the reference).
- `pbd_mass_ports` as a PBD term called the NumPy reference on `"simulator"` and `"trainium"`: its host setup
  built `pbd_batch_state`'s `Binding` from the reference module. `Binding` and `BatchState` moved to the
  operator's static module (still importable from the reference), and a simulator-only test runs the term through
  a `Sim`.
- With a bind after every step (`scene.step`, `advance`) the trainium cable gives the simulator's commit over 20
  steps, checked on trainium code whose launches run in the NKI simulator; the chip test has not run yet.
- The cable docs said `sim.step(n)` without a frame bind repeats the same frame. That holds on `"simulator"`; on
  `"trainium"` the cable goes on from its last commit, as a bind with no change would. With a bind after every
  step (`scene.step`, `advance`) the trainium cable gives the simulator's commit over 20 steps, checked on trainium
  code whose launches run in the NKI simulator; the chip test has not run yet.
- The solver, sensor and rigid-load glue ran the NumPy reference of its operator on every device: 55 solver operators
  (the hooks of the PGS, TGS, NoSlip and sleep variants of `ns.solver.Options`, its terms and tools), the
  nine in-step sensor operators of `ns.sensors.Options` (noise, drift, calibration, ...), five sensor queries
  (`actuator_work_view`, `drive_tracking_view`, `group_observation_stats`, `joint_load_envelope`,
  `support_phase_view`) and the rigid load terms `disturbance_event` and `impulse_envelope`. On `"simulator"` they
  now run the operator's kernel (`ops.run` on the Sim's device, or `ops.build` and `ops.launch` on its ports) and
  never its reference; the host solve the hooks run in is unchanged. Checked against cpu on the simulator; the
  chip tests have not run yet. `docs/design/wiring-audit-solver-sensors.md` lists every call site.
- `Options(method="tgs", joint_loss=True)` and `distance_pairs=...` ran the NumPy references of `tgs_joint_loss` and
  `tgs_distance_range` on every device: their kernels started each call's accumulator at zero, while the insert
  starts it from the impulses of the substep's earlier sweeps, so the friction clamp and the range bound would have
  differed. Both kernels take an `accumulated` input now (one more DMA and one masked copy per build) and the
  inserts launch them on the Sim's device. Checked against cpu on the simulator; the chip tests have not run yet.
- `ns.ops.run("tgs_stick", ..., device="simulator")` raised `AttributeError` (no `dtype`): the kernel's `bind`
  returned a plain namespace that `Kernel.simulate` cannot fill. It returns the kernel's batch now, and the call
  gives every output port as `[env, step, slot, ...]`; the solver's stick wiring calls `ops.run` instead of building
  and launching by hand. The `prepared` adapter refuses such a `bind` with a `TypeError` naming it.
- `Options(observation_decimator=...)` with a `period` above 2**31 - 1 frames was refused with `ValueError` at the
  first step on `"simulator"` and wrapped its int32 phase on `"cpu"`. Every device now refuses it when the options
  attach (`OptionsError`): the phase is int32 state on every device.
- The PBD glue of ten terms and advance variants (`pbd_hinge_plastic`, `pbd_travelling_mass`, `pbd_edge_refine`,
  `pbd_zip_front`, `pbd_edge_flip`, `pbd_release_energy`, `pbd_compliance_switch`, `pbd_axial_creep`,
  `pbd_mass_transfer`, `pbd_chain_collapse`) and of `pbd_multirate` built the operators' input records with
  `ops.reference(name, record)` on every device, so the device path read the NumPy reference role. The records
  (`HingeHistory`, `LoadHistory`, `Chain`, `Refinement`, `EdgeHistory`, `ZipHistory`, `FrameHistory`,
  `AxialCreepHistory`, `TransferHistory`, `ChainState`, `RateGroup`) and the switch policies of
  `pbd_compliance_switch` moved to each operator's static role (re-exported by its reference). The directors of
  `sim.query("cable_bend_twist")` on a cable without `cable_material` ran `cable_frame_transport`'s reference on
  every device; they now run on the Sim's device. Checked on the simulator (`tests/pbd/wiring/test_wiring_on_device.py`,
  `tests/cable/wiring/test_wiring_on_device.py`); the chip rerun files have not run.
  `docs/design/wiring-audit-pbd-cable.md` lists every call site.
- `GymStep.step` after a restore (`sim.restore`, `sim.set_state`, `sim.fork`, `ns.load` or an episode checkpoint)
  stepped a free cable with the batch controls of the saved state on `"simulator"`: the bind the step makes first
  landed on the live Sim, not on the copy that stepped. The binds now happen on the live Sim before the copy, so
  `GymStep.step` steps as `sim.step` does, bit for bit, on the simulator and (launches in the NKI simulator) on
  trainium; `tests/chip/envs/test_gym_step_restore_bind.py` has not run on a chip yet. A refused action is now
  refused before those binds, with the message of `sim.write`, on every device.
- The `environment_light` mip chain (`levels`) and the `weight_texture` of `ns.render.Options(layers=...)` are
  checked against on-chip memory when the options are attached (the mip chain also in `sim.configure`), on
  `"simulator"` and `"trainium"`, with `CapacityError` naming the option and the bytes the kernel build needs, as
  the other render tables are. Before, they were found too big at the first step. Checked on the simulator and the
  simulated trainium; `tests/chip/render/test_table_capacity.py` has not run on a chip yet.
- `ns.cable.Options(transport="material")` refuses a feed value (`density`, `velocity`, `marker`, `scalar` of
  `parameters["cable_material_transport"]`) that does not broadcast to one per end when the options are attached.
  Before, it attached and the bind before the second step raised numpy's broadcast error.
- 80 more actuation inserts, drive laws and PD laws check their constants at attach (shapes, ranges, ordered limits,
  integer and boolean masks) and refuse a bad one with `ns.errors.OptionsError` naming the member and the constant,
  on every device. Before, the cpu reference and the simulator or trainium kernel refused them at the first step,
  each with its own message (or only the reference did). `docs/design/wiring-audit-actuation.md` lists the few
  rules that stay at the step.
- Seven PD laws (`pd_stopping_envelope`, `pd_sync_graph`, `pd_task_subspace`, `pose_implicit_pd`,
  `pd_trajectory_clock`, `pd_bimanual`, `pd_coupled_antiwindup`) now refuse a force limit, weight, offset, endpoint
  mask or back-calculation rate of the wrong shape at attach, on every device, with the `OptionsError` of the other
  members ("constant force_min must be a scalar or broadcast to (2,), got shape (3,)"). Before, it attached and the
  first step refused it (numpy's broadcast error on cpu, the kernel's bind on the simulator and trainium).
- `ns.terrain.grid` refused some legal difficulty ranges on its last row, after building every earlier one:
  `difficulty_range=(0.2, 1.0)` over 4 levels computed 1.0000000000000002 ("difficulty must be between 0 and 1,
  got 1"), `(0.9, 0.0)` over 14 levels -1.1e-16. The first and last rows now take the given ends exactly.
- Release confirmation (`tools/release_run/confirm.py status`) could mark an item passed by a case that is not
  its node: a node id with a parameter, `test_f[a]`, matched the case `test_f[a][b]` by prefix. A node id with a
  parameter now matches only the case with that id.
- `confirm.py check` accepted a node id spelled otherwise than pytest reports it (`./tests/...`, `tests//...`,
  surrounding spaces), which then skipped the chip-tier rule and never found its cases in `status`; it is now a
  problem that names the spelling to use.
- The static node id resolver gave `parametrize(("x",), [(7,)])` the id `x0`; pytest unpacks a row when the names
  are a list or tuple and runs `[7]`. A single name with a trailing comma (`"x,"`, read differently by older and
  recent pytest releases) is now reported unchecked instead of guessed.
- The release summary (`tools/release_run/summary.py`) and the benchmark table gave a ratio to the CPU baseline
  from the highest rate even when that run raised `BAD_STATE`, the baseline's run was not finite, or the check
  failed; the summary also recomputed a missing ratio from the two peaks. The ratio now compares best eligible
  rates and is withheld with its reason (`ratio_status`) otherwise; the summary never recomputes it.
- `tools.bench.bench` exited 0 when a `--check-steps` check returned with a non-finite engine state (only a check
  that raised gave 1); it now exits 1 and still writes the report.
- `tools.bench.mujoco_baseline` drew each call's actions environment-major in float64, so for the same seed the
  engine and the baseline gave an environment different actions; both now draw time-major and round to float32.
- `sim.query("inverse")` at an active constraint (a joint limit, contact, equality or friction loss) returned a
  force that does not give the requested acceleration: it subtracted the constraint force of the forward pass
  instead of the reaction at the requested acceleration (a slider 1 cm below its limit, asked for zero
  acceleration: -25 N, which accelerates it at 23.75 m/s^2; MuJoCo's `mj_inverse` gives -500 N). The `inverse`
  operator now evaluates the forward pass's constraint rows at the requested (continuous) acceleration, as
  `mj_inverse` does, on `"cpu"` and `"simulator"` (the kernel reads the constraint rows and runs the solver's
  constraint update); applying the result gives the requested acceleration back. `"trainium"` evaluates it as
  well (see Changed).
- `sim.set_state`, `sim.restore` and `ns.load` accepted a state saved from a Sim with other term constants (two
  sliders pushed by opposite `disturbance_event` forces had equal snapshots, and the target then moved the other
  way), although restoring needs the same attached Options. A saved state now records each term (topic, name,
  phase and a digest of its constants with every `sim.configure` applied, in step order), and a restore with
  other terms or constants raises `ns.errors.StateError` naming the term before any row changes. Equal
  constants given as tuples or arrays restore as before. A state saved by 0.1.0 from a Sim with terms is
  refused (it records no terms); save it again. Sims without terms save the same bytes as before.
- `ns.randomize.redistribute` kept a previous `ns.randomize.com` (or `payload`) offset of the group's bodies, so
  with `preserve_com` it preserved neither the model's centre of mass nor the one before the call (three 1 kg
  bodies, the middle one's centre moved 0.3 m: 1.10 m before, 1.05 m after and after a reset). As the
  replacement rule says, it now starts the group's bodies from the model's values for their centres of mass too
  (`body_ipos`, also in the reset values with `persist=True`): the model's centre, 1.00 m, before and after a
  reset.

## [0.1.0] - 2026-12-28

First public release. Every test tier ran on this commit's code: the reference tests on the CPU, the simulator
and compiled tests in the NKI simulator and the Neuron compiler, and the chip tests on Trainium2 (one
`trn2.48xlarge`). Measured speed and the chip results are on the
[measured performance](https://neuron-sim.github.io/docs/performance/) page.

### Added

- `ns.usd.compile` (and `ns.Sim("stage.usda")`) reads joint drives and collision groups. A force
  `PhysicsDriveAPI` becomes an actuator `<joint>:<axis>:drive` whose `ctrl = 0` holds the authored targets
  (`ctrl` moves the position target); acceleration drives are refused. A `PhysicsCollisionGroup` that filters
  every collider pair of two bodies becomes a contact exclude; a partial filter is refused. A `prepend` list of
  group targets in a stronger layer adds to a sublayer's targets. Both were refused before. Checked against MJCF
  trajectories on cpu and the simulator, not yet on a chip.
- An operator declaration takes `standalone=True` for a utility called by name that no Sim path reaches by
  design; the manifest writes it, `tools/build_manifest.py` refuses it on a unit the Sim reaches, and the catalogue
  says it. 57 public operators declare it; `docs/design/wiring-audit-c.md` lists them, the two wired readers
  above, the two dead or duplicate operators and seven still open. Public operators neither wired nor standalone:
  68 before, 9 now.

- `python -m neuron_sim.ops.toolchain` prints the installed toolchain and, for each device, whether it is ready.
  `--require <device>` exits with status 1 and prints the reasons and the install command when the device is not ready;
  `--json` prints the same facts as JSON.
- `docs/install.md`: what runs where, and how to install for the `cpu`, `simulator` and `trainium` devices, with pip
  and with uv.
- The package ships `py.typed`, so type checkers read its annotations.
- `THIRD_PARTY_NOTICES.md`: the upstream projects that files of this repository are adapted from, generated from the
  headers of those files.
- `ns.Scene` composes a simulation in Python: `add_robot`, `add_plane`, `add_box`, `add_sphere`, `add_capsule`,
  `add_cylinder`, `add_mesh` (OBJ and STL), `add_camera`, `add_light`, `add_terrain`, `add_drone`, `add_deformable` and
  `add_options`, then `build(nenv, device)` returns an `ns.Sim`.
- Entity handles (`sim.entity(name)`, `scene.entity(name)`) find dofs, joints and links by name, read and write `qpos`
  and `qvel` per environment, give base and link poses and world velocities, and drive PD actuators with
  `control_dofs_position`, `control_dofs_velocity` and `control_dofs_force`.
- `scene.add_robot(..., world=False)` leaves out the floor, lights, sites and cameras that the robot file puts directly
  in its world body, except the sites and cameras the file's sensors, tendons, actuators or equalities name; by default
  they all come along and `pos` and `quat` move them with the robot.
- The keyframes of a robot file are kept on its entity: `entity.keyframes` lists them and `entity.keyframe(name)`
  returns a pose in the entity's `qpos` and `qvel` order, with a free base moved by the `pos` and `quat` it was added
  with.
- `entity.sites`, `entity.site(name)` and `entity.get_sites_pos(sites, env_ids)` give the sites on an entity's bodies
  and their world positions.
- `sim.joint(name)` gives the `qpos` and `qvel` columns, type and range of one joint of the whole model, and
  `JointInfo.qvel` holds the velocity columns of a joint.
- `sim.sensor(name, env_ids)` returns the readings of one model sensor; in a scene the short name without the entity
  prefix works when it is unique.
- `sim.reset_counts(env_ids)` returns how many times each environment has been reset.
- `sim.warmup()` runs one step and puts the state back, so the step program is compiled before a timed loop;
  `scene.build` calls it on trainium (`warmup=None`, the default) or when `warmup=True`.
- `sim.last_run()` describes how the last step or forward of a Sim ran: the device, the route, the speed settings in
  force and, under `settings_ignored`, why a setting was dropped.
- `ns.GymBatch` turns a scene or a Sim into a batch of reinforcement-learning environments, with autoreset, seeding,
  reset noise and action, observation and reward callbacks.
- `ns.rigid.Options(integrator=...)` replaces the integrator before the model is checked, also with contact
  `Options(nonconvex=...)`, in `ns.Sim` and `Scene.build`: a model whose own integrator is `implicit` or `discrete`
  loads.
- `ns.rigid.model_overrides(model, nenv, dtype, names)` returns the starting body tables of
  `ns.rigid.Options(body_override=True)`.
- Boxes and meshes collide with height fields of any size on every device, in a window of the field that follows the
  solid, with at most 50 contacts per pair; analytic cones work on large fields next to plain boxes and meshes.
- `ns.contact.pair_devices()` lists every pair of geom shapes with the devices its contact routine is verified on.
- `sim.query("equality_violation")` returns the position and rotation error of every equality constraint.
- `ns.actuation.Chambers` and `ns.actuation.Options(chambers=...)` attach dual-chamber fluid actuators to the general
  drive (`drive=None` or `drive="general"`), on every device. The activation `act` and `act_dot` widen to the new
  actuators, also after a reset. Before, `dual_chamber_drive` had no public switch.
- `scene.add_deformable(kind, ...)` adds MPM, SPH, PBD, FEM, cloth and cable bodies from shapes, surface meshes or
  tetrahedral files, with materials from `ns.deformables`, pins, attachments to rigid bodies (`attach=`) and SPH
  coupling (`couple=`); it returns an `ns.DeformableEntity` that reads and writes positions and velocities per
  environment.
- `scene.add_deformable` also takes tetrahedral meshes as arrays (`tets=`, such as `ns.usd.tet_meshes`) and particle
  positions (`points=`, such as `ns.usd.particles`); `ns.deformables.point_particles` is the sampler behind `points=`.
- `DeformableEntity.attachments` and `DeformableEntity.attachment_gaps()` show how far each attached point is from the
  point of its rigid body it was tied to.
- `ns.deformables.fem_tables`, `fem_mesh` and `fem_state` build the FEM tables by hand.
- `sph_volume_sources` takes an optional `source_latent_heat` constant (J/kg), so fluid fed into a melt also brings its
  latent heat.
- Tactile pads: `ns.sensors.taxel_grid` and `sim.query("tactile_taxels", grid=..., capacity=...)`.
- `sim.query("range_scan", scan=...)` casts lidar patterns and height grids from a site and reads camera depth images.
- Cameras: `sim.camera(name).render()` returns rgb, depth, segmentation and normal images of every environment,
  `camera.set_pose` moves a camera, `ns.VideoWriter` writes videos or PNG frames, and `ns.preview` draws one environment
  with MuJoCo's own renderer.
- `camera.published(...)` returns one camera's part of the lit frame that the step publishes with
  `ns.render.Options(lighting=True)`, in the format of `camera.render()`, without rendering again.
- `ns.write_png(path, image)` writes a PNG with the standard library only, and `ns.to_rgb8(image)` turns float colours
  into 8-bit colours.
- A path tracer: `ns.render.Options(pathtrace=ns.render.PathTrace(...))` and `sim.query("pathtrace")` give linear, sRGB,
  albedo, normal, depth and segmentation images, with materials (`ns.render.PathMaterial`), lights
  (`ns.render.PathLight`), environments (`ns.render.PathEnvironment`), user textures (`ns.render.PathImage`), filmic
  tone mapping and a denoiser (`ns.render.Denoise`). By default it hides geoms in groups 3, 4 and 5, where models
  usually keep their collision shapes, as MuJoCo's viewer does.
- Path-traced frames can be made inside the step loop with `PathTrace(every=N)` and read with
  `sim.query("pathtrace", latest=True)` or `camera.render(mode="pathtrace")`; `PathTrace(resident=True)` keeps the path
  state on the device for the whole render.
- `sim.save`, `sim.restore`, `sim.get_state`, `sim.set_state` and `ns.State` save and restore every environment, with
  `selected=` for the rows to change. On these calls and `sim.fork`, `labels=` names row identities and `env_ids`
  always means row indices.
- `sim.clone(src_ids, dst_ids)` copies environments, and `sim.fork(path)` and `ns.load(path, like=sim)` make a new Sim
  from a checkpoint.
- `remap=True` on `sim.restore` and `sim.set_state` restores a file saved from a model whose named elements were put in
  another order.
- Reset policies: `sim.reset(env_ids, policy=...)` takes `ns.reset.JointUniform`, `FreeBody`, `RigidTransform`,
  `StateBank`, `InitialNoise`, `Chain` or any callable.
- `ns.randomize` draws body mass, centre of mass, inertia, payloads and contact material per environment, with host
  functions (`mass`, `com`, `inertia`, `payload`, `redistribute`, `material`, `stream`) and a step switch
  (`ns.randomize.Options`) that draws again on every reset.
- `ns.randomize.apply_material(sim, tables)` installs per-environment contact material tables, such as those of
  `ns.randomize.material`, for the steps that follow.
- USD: `ns.Sim` with a `.usda` file, `ns.usd.compile` and `ns.usd.load` read rigid stages; `ns.usd.tet_meshes`,
  `particles`, `meshes`, `cloth_materials`, `cloth_layout`, `curves` and `cable_materials` read deformable inputs;
  `ns.usd.limit_sources(sim, env)` maps limit rows back to USD joints on every device.
- `entity.inverse_kinematics(link, pos, quat, ...)` and `ns.robotics.inverse_kinematics` solve batched inverse
  kinematics, one target per environment; `local_pos=` aims a point fixed in the link instead of its origin, and
  `ns.robotics.pose_error` gives the pose error. With `device="trainium"` on a Sim that packs several environments per
  partition (`ns.envs_per_partition` above 1), inverse kinematics raises `ns.errors.DeviceError` before anything is
  written.
- Quadrotor drones: `scene.add_drone`, `ns.robotics.drone_spec`, `ns.robotics.Drone` and `ns.robotics.RotorModel`.
  `scene.add_drone(file=...)` and `ns.robotics.drone_spec(file=...)` take every source `scene.add_robot` takes: a path,
  MJCF text, a shipped model name or a `mujoco.MjSpec`.
- Terrains: `ns.terrain` makes height-field terrains, `ns.terrain.grid` lays out tiles by difficulty, and
  `scene.add_terrain` adds one to a scene.
- Speed settings `ns.envs_per_partition(G)`, `ns.convergence_exit()`, `ns.balance_engines()`, `ns.dense_inertia()` and
  `ns.matrix_engine_hessian()`, next to `ns.fused()`, `ns.substeps(K)` and `ns.shards()`.
- `fused_step.max_envs_per_partition(model)` and `fused_step.footprint(model, G)`, in `neuron_sim.runtime.fused`, give
  the largest packing that fits on chip and where the on-chip memory goes.
- `sim.forward()` and `scene.build(...)` work inside `ns.envs_per_partition`: on the simulator the forward runs with one
  environment per partition; on trainium packed state is copied through the host.
- Examples: five tutorials and a folder of examples per topic under `examples/`, each with `--device`, `--nenv`,
  `--steps` and `--out` and a `summary.json`.
- A documentation site (mkdocs) with guides, topic pages, a generated operator catalogue and API reference.
- `tools/build_docs_catalogue.py` generates the operator catalogue, the API pages and the examples gallery, and checks
  the site and the public names used in the pages.
- `docs/release-process.md` and the CI configuration in `ci/`.
- `tools/check_release.py`: a static release check for version consistency, dependency floors, licence files, upstream
  headers, machine paths, wording, secrets and file sizes.
- `tools/check_imports_static.py` checks, without importing anything, that every in-repository import, name, fixture and
  patch target resolves and that every test file can be collected.
- `tools/bench/bench.py` and `tools/bench/mujoco_baseline.py` benchmark the engine and MuJoCo on the CPU with the same
  scenes, settings and timing, and write JSON reports.
- On the simulator and trainium an elastic FEM mesh whose step does not fit one SBUF partition runs on a wide path:
  one environment over the 128 partitions of a launch, one launch per environment, with the element-node exchanges on
  the matrix engine. `scene.build` picks the path by size and sets `ns.fem.Options(partitions=128)` for it; up to
  73,216 tetrahedra fit (fewer with more than about 86,000 nodes). Meshes that fit one partition keep the same kernels
  and results as before. The wide path runs the elastic advance with gravity, material damping and its stress state,
  and `sim.reset(env_ids=...)` and the indexed reset of its fields on both devices. It needs no history, FEM terms or
  step options (refused at attach, by name) and no `ns.envs_per_partition` above 1, and it matches the reference
  device to float32 rounding, not bit for bit.
- On the simulator, nodes attached to a rigid body (`attach=`) on a mesh beyond one partition run on the wide path:
  the FEM-rigid link keeps the links and bodies in every partition and meets the mesh nodes on the matrix engine.
  `ns.coupling.Link("fem", "rigid", ..., partitions=128)`, set by `scene.build`. Trainium refuses it with the reason,
  as it does the link's heat term, `temperature` and variants on the wide path. `scene.build` refuses a scene with
  more attached nodes than the wide exchange holds, with the bytes.
- On the simulator and trainium an elastic FEM mesh too large for the wide path, without `attach=`, streams from
  device memory: the fields stay in HBM and five stage kernels pass them through SBUF a few rows at a time, so SBUF no
  longer grows with the mesh. `scene.build` picks it (still `partitions=128`). Limits: HBM (about 824 bytes per
  tetrahedron and 184 per node per environment, plus 200 bytes per tetrahedron once, against about 12 GiB per core,
  est.), the mesh order (a voxel cross-section up to about 100 x 100 cells) and time. The 98,304-tetrahedron box fits
  152 environments. `scene.build` refuses a mesh or an environment count beyond it with the windows or the bytes.
- `ns.fem.Options(partitions=...)`: SBUF partitions per environment of the elastic step on the devices. `None` (the
  default) and 1 keep one environment per partition; 128 asks for the wide path, or the streamed path for a mesh too
  large for it. cpu ignores it.
- `examples/fem/beam.py --large` builds a 52,728-tetrahedron beam with a 1e-4 s step, which runs on the wide path on the
  simulator and trainium.
- Internal: `fem_wide_layout` (mesh ordering, corner gather and scatter schedules over P partitions, coverage check,
  host model) and the wide `fem_resident` stages, which the simulator runs through `fem_step_entry` as a staged plan.
- On the simulator and trainium, an MPM (`MpmElastic`) scene whose step does not fit one SBUF partition now builds:
  `scene.build` spreads each environment over the 128 partitions of a NeuronCore (numeric `mpm_partitions` = 128, one
  environment per launch), with the particle-grid exchange on the matrix engine (internal `mpm_wide_step`). Up to 25,600
  particles fit on the smallest grid, and 125 to 1,000 particles on grids of up to 59 x 59 x 59 nodes; the exchange is
  limited to 1,000,000 instructions per step. Results agree with today's step to float32 rounding. A scene that fits
  one partition keeps today's kernel and numbers.
- `ns.mpm.Options` and `step_mpm.enable` apply a model's `mpm_partitions` to its stored fields on the simulator and
  trainium (`step_mpm.prepare`); with it they refuse other operators, terms and fibers.
- `examples/mpm/jelly_on_ground.py --large`: a cube of 8,000 particles on every device, spread over 128 partitions on
  the simulator and trainium.
- New internal `mpm_spatial_step`: the brick and bucket planner, host re-bucketing and the reference model of the wide
  MPM step's bucketed transfers.
- Internal: `fem_stream_layout` (groups, windows and loop segments of the streamed stages, check, host models) and
  the five streamed `fem_resident` stages; the wide FEM-rigid exchange, node update and field sums.
- On the simulator and trainium, an MPM (`MpmElastic`) scene too large for the spread step now builds too, on one of two
  new paths:
  - Bricks: when a brick plan fits, `scene.build` cuts the grid into bricks planned from the particles and declares
    `mpm_brick_rows`, `mpm_rebucket` = 1 and, as `mpm_nparticle`, the slots of all buckets. The step moves particles
    between buckets on the device. 8,000 particles fit on 43 x 43 x 43 nodes, about 27,000 on 20 x 20 x 20.
  - Streamed from HBM: otherwise the particles stay in HBM and pass through the grid a block of rows at a time
    (`mpm_stream_rows`, `mpm_stream_buffers`; internal `mpm_stream_step`). Grids of up to 59 x 59 x 59 nodes fit.
    Particles are bounded by the HBM of a core (about 1.2 kB per particle and environment, est.; up to about ten
    million on a small grid) and by 100,000,000 exchange instructions per step.
  - Both paths also need their environments in HBM. The `SceneError` beyond them names the closest brick plan, the
    most environments and the most streamed particles.
- `ns.mpm.Solver.rebucket(env_ids=None)` moves on the host the particles the bricked step could not place (flagged in
  `abnormal`). With `mpm_rebucket`, `read` and `write` give and take per-particle fields in particle order (by
  `particle_id`). The attach puts the state in bucket order and gives each `-1` id an unused one.
- `examples/mpm/jelly_on_ground.py --huge`: a cube of 97,336 particles on every device, streamed from HBM on the
  simulator and trainium.
- An SPH liquid too large for the all-pairs step now builds on every device: `scene.build` gives it the cell-sorted
  step (`ns.sph.SortedConfig`, `ns.sph.sorted_state`, `sim.solver("sph")` a `ns.sph.SortedSolver`). Boundary samples
  become boundary particles, the slots are sorted by cell and each particle keeps a padded neighbour list that is
  rebuilt only after a particle moves half a skin. On the simulator and trainium one environment spans the 128
  partitions of a launch with its particles in device memory: up to about 300,000 fluid and boundary particles per
  environment (an estimate), about 690 bytes each; `scene.build` refuses a scene whose stage kernels need more than
  one SBUF partition or whose environments do not fit the HBM of a NeuronCore. On cpu a scene takes it when the
  all-pairs state passes 256 MiB per environment (about 2,800 particles in float32, 2,200 in float64), and says so
  in a warning. Scenes that fit the all-pairs step keep it, with the same kernels and numbers. The step runs the
  default advance only (no terms, variants, term state, frame or `couple=`), and on the simulator and trainium one
  external force per environment (gravity with one particle mass). It agrees with the all-pairs step to float32
  rounding.
- `examples/sph/liquid_in_box.py --scene large`: 60,000 particles in a 3 m tank on the cell-sorted step; `--scene full`
  (432 particles) now also builds on the simulator and trainium.
- New internal `sph_sorted_step` (the cell-sorted contract and its NumPy reference model), `sph_wide_step` (its five
  stage kernels at 128 partitions per environment) and `step_sph_sorted` (the advance for Sim); `sph_resident` gains
  `sorted_program`.
- `scene.add_deformable("sph", ..., step=None|"all-pairs"|"cell-sorted")` chooses the SPH step. `None` (the default)
  picks by size as before; `"all-pairs"` keeps the all-pairs step at any size (a device scene that does not fit is
  refused); `"cell-sorted"` takes the cell-sorted step at any size and is refused with `couple=`. Every SPH body of
  a scene must give the same `step`.
- Internal: `neuron_sim.runtime.exchange_ops` (gather, scatter and sums between the partitions of one environment on
  the matrix engine) and fields placed over P partitions per environment in the runtime, which the wide, bricked and
  streamed paths use. Kernels with one environment per partition do not change.
- `sim.forward(env_ids=...)` runs the forward for the given rows only; every other row keeps its exact bytes.
- `sim.solver("actuation").write(..., persist=True)` makes the written values (PD gains, `pd_law` and drive-chain
  inputs) the reset values of those rows. Without it, written values last until the next `sim.reset` of those rows,
  autoresets included.
- `sim.solver("cable").diverged()` names the environments whose cable went non-finite, and
  `sim.solver("coupling").diverged()` names the environments a coupling link holds. The coupling method covers the
  cable-rigid link, every carried link (the five cable links and nine more, such as sph-fem, sph-mpm-rigid and the
  cloth-pbd anchor), the pbd-fem link, the cloth-rigid, fem-rigid, sph-rigid, mpm-rigid and pbd-rigid links and the
  cloth-pbd binding; other links raise `NotImplementedError`. Those rows are kept as they are, the other
  environments keep stepping, and `sim.reset` recovers them. Before, one such environment stopped the whole batch.
- `action_slew_profile` reports flag 8 (`HELD`) for a row it held because its command or history was not finite.
  Before, a held row reported 0, the same as a clean row.
- The `drive_thermal` insert takes an optional `enabled` input, so `scene_drive_thermal` tables plug in directly.
  A disabled slot passes its force through, keeps its temperature and makes no heat.
- `ns.solver.Options(newton_resident=True)` runs `newton_resident_plan`, the resident plan of the whole Newton solve,
  in place of `solve_newton` inside the step on device `"trainium"` (Newton models with islands disabled). Verified
  on the chip against the NumPy step; `newton_resident_plan` is now verified on Trainium.

### Changed

- Ten operators with status `"chip"` whose simulator tests watch the run with `SimWatch`
  (`tests/support/mujoco_reference/kernel_compare.py`) now have the chip test that status asks for:
  `capsule_ellipsoid_frame`, `capsule_ellipsoid_pair`, `ellipsoid_cylinder_pair`, `ellipsoid_ellipsoid_pair`,
  `native_capsule_cylinder_pair`, `native_cylinder_pair`, `seven_family_dispatch`, `sphere_ellipsoid_candidates`,
  `sphere_ellipsoid_native_deep` and `body_override_com_pos` (`tests/chip/contact/test_<operator>.py`,
  `tests/chip/rigid/test_body_override_com_pos.py`). They had none because `SimWatch` only knew the simulator:
  its witness was a count of `simulate_kernel` executions, which is 0 on a NeuronCore, so `sim_calls == 1` and
  `verdict()` failed every rerun. Inside a chip module (`tests.support.chip_rerun.active()`) `SimWatch` now counts
  the launches that reached the core, records their kernels at `nki.simulate`, and its verdict asks for a launch on
  the core, no simulator execution, no reference code and every kernel defined in a kernel module; outside one it is
  unchanged (573 simulator cases of its 18 user modules pass). On a trn2 core: 78 pass, 0 fail, the rest skipped as
  compiled-level cases or cases that launch nothing. Statuses stay `"chip"`.
- The six joined-link terms `mpm_fem_coupling`, `mpm_fem_heat_exchange`, `mpm_pbd_exchange`,
  `sph_fem_heat_exchange`, `sph_mpm_drag` and `sph_mpm_heat_exchange` now run on the simulator, and their status is
  `"chip"` (was `"reference"`). Root cause of the old limit: their kernels were ports only, with no array-level
  function, so `ns.ops.run(..., device="simulator")` could not call them and the coupling options refused the terms
  on the simulator (`solver._REFERENCE_ONLY`, now removed). Each kernel role now has a device entry named like the
  operator that takes the reference's arguments, broadcasts them as the reference does, builds the kernel and
  returns the reference's fields in float32. A new simulator test per term (`test_<operator>_on_simulator` in
  `tests/coupling/wiring/`) calls the row once and takes coupled steps on the simulator next to the same scene on
  cpu, the written fields within 16 float32 eps of 1 + |value|; the mpm-pbd scene takes one step, because the PBD
  unit scene alone departs from cpu on the simulator from its second step (velocity 93 bounds off, no term
  attached). Each chip file `tests/chip/coupling/test_<operator>.py` replays the kernel's simulator cases and that
  coupled step with every launch on a Trainium2 core, and passes. On `"trainium"` the terms stay refused at attach,
  as every joined-link term is.
- The 24 maximal-coordinate constraint operators that still read "reference only" now have status `"chip"`:
  `max_point_line`, `max_point_plane`, `max_universal_limits`, `maxcoord_latch`, `maximal_axis_alignment`,
  `maximal_breakable_joint`, `maximal_bushing`, `maximal_clearance`, `maximal_cylindrical`, `maximal_differential`,
  `maximal_distance`, `maximal_gear_joint`, `maximal_joint_latch`, `maximal_joint_limit`, `maximal_joint_warmstart`,
  `maximal_mixed_joint_step`, `maximal_motor`, `maximal_planar`, `maximal_rack_joint`, `maximal_screw`,
  `maximal_spring_link`, `maximal_swing_twist_limits`, `maximal_universal_joint` and `maximal_wake_solve`. Each
  already had finished kernels and simulator tests against its reference; the status was never raised from the
  first commit because nothing had run them. Their simulator tests pass in the NKI simulator, their 488 compiled
  cases pass in neuronx-cc, and each now has a chip test in `tests/chip/constraint/` that replays its simulator
  cases on a Trainium2 core (347 pass, none fail). `maximal_joint_limit`'s `test_level1_broadcast` compared the
  impulse of a unit response 3 to float32(1/3) bit for bit; on the core the reciprocal returns 0.33333331, one ulp
  below, so that check now allows one ulp.
- Three operators that read "reference only" have a status they earned. `pathtrace` and
  `rk4_transient_contact_velocity` are `"chip"`: their simulator tests (the path tracer against its NumPy render,
  stage by stage and resident; the free-sphere contact RK4 program against the MuJoCo C step) pass with every launch
  on a Trainium2 core (`tests/chip/render/test_pathtrace.py`, `tests/chip/render/test_pathtrace_resident.py`,
  `tests/chip/rigid/test_rk4_transient_contact_velocity.py`). `fem_cloth_advance` is `"simulator"`: it builds no
  kernel of its own (its ports run the leaves of `cloth_step_entry` and `fem_step_entry`) and had no test; its new
  test steps the fem-cloth link on the simulator against the reference device, every field of both domains within
  16 float32 eps of 1 + |value| over three steps, and passes on a core too, but the link refuses device
  `"trainium"` at attach.
- Every public actuation operator with a kernel now has status `"chip"` (127 promoted from `"simulator"`): each one's
  simulator tests ran again with every kernel launch on a Trainium2 core (`tests/chip/actuation/test_<operator>.py`,
  run by `tests/support/chip_rerun.py`) and passed against the same reference and tolerances.
- Every render operator that was verified in the NKI simulator is now verified on Trainium (status "chip", 62
  operators): the 56 public ones, from `area_lighting` to `two_sided_material`, and the raster building blocks
  `raster_capsule_pixel`, `raster_ellipsoid_pixel`, `raster_plane_sphere_pixel`, `raster_sphere_cylinder_select`,
  `raster_cylinder_depth` and `raster_planar_tile_depth`. Each has a chip test in `tests/chip/render/` that replays
  its simulator cases on a NeuronCore with the same references and tolerances (`tests/chip/render/entry.py`). The
  last three had no test; each now has a simulator test against MuJoCo's ray-geom distances or the raster reference.
- The device Newton solve wastes less of its line search. Environments whose solve is already done no longer start
  a search (their results were discarded anyway); the search state between slots lives in fixed tiles, so every slot
  but the first two probes rolls into one loop; that loop stops after the first slot in which no environment of the
  launch is still searching; and a probe evaluates the rows without friction loss in one piece, summing each 24-row
  block alone and in the same order as before. Results are bit-for-bit the same. When `envs_per_partition` above 1
  does not fit, the fused step now stores each output to HBM right after the last block that touches it and reuses
  its SBUF, before it falls back to smaller box-box batches; G = 1 builds are unchanged. The boxstack scene on one
  trn2 chip (8192 environments, `--fused --matrix-engine-hessian --steps-per-call 50`) goes from 7.6k to 57k
  env-steps/s, 87k with `--envs-per-partition 2` (refused before: 234,864 bytes per partition, now 201,472) and 344k
  with two environments per partition and `--convergence-exit`; the 50-step check against MuJoCo is unchanged.
- The manifest field `wired` (and `ns.ops.names(wired=...)`) also follows the by-name wiring the Sim uses: literal
  `ns.ops` lookups, binding segments the step plan dispatches, and option-table rows run by name. Public operators
  that read as unwired: 771 before, 114 now; `docs/design/wiring-audit-a.md` classifies six topics.
- The whole fused step runs models with position and velocity sensors (`sensor_pos_scalar`, `sensor_pos_frame`,
  `sensor_vel_scalar`, `sensor_vel_frame`) inside its program, with one or more environments per partition. Before,
  any such sensor sent the step back to one launch per segment (`fallback_reason` "unsupported plan") and
  `envs_per_partition` above 1 was refused. Results are byte-identical to the segment step. The quadruped scene on
  one chip (8192 environments) goes from 72k to 205k env-steps/s, 254k with two environments per partition, and its
  first step from 51 s to 12 s. When the whole step does not fit, such a model runs segment by segment (the separate
  group launches do not evaluate sensors).
- Python 3.12 or newer is required (`requires-python = ">=3.12"`). The `simulator` and `trainium` devices need Python
  3.12, 3.13 or 3.14, the versions the Neuron toolchain packages are built for.
- The package accepts any MuJoCo 4.1.x. The `test` extra pins MuJoCo 4.1.0, the version the test tolerance tables were
  measured with.
- NumPy 2.2 or newer is required (the reference code uses `np.matvec` and `np.vecmat`).
- The `simulator` extra requires `nki>=0.8.0`; the `trn` extra requires `nki>=0.8.0`, `neuronx-cc>=2.29` and
  `nrtpy>=2.36`, both from the AWS Neuron package index. The `[tool.uv]` section makes uv take these three packages from
  that index only.
- The `ToolchainMissing` message names the problem with the toolchain package and the command that installs it from the
  source tree.
- A missing toolchain raises `ToolchainMissing` with the install command and
  `python -m neuron_sim.ops.toolchain --require <device>`. This covers `nki` on the simulator, for the plain and the
  fused step, `nrtpy` on trainium, and the placeholder `nrtpy` package from the public index. `device="trainium"`
  without `/dev/neuron0` raises `ns.errors.DeviceError` (a `ValueError`). Before, these gave a plain `RuntimeError` or
  `AttributeError` with no fix. `docs/install.md` and `docs/faq.md` say which call raises each error on each device.
- More first errors say what to do. `ns.Sim("humanoid")` raises `InvalidArgumentError` that points to
  `ns.asset("humanoid")`, instead of the loader's file error. Contact `Options(nonconvex=...)` without SciPy raises
  `ns.errors.DependencyError` that names the `mesh` extra. The hints for unsupported models say what to change.
- A bad value in a topic's Options raises `ns.errors.OptionsError`, and a value of the wrong type raises
  `ns.errors.InvalidTypeError`, in every topic. Each message starts `<topic> Options.<field>: ...`, and the new
  `ns.errors.options_label(topic, field)` builds that prefix. Before, there were about ten forms, such as `cable: ...`
  and `cloth options: ...`, and render, cable, cloth and actuation raised a plain `ValueError`. `OptionsError` is a
  `ValueError`, so `except ValueError` clauses still catch it.
- The package version is defined once, in `neuron_sim.__version__`, and `pyproject.toml` reads it from there.
- The source distribution holds the package, its model files, the README, the changelog and the licence files; tests,
  tools, examples and documentation sources stay in the repository. The wheel holds the modules and the listed package
  data, and every model file under `neuron_sim/assets/models/` ships, in any folder depth.
- The upstream licence texts, `LICENSES/Apache-2.0.txt` and `LICENSES/BSD-3-Clause-libccd.txt`, ship in the wheel and
  the source distribution, and `THIRD_PARTY_NOTICES.md` names the text for each project. `tools/check_release.py`
  fails when a licence text is missing or not listed in `license-files`.
- The `test` extra includes scipy. The tests that need scipy skip when it is not installed; before, `pytest` stopped
  while collecting them.
- Internal: kernels that took a variable-length input list now name their inputs: the trainium pbd-rigid clear kernel
  and two cable kernels (the no-edge drag kernel and the step entry with added fields). Optional inputs default to
  None, the build refuses more inputs than the kernel names, and the package check refuses a new variable-length
  kernel. Port order and kernel bodies do not change.
- Devices are named `"cpu"` (also `"reference"`), `"simulator"` and `"trainium"` (also `"trn"`), in any case, by
  `ns.Sim`, `Scene.build`, `ns.GymBatch` and `ns.ops.run`; `sim.device`, run records, accounting and error messages use
  these names. `python -m neuron_sim.ops.toolchain --require` still takes `reference`, `simulator` or `trainium`.
- Operator status texts (`op.verified`) read "verified on Trainium", "verified in the NKI simulator" or "reference
  only".
- `op.verified` reads "host code, no kernel" for host-side operators reached with `ns.ops.locate`, and "kernel not
  verified, no reference" for operators with an unverified kernel and no reference, such as `dense_mass` and
  `hessian_matrix_engine`. Before, both read "reference only". The catalogue pages use the same words.
- Operator status corrected where no chip test stands behind "verified on Trainium". These now read "verified in the NKI
  simulator": the coupling variants `cloth_rigid_coupling`, `cloth_wet_anchor`, `fem_rigid_attachment` and
  `mpm_rigid_coupling`; `cloth_full_step`, `cloth_hinge_bending`, `cloth_hygrostrain`, `cloth_thermal_relaxation` and
  `surface_triangle_deformation`; `pbd_predict`, `pbd_distance`, `pbd_angle_step`, `pbd_area_step`, `pbd_mixed_step`,
  `pbd_volume`, `pbd_distance_step`, `pbd_correction_gather`, `pbd_compliant_step` and `pbd_variable_history`;
  `mpm_fluid_stress` and `mpm_active_grid`; `fem_batch_state`, `fem_deformation_gradient`, `fem_plasticity` and
  `fem_viscoelastic`; `sph_batch_state`, `sph_wall_heat`, `sph_density`, `sph_pressure_step`, `sph_cell_neighbors` and
  `sph_fluid_step`; `cable_axial_force`, `cable_axial_damping`, `cable_remesh` and `cable_bending_geometry`;
  `maximal_loop_step`, `cone_step_resident`, `render_delta_exchange`, `integrate_finish_fused`,
  `rk4_stage_contact_accel` and `rk4_warmstart_commit`. These read "reference only": the 24 constraint maximal operators
  (`maximal_motor`, `maximal_mixed_joint_step`, `maximal_joint_limit` and the other maximal step rows), because the step
  runs them on cpu only, though their kernels can still be called by name on the simulator; `pbd_gather_corrections`,
  `cable_nodal_force`, `archive_restore_transaction`, `state_archive` (cpu only) and the `support` primitive, which has
  no kernel. `save_control_checkpoint` and `restore_control_checkpoint` say they work on cpu only, and
  `rk4_transient_contact_velocity` is not verified yet.
- Every error that `Sim`, `Scene`, the handles and the speed settings raise for wrong use is a class of `ns.errors`
  under `ns.Error`, and also the builtin error raised before, so existing `except` clauses keep working. `ns.ops.run`
  and `ns.ops.signature` raise `ns.errors.DeviceError` (also a `ValueError`) for an unknown device name.
- A geom pair with no contact routine fails when the Sim is made with `UnsupportedPairError`, naming both geoms and how
  to exclude the pair. `UnsupportedPairError` is an `ns.errors.UnsupportedModelError` (also a `NotImplementedError`).
- A constraint assembly that does not fit on chip raises a `CapacityError` that names the constraint families, their row
  counts and `max_contact_points`, the setting to lower.
- A height-field window that does not fit on chip raises a `CapacityError` that names the pair, the two geoms and the
  window, and says what to change.
- With per-environment body records (`ns.rigid.Options(body_override=...)` or `ns.randomize.Options` with body ranges),
  `xipos` is the record centre of mass, so `xfrc_applied`, the load terms and sensors that read `xipos` follow a moved
  centre of mass. On cpu, gravity compensation uses the record mass and fluid forces use the record mass, inertia and
  frame; `noninertial_frame_load` uses each environment's mass and inertia. Before, they all used the model's values.
  The default path, without records, is unchanged up to rounding.
- `ns.rigid.Options(body_override=...)` and `ns.randomize.Options` with body ranges raise
  `ns.errors.UnsupportedSettingError` on `"simulator"` and `"trainium"` when the model has gravity compensation or fluid
  forces, and point to `"cpu"`. Before, those forces silently used the model's mass.
- The step-indexed terms `disturbance_event`, `spatial_load_regions` and `resident_mocap_sequence` count steps since
  attach or the environment's last reset. Before, the step was derived from float32 time, so after about 10,000 steps an
  event fired one step early or a mocap sample was skipped. Writing `time` no longer shifts their schedule.
- `ns.solver.Options(method="cg")` needs a model with islands disabled, and an MJCF model without `island="disable"`
  solves Newton island by island (`newton_islands`); the docs and docstrings now say so.
- `ns.ops.run("newton_resident_plan", model, data, device="trainium")` runs the resident Newton plan, as documented.
  Before, the call was refused.
- The terms and tools of the solver topic run their NumPy reference on the host on every device, also on `"simulator"`;
  `docs/devices.md` said they ran on the Sim's device. Call an operator by name with `ns.ops.run` to run its kernel.
- The drive laws `drive_lag`, `actuator_multirate_activation`, `actuator_second_order`, `drive_fractional_delay`,
  `drive_relay` and `drive_calibration_map` apply the model's actuator `forcerange`, tendon and joint `actuatorfrcrange`
  and gravity compensation, as ordinary actuation does, and give no force through actuators in a group the model turns
  off (`actuatorgroupdisable`). The held load that implicit PD laws (`pd_actuator_allocation` among them) see from the
  actuators they do not drive is limited and gravity-compensated the same way. The PD laws that replace actuator forces
  also give no force to actuators in a turned-off group, and `pd_actuator_allocation` leaves those actuators out. This
  changes physics on these paths only. On models without these settings the results change only by rounding.
- These six drive laws, and `action_delay_batch`, `drive_irregular_clock`, `cam_profile_drive` and `drive_slider_crank`,
  refuse, when attached, a model whose actuators ordinary actuation does not support (for example an actuator `delay`)
  with `ns.errors.UnsupportedModelError`. With `cam_profile_drive` and `drive_slider_crank` the shaft or crank torque is
  added after the joint force limits, so the joint's `actuatorfrcrange` does not bound it.
- `ns.actuation.Options(pd_law="implicit_pd_ball")` runs its kernel inside the step on the simulator and trainium.
  Before, trainium refused it and the simulator step ran the NumPy reference. On the simulator, results now match the
  reference up to float32 rounding. A per-environment `force_min` or `force_max` is refused on the simulator and
  trainium; cpu still accepts it. Default physics does not change.
- `ns.actuation.Options(inserts=...)` takes one insert given alone (a name or an `ns.ops.Use`) as a 1-tuple.
  `drive_wakeup` without `transmission` is refused when attached, instead of at the first step.
- The six coupling operators that run on cpu only (`mpm_fem_coupling`, `mpm_fem_heat_exchange`, `mpm_pbd_exchange`,
  `sph_fem_heat_exchange`, `sph_mpm_drag` and `sph_mpm_heat_exchange`) have the status "reference only".
- The FEM step options `ns.fem.Options(stress=...)`, `nodal=...` and `advance=...` launch their kernels when the Sim
  device is `"simulator"`; before, only the reference ran. Results on the simulator may differ from cpu by float32
  rounding. Results on cpu are unchanged.
- `sim.configure` refuses the constants that name the items whose history a PBD term carries: `material_id`,
  `original_length` and `endpoints` of `pbd_axial_creep`, and `hinge_id` and `hinges` of `pbd_hinge_plastic`. It raises
  `ns.errors.OptionsError` that names the history fields to clear with `sim.solver("pbd").write(...)`. Before, the new
  item took over the old item's history, which gave wrong results or raised "invalid active creep parameters or
  history".
- Every USD entry, `ns.Sim` on a stage included, raises `ns.errors.UnsupportedModelError` for a feature that is not read
  and `ns.errors.InvalidArgumentError` for a malformed stage.
- `GymStep(..., options=[ns.sensors.Options()])`, a sensors topic without views, is refused with
  `ns.errors.OptionsError`.
- Speed settings that get a wrong value or cannot run raise the new `ns.errors.SettingError` (a `ValueError`) or
  `ns.errors.UnsupportedSettingError` (a `NotImplementedError`), or `ns.errors.InvalidTypeError`. When `ns.substeps`
  above 1 or `ns.envs_per_partition` above 1 is in force and the fused step cannot run the model, the error is one of
  the first two, with the original error as its `__cause__`.
- `ns.convergence_exit()`, `ns.balance_engines()`, `ns.dense_inertia()` and `ns.matrix_engine_hessian()` are hints:
  where they cannot act the step takes its usual route and `sim.last_run()["settings_ignored"]` says why.
- `ns.envs_per_partition(G)` with G above 1 is refused wherever it cannot run, on the simulator as on trainium, instead
  of being dropped silently.
- Inverse dynamics and resident compositions called by name on a trainium Sim split across cores raise
  `ns.errors.UnsupportedSettingError` (also a `NotImplementedError`).
- Resident compositions called by name on a trainium batch packed with `ns.envs_per_partition` above 1 raise
  `ns.errors.UnsupportedSettingError` (also a `NotImplementedError`) before anything is staged, instead of a confusing
  `ValueError`.
- `examples/` holds only programs on the public API (five tutorials and one folder per topic); benchmark and training
  scripts on internal interfaces moved to `tools/chip_runs/`.
- Every public name has a numpy-style docstring that names each parameter.
- Refusals of `Options(terms=...)` and the operator catalogue print calls that attach as written. Every `pd_law` row
  names `implicit_pd=...`; insert rows print a tuple; `drive_irregular_clock`, `actuator_multirate_activation` and
  `drive_fractional_delay` name the optional constants they need; solver variant rows add `method='pgs'`, `method='tgs'`
  or `noslip_iterations=...`; sleep rows print `sleep=Sleep(...)`; query and tool rows list their required constants.
  Rows reached only by name give `ns.ops.locate(name, "host")` or `ns.ops.build` and `ns.ops.launch` where `ns.ops.run`
  refuses them.
- Refusals of step rows named in `Options(terms=...)`, and their catalogue rows, say when the row runs, instead of "runs
  inside every step; nothing selects it" or an option that does not select it alone: the sensor families name the sensor
  types that add them, the Newton and CG solves name the model's solver and island flag, and `rne_postconstraint`,
  `implicit_muscle_velocity`, `warmstart_writeback`, `motor_envelope` and the periodic SPH advance name their condition.
- The lint step enforces every selected rule except line length (E501) and import order (I001).
- On the simulator and trainium, `scene.build` refuses an MPM (`MpmElastic`), SPH or elastic FEM scene whose step
  cannot fit the one SBUF partition (212,984 bytes) each environment has there. The `ns.errors.SceneError` gives the
  sizes, the bytes they need and how to shrink the scene. Before, MPM only warned, and SPH and FEM failed later inside
  the kernel builder with `CapacityError`. cpu has no such limit and builds as before. The builders replay the tiles of
  each step kernel, so the counts are exact, not lower bounds:
  - MPM: the largest working set of one stage of the step, about 490 bytes per particle on a small grid and about 132
    per grid node on a large one; at most 434 particles fit on the smallest grid. Checked in `numerics` and `build`,
    the same count the kernel build refuses on. A larger scene takes the wide step over 128 partitions, with one
    brick or several, or the streamed step (see Added), and is refused only beyond them. `MpmLiquid`, `MpmPlastic`
    and `MpmSand` run on the host on the simulator and are not checked; the force-free mpm-rigid link still only warns.
  - SPH: the particles, every particle pair, every boundary pair and the step's temporaries, also for coupled
    (`couple=`) scenes. At most 32 particles fit without boundary samples (31 on trainium); the message says how many
    fit with the scene's samples. A scene whose step would unroll more than 1,000,000 instructions is refused too.
    A larger uncoupled scene takes the cell-sorted step (see Added); a coupled one is refused.
  - FEM: 492 bytes per tetrahedron and 128 per node on the simulator, 372 per tetrahedron on trainium (the on-chip
    memory the step kernels declare): about 380 and 550 tetrahedra for a bar in one partition. A larger elastic mesh
    takes the wide path, and a still larger one without `attach=` the streamed path (see Added); `scene.build` refuses
    one beyond them, and on trainium one beyond one partition with `attach=`. On the simulator a `FemPlastic` or
    `FemViscoelastic` mesh whose history tables alone pass one partition (204 bytes per tetrahedron, 48 per node) is
    refused; before, the builder said the history advance ran on the host there.
- The MPM step on the simulator and trainium (`mpm_step_entry`, also behind `mpm_resident`) needs far less on-chip
  memory per environment, with the same results: it loads each field when a stage needs it, copies each output out when
  it is final, copies `affine` and `plastic_ratio` from input to output off chip, and no longer takes `env_id`,
  `particle_id`, `bulk_modulus`, `viscosity` or `volume_ratio` as kernel inputs (`kernel.input_names`). On grids of
  more than 64 nodes the deposit and (without fibers) force node sums run as runtime loops, so the program no longer
  grows with the grid. The device jelly of `examples/mpm/jelly_on_ground.py` needs 85,820 bytes per environment.
- The elastic FEM step on the simulator and trainium (`fem_step_entry`, `fem_resident`) frees each table after its last
  use and copies each output out as soon as it is final, with the same results; the beam of `examples/fem/beam.py`
  declares 104,832 bytes per environment on the simulator, not 191,680. `fem_step_entry.emit` now takes a keyword
  `out=` that receives each output, and returns `None`. The non-finite checks of `fem_mass_load` and
  `fem_viscous_force` take a few instructions per field instead of one per row.
- `ns.shards()` with no count places a trainium batch on the cores of one chip (8 at LNC=1, 4 at LNC=2, or every
  visible core when fewer are visible). Before, it asked for every visible core, which a host with more than one
  visible chip refused. An explicit count is used as given, and one outside one visible chip is still refused.
- `examples/mpm/jelly_on_ground.py` and `examples/sph/liquid_in_box.py` run on cpu, the simulator and trainium, with a
  smaller default scene on the two devices so that it fits one partition: the jelly at 0.04 m (125 particles on a
  7 x 7 x 9 node grid), the liquid as 8 particles in a small box (`--scene small`; `--scene full` is the cpu scene).
  `examples/usd/usd_import.py` gives its SPH liquid no container on those devices.
  `examples/coupling/liquid_and_ball.py` runs on cpu only: its pool needs about 49 MB per environment on the devices.
  `examples/mpm/jelly_on_ground.py --large` and `--huge` and `examples/sph/liquid_in_box.py --scene large` are the
  larger device scenes (see Added).
- `ns.Sim` and `Scene.build` refuse a model timestep that is zero, negative or not finite, with
  `ns.errors.InvalidArgumentError` (`SceneError` from `Scene.build`). `dtype=None` means the documented float32; before,
  it gave float64 on cpu.
- `sim.query`, `sim.tool` and `sim.configure` raise `ns.errors.OptionsError` for an unknown operator name, with the
  close names. Before, they raised `ns.ops.MissingOperator`. `sim.entity(3)` and other names that are not strings raise
  `ns.errors.InvalidTypeError` (before, `UnknownNameError`). `sim.read` with a list of names says to pass each name as
  its own argument. Entity setters raise `ShapeError` for a ragged sequence and `InvalidTypeError` for values that are
  not numbers.
- The cpu state archives (`state_archive`, `archive_shards` and the control checkpoints) hold integration state only.
  They refuse, on save and on restore, a Sim with attached topics that keep per-row state (randomize, cloth, FEM,
  actuator history, sensor clocks and others) and point to `sim.save` and `sim.restore`. Before, the file silently
  left that state out, and a restore mixed two moments.
- Non-convex meshes (contact `Options(nonconvex=...)`): the seam comparisons are limited to 4,096 and counted when the
  model is built; the error names the mesh. A mesh that cannot be decomposed raises an error that names it.
  `Scene.build` raises both as `SceneError`. Before, the limit failed at the first step with no context.
- Sensor operators in a scene take short names, as `sim.sensor` does; an ambiguous short name is refused with the
  matches.
- A term listed twice is refused at attach in three places: a render term (before, the earlier copies lost their
  lights), a stateful cable term (before, it ran twice in a step) and a rigid load term.
- A term given as one string or one `ns.ops.Use`, as in `terms="x"`, is refused in every topic before any topic
  attaches, with `OptionsError` and the hint to write `terms=("x",)`. Before, cloth and sph, among others, read the
  string letter by letter. A term item of the wrong type raises `InvalidTypeError`.
- Cable and cloth `attach=` refuse a mocap body and a body welded under one (their tether damping was wrong). PBD
  `attach=` refuses a free body that carries other bodies (the result was silently wrong). An FEM node tied to a body
  welded under a mocap body gets the mocap link stiffness and damping, as the step already treated it.
- `ns.render.Options` with `projector_light`: on the simulator the projector maps and shading run on the host; trainium
  refuses the term with the reason. Before, the simulator failed with `CapacityError`.
- `ns.sph.SortedConfig(pair_outputs=True)` runs on cpu only; the simulator and trainium refuse it at attach. Before, it
  failed at the first step.
- `ns.GymBatch` without an `observation` callback needs `qpos` and `qvel` in `fields`.
- New input checks refuse values that used to run silently or fail late, each with a clear error:
  - Options values, at attach, in sph, render, cable, cloth, pbd, fem, sensors and actuation: values that overflow
    float32, are not finite, or have the wrong type or shape. The message names the field and the value. Before,
    they failed at the first step or were cut short (pbd float counts, extra `pbd_multirate` periods);
    `pbd_multirate` now takes exactly one period and one phase per group.
  - Coupling: `Link` arrays with unknown or missing names, Options fields given as arrays (trainium dropped some of
    them), temperature column counts and slider values, at attach, naming the pair.
  - Rigid: contact material tables (restitution outside [0, 1], NaN), body records (negative mass, NaN, inertia that
    is not physical), solver `iterations` (not a nonnegative integer), written `tgs_distance_body` ids, and a
    `ns.randomize` restore from a wrong file. A symmetric (3, 3) payload inertia on a Sim with three rows is refused as
    ambiguous.
  - Sensors and queries: body ids in the sensor queries and views (`-1` read the last body), `contact_wrench_view`
    ids and sensors-schedule writes that broadcast or cast.
  - FEM: a negative or non-finite `dt`; a `dt` that differs between the nodes of one environment for terms, step options
    and queries; a FEM `dt` other than the model timestep on the fem-pbd and mpm-fem links; `fem_stress_recovery`
    with `owner` and no weights (weights must be barycentric); a `partitions` that is not None or a divisor of 128,
    on cpu too (before, cpu dropped it).
  - SPH: a negative or non-finite `dt` (0 pauses an environment); `sph_multiscale_probe` on a field that is not per
    particle.
  - MPM: active particles with negative or non-finite mass, volume or moduli, at attach and on write. The stage
    fields `force_terms`, `velocity_terms` and `particle_terms` follow the terms rules, and their constants are
    range-checked at attach.
  - Cloth: at attach, `dt = 0` or a per-node `dt` for the strain limit, implicit integrator and thermal terms; on
    `Solver.write`, a wrongly shaped optional field.
  - Render: material ids and decal values, at attach and on write. At attach: decal and light-profile tables,
    `two_sided`, texture sequences and anisotropic textures that overflow float32 or have the wrong dtype (integer
    texture-sequence layers must be `uint8`), and an `exposure`, `light_size` or `shadow_bias` that overflows float32.
    Before, they rendered wrong with no error.
- The state fields `actuator_multirate_activation_time`, `_next_sample` and `_cursor` are `uint64`, not `int32`, so the
  clock does not wrap; `Options(initial=...)` takes and `read()` returns `uint64` arrays. An `implicit_pd_sample_hold`
  clock that would pass the `int32` range now raises `ValueError` instead of wrapping.
- `ns.Sim(..., options=...)` and `ns.GymBatch(..., options=...)` take one Options, a list or tuple of them, or None,
  like `ns.Scene`; other values raise `InvalidTypeError`. `GymBatch` also checks the types of its fields, callbacks
  and seed. An Options class passed in place of an instance, or a solver handle, raises `InvalidTypeError` or
  `OptionsError` and leaves the Sim usable; before, it gave a bare `TypeError` or `AttributeError`.
- `EpisodeCheckpoint` refuses a `GymBatch` built with autoreset, which made it track the wrong episode; build the
  batch with `autoreset=False`.
- `sim.configure` refuses a new `body_id` or `group_id` for `impulse_envelope` and `correlated_external_load` that
  changes the size of the term history; attach the term again instead. It also refuses changes to the constants that
  name the history slots of more PBD terms, among them `pbd_chain_collapse`, `pbd_mass_ports` and
  `pbd_mass_transfer`.
- A cable or cable-rigid `write(target=...)` row that holds a NaN or an Inf while its last commit is finite is refused
  with a `ValueError` that names the environments, on every device; trainium no longer swaps it silently for the last
  bound target.
- These models are refused when the Sim is made, with a message that names the bad tendon, asset or value; before,
  the first step refused them or they ran with wrong results:
  - with the `implicitfast` integrator: fluid forces (`density` or `viscosity` above 0) unless the spring and damper
    passive forces are both disabled, and damped slack cables or plastic tendons, also when
    `ns.rigid.Options(integrator="implicitfast")` is attached to an engine Model;
  - a tendon wrap chain with geoms that are not cylinders;
  - a tendon spring range with lower above upper, as MuJoCo's compiler refuses it (`InvalidArgumentError`); before,
    the devices disagreed on which end wins;
  - a height field with NaN or Inf heights (`ValueError` that names the asset, row and column); before, it lost
    contacts silently;
  - a timestep that rounds to 0 or to Inf in the Sim dtype.
- More inputs are refused with a message that names the field, instead of a bare error, a later crash or a silently
  wrong result:
  - Actuation: `Chambers` values that are not finite or overflow float32; `body=[3]` on a single-body task-space PD
    law; a `bodies` that is not 1-D on a multi-body PD law. The constants of 42 drive-chain inserts are checked at
    attach, with an `OptionsError` that names the insert and the constant. Before, `pneumatic_drive` and
    `winding_implicit_thermal` gave zero force or torque with no error, and others crashed at the first step.
  - Term constants, in every topic, at attach and in `sim.configure`: NaN or negative seeds, seeds of the wrong
    shape, malformed tables, the shapes of cable term constants and the `sph_fem_permeation` permeability. The
    message names the topic, term, constant and row. Before, the check ran at the first step and gave a raw numpy,
    `IndexError` or `len()` error.
  - Cable controls and `target`: at attach, on every `write` and on the cable-rigid link, on every device, before
    anything is bound. Before, a NaN stiffness, a negative damping, an unknown name or `min_length` above
    `max_length` went into the step, and a missing arc gave a raw `KeyError`. `max_length=inf` now works on cpu too.
  - Sensors and randomize: `observation_noise` and `observation_decimator` parameters and `ns.randomize` ranges that
    overflow the Sim dtype; a `contact_wrench_view` `reference` that is not one finite world point per body pair,
    shaped (Q, 3) or (nenv, Q, 3).
  - PBD: a term that keeps state listed twice; `pbd_mass_ports` nodes and `pbd_chain_collapse` chains out of range;
    active volume cells with a non-finite rest volume or strength.
  - USD: a rigid prim nested inside a `Mesh`, `TetMesh`, `Points` or `BasisCurves` prim raises
    `UnsupportedModelError` that names its path; before, it was dropped silently.
- Restart tools refuse a checkpoint of the wrong kind with a `ValueError` that names what they expect: `tgs_restart`,
  `maximal_joint_restart`, `loop_edge_restart`, `closed_loop_restore`, `pbd_restart`, `cloth_restart`, `sph_restart`,
  `sleep_restart`, `pbd_rigid_restore` and `mpm_rigid_restore`. Before, they raised `TypeError`, `KeyError` or
  `AttributeError`. `tgs_restart` also refuses an archive of another batch size or dtype, and names both.
- The examples refuse `--nenv 0`, a negative `--steps` and a non-finite or negative `--delay` with a usage error.
- When a step fails part way, the error carries a note naming the failing step and the terms that already wrote.
- Cloth refuses, at attach or on `write`, a before or after term that keeps state listed twice, moisture `adjacency`
  face ids out of range, a free-axis field whose length does not match its constant, out-of-range zip, stitch, water
  and gas values, and a moisture mass that leaves a free node massless.
- `ns.usd.load(dtype=...)` follows `ns.Sim`: None means float32, and other types raise `InvalidTypeError`.

### Removed

- The operators `cloth_tear_heat`, `fem_interface_split`, `cable_rigid_restore` and `cable_coupling_reset_scope`.
- Operators that no simulation, query or tool could reach, most of them in io and runtime. io keeps save and restore,
  environment clones, reset samplers, randomisation and the USD import.
- `examples/pathtrace_demo.py`: use `examples/render/pathtrace_room.py` or `examples/render/pathtrace_materials.py`.

### Fixed

- The quick start's hand (`ns.asset("arm")` with `kp=50`, `kv=5`) reached NaN at step 8 on cpu. Root cause: the
  servo damping `-kv * qdot` was stepped by the Euler integrator, which MuJoCo integrates explicitly for actuators;
  with finger inertia about 2e-4 kg m^2 and `dt=0.002`, `kv * dt` is 50 times the inertia, far past the explicit
  limit of 2. The engine matched `mj_step` to 1e-9 the whole way; MuJoCo only looked stable because `mj_step`
  resets the state when `qacc` blows up. `Scene.build` now uses `implicitfast` for a scene made without a source
  and without `integrator=` once `add_robot` gives velocity gains (not with `ns.rigid.Options(integrator=...)` or a
  deformable body; when implicitfast cannot run the model, Euler with a warning). Tests step the quick start scene
  100 steps on cpu, and light links on cpu and in the NKI simulator, against `mj_step` with the reference `step`
  tolerances.
- `mpm_mixed_boundary` and `mpm_periodic_transfer`: the reference wraps a periodic coordinate with the kernel's
  float32 operations in the kernel's order (a count of periods floored from the product with the rounded reciprocal
  of the period, the remainder `x - turns * period` with that product rounded, a period back either way, the seam
  folded to 0), instead of the exact remainder of `np.remainder` / `np.divmod`. With a spacing that is not a float32
  number the two can differ by a whole period at a seam: spacing (0.1, 0.3, 0.7), 7 x 5 x 3 nodes, all axes
  periodic, a face several periods out lies within an ulp of the rounded product turns * period, where the exact
  remainder is the period minus an ulp (0.7 - 6e-8) and the kernel's 0. The old reference left 207 of 2322 periodic
  coordinates a period from the NKI simulator's (crossing counts one apart in `mpm_periodic_transfer`,
  `weight_gradient` at 5.6 times its tolerance in `mpm_mixed_boundary`); spacing (0.2, 0.6, 1.3) the same. Now the
  reference, the simulator and trn2 wrap these inputs bit for bit alike; interior particles keep their bits. New
  seam cases with those spacings, and two mixed-boundary transfer cases at a fifth of the lengths (spacing 0.1 on
  x). In one of them a particle's exact path ends on a seam and the simulator samples the constant velocity 0.2 as
  0.19999999 where the reference and trn2 give 0.20000002, so the simulator stops 1.5e-8 inside the face and the
  reference wraps it to the origin; off the chip the comparison reads such a pair at the reference's image only
  when both lie within the position tolerance of a face, and on trn2, where the position is the reference's bit for
  bit, it compares without that reading. Both statuses stay "chip".
- `sph_mpm_heat_exchange` on `"simulator"` ran half of its row on the host: the coupling wrapper formed the node
  capacity and temperature and gathered the node heat back to the MPM particles with
  `ops.reference('mpm_heat_transfer')` on every device, and only the exchange itself went to `ops.run` with the
  Sim's device. Both `mpm_heat_transfer` calls now go through `ops.run(..., device=device)` like the exchange, so on
  the simulator the row builds the `mpm_heat_transfer` kernel twice per set of environments sharing a grid and
  never calls its reference (`test_sph_mpm_heat_exchange_grid_on_simulator`, which also compares the written
  temperatures with the cpu row within 16 float32 eps of 1 + |value|). The chip file reruns that test with every
  launch on a trn2 core. On `"trainium"` the term stays refused at attach, as every joined-link term is, and terms
  run outside the step's plan, so `Sim.last_run()` holds no record of them on any device. Status stays `"chip"`.
  The PBD unit scene alone (no MPM, no term) departs from cpu by the same amount on the simulator and on a trn2
  chip: PBD velocity 0.163, 93.3, 312.2 and 71.4 bounds off after steps 1 to 4 (largest |difference| 1.5e-5,
  8.4e-3, 3.2e-3, 2.1e-3 m/s, all in environment 1), with the chip within 5.6e-9 m/s (0.003 bounds) of the
  simulator over those steps; not fixed here.
- `narrowphase_sphere_ellipsoid` and `narrowphase_capsule_ellipsoid` on `"trainium"` (status `simulator` -> `chip`):
  the GJK and EPA loops of the ellipsoid pairs seed their inverse square roots and reciprocals with the values the
  NKI simulator's tables give, NumPy's `1 / np.sqrt(x)` and `1 / x` (a GpSimd square root corrected by its exact
  residual, then the Vector reciprocal), instead of the Scalar-engine tables. On smooth surfaces these loops stop
  where float32 can no longer resolve the support points, so an ulp in a normalization moves the contact: with the
  trn2 tables the capsule-ellipsoid margin contact was 2.88e-5 off in position (4.2e-4 in normal) and the
  sphere-ellipsoid near-surface normal 2.06e-5 off, where the checks allow 2e-5. Now the chip matches the simulator
  to 6e-8 on those cases (the sphere's bit for bit), 1.28e-5 and 4.6e-6 from the reference. Simulator results are
  unchanged.
- `mpm_periodic_transfer` wraps a coordinate a fraction of an ulp below a periodic face the same way in the
  reference, the NKI simulator and on `"trainium"`: onto the face, with no turn. Before, the reference put it on the
  opposite face with one turn down (`np.float32(-1e-9) % 3` is 3, the period itself) and the kernel left it outside
  the domain, unwrapped, so the two disagreed by a whole period. Interior particles keep their bits. The operator's
  status is now "chip": its simulator cases pass on trn2, the history case included. That case had failed because a
  particle lands exactly on the z seam in exact arithmetic and the chip's fitted velocity is 1 ulp from the
  reference's (-0.68750006 against -0.68749994), so they wrap it to opposite faces with crossing counts -3 and -2;
  the comparison now reads the chip position at the reference's image (2.4e-7 apart) instead of a period apart,
  and accepts a crossing difference of one only where both positions lie within the position tolerance of a face
  (a kernel that left a particle a period outside the domain with a compensating count would pass otherwise). A
  new case puts particles on, one ulp beside and several periods out of every face; the chip matches the reference
  bit for bit there.
- `mpm_mixed_boundary` wraps a particle a fraction of an ulp below a periodic face onto that face, 0, in the
  reference, the NKI simulator and on `"trainium"`. The reference wrapped with `np.remainder`, which rounds such a
  remainder to the period itself, so it left the particle on the opposite face, outside [0, period), a whole
  period from the kernel (104 of 1548 periodic coordinates of a measured seam case, ratio 3.1e5, on trn2 and in
  the simulator alike). The kernel corrected that case, but a subnormal displacement (-2**-149 below a face at 0)
  has a quotient that underflows to -0, so it added one period back and also left the particle at the period, on
  trn2 and in the simulator. Both now fold a remainder equal to the period to 0; interior particles keep their
  bits. New cases put particles on, one ulp beside and several periods out of every face, and a subnormal distance
  below a face; the chip matches the reference bit for bit there. The status stays "chip".
- `mpm_mixed_boundary` also keeps a wrapped particle off the upper face when the origin plus its remainder rounds
  there: with origin 2 and period 1.5, a particle one ulp below 2 has the remainder 1.5 - 2**-23, inside, but
  2 + (1.5 - 2**-23) is 3.5, the upper face. The reference, the NKI simulator and trn2 all stored it there (155 of
  2322 periodic coordinates of a seam case with origin (2, 6, 2.5), every axis). That is the seam, so the particle
  now goes on the lower face, the origin. A new seam case with that origin fails on the previous kernel and on the
  previous reference; the chip matches the reference bit for bit there.
- `joint_state_delta` on `"trainium"`: the velocity divides with `prim_recip.emit_div_rounded`, so -14 / 2 reads -7.
  Before, the chip gave -6.9999995.
- `narrowphase_capsule_capsule` on `"trainium"`: the closest-point weights divide as the reference does. Before, two
  capsules crossing at their centres got a contact normal along a rounding error (0.5 / 1 read 0.49999997) instead of
  the cross product of their axes. `narrowphase_hfield_capsule` shares the weights.
- Newton solves on `"trainium"`: when a Newton solve or the fused constraint solve does not fit in SBUF with the line
  search's rows without friction loss in one piece, it is rebuilt with those rows in 24-row pieces (same values, more
  ops) instead of refusing the build, which sent a fused step back to separate segments.
- `cg_accepted_residual` and `cg_history_direction` on `"trainium"`: a kernel with a single output returns it in a
  1-tuple, as in the simulator.
- `drive_dc_bus`, `drive_power_window` and `power_group_batch` on `"trainium"`: their divisions land on the
  float32 quotient (new `prim_recip.emit_div_rounded`, one residual correction after `emit_div`). Before, the chip
  gave 8.999999 for an exact 9, and a power budget of exactly 2 came out 1.9999999, so a request of 2 was flagged
  as limited.
- `drive_smooth_allocation` on `"trainium"`: a force clipped to a zero bound has the bound's sign, as `np.clip`
  gives. Before, the chip returned -0 where the bound was +0.
- A standalone kernel launched on `"trainium"` (`runtime.executor.using('trn')`) whose function returns a 1-tuple
  (`pyramid_slot_row_ranges`, `pyramid_slot_friction`) returns a 1-tuple there too, as the simulator does. Before,
  the device returned the bare array and callers that unpack the tuple failed.
- A kernel called by name on `"trainium"` (`ns.ops.run(..., device="trainium")`, `runtime.executor.using('trn')`)
  returns each output in the shape the kernel declares, as the simulator does. Before, the outputs came back with
  their trailing axes merged (`(128, 33)` for a `(128, 1, 3, 11)` tile), and callers that index the tile failed.
- Compiling a kernel whose SBUF tiles sit on fewer than 128 partitions (`observation_stats` keeps channels on the
  partition axis) no longer stops with `Unexpected SB allocation`; such a tile counts its address range in the
  bytes-per-partition total like a full-height one.
- `render_pick` on `"trainium"` finds instances whose shared layer bits are only bit 31. The mask gated a copy as
  its raw bits, which a NeuronCore reads as -0.0, so false; it is now a 0/1 value first. The simulator result is
  unchanged.
- A standalone kernel launched on `"trainium"` (`runtime.executor.using("trn")`) returns each output in the shape
  the kernel declared, as the simulator does. Before, it had the merged axes the compiled program reports
  (`(128, 12)` for a `(128, 1, 4, 3)` tile).
- TGS (`ns.solver.Options(method="tgs")`) applies the frame's smooth forces on `"simulator"` and `"trainium"`: the
  `tgs_integrated_solve` kernel and the resident plan start their sweeps from the entry velocity plus
  `timestep * qacc_smooth`, as the `"cpu"` solve does. Before, a falling box kept zero velocity there. With
  `load_steps` (trainium) the start velocity leaves out the `xfrc_applied` part of `qacc_smooth`, so the wrench
  counts once, at the load substeps.
- The MPM grid update gives a node at or below a mass floor no force (its velocity is its momentum over its mass,
  plus gravity), on every device. A node at
  the edge of a particle's stencil got a vanishing mass but the full stress force, so its velocity grew without
  bound: a block whose particles sat on grid nodes reached about 1e19 m/s within 50 steps. `scene.build` declares
  the floor as the numeric `mpm_mass_floor`, `(dt / h)^2 max(V_p M_p)` with `M` the P-wave modulus: four times the
  mass below which the explicit step cannot hold a node driven by one particle. A model without it keeps the old
  rule (every node with mass takes its force). See "Nearly empty grid nodes" in `docs/topics/mpm.md`.
- Installing the `simulator` or `trn` extra can no longer pick up the placeholder packages of the same names on PyPI.
- One diverged environment no longer stops the batch, writes NaN into healthy rows or puts NaN loads on bodies in
  the places below. The bad row is held: it keeps what the step left, takes and gives no load, and the other rows
  step as they would alone. `sim.reset` recovers it. Finite inputs give the same results as before.
  - Coupling links: the cable-rigid link (a NaN body pose included) and its slider under a centre-of-mass pass, the
    joined cable terms, every carried link (the cable-pbd link and its anchor variant, `Link("fem", "cloth", "cable")`,
    `Link("mpm"|"sph", "cable", "rigid")`, and nine more such as sph-fem, sph-fem-rigid, sph-mpm-rigid and the
    cloth-pbd anchor), the pbd-fem link, the cloth-rigid and fem-rigid links, the sph-rigid, mpm-rigid and pbd-rigid
    links (a NaN kept pbd-rigid link multiplier included) and the cloth-pbd binding.
    `sim.solver("coupling").diverged()` names the held rows. A held pbd-rigid row reads -1 for its claimed slot, and a
    held mpm-rigid row shows no contact points. On trainium the sph-rigid, mpm-rigid and pbd-rigid programs hold such
    a row as cpu does. The cloth-rigid and fem-rigid programs hold a row whose body pose is not finite; a row whose
    cloth or FEM state diverged keeps stepping there but puts no non-finite load on its bodies. Node sets of a wrong
    shape are refused at attach.
  - Joined and heat terms: `mpm_sph_heat`, `cloth_pbd_heat`, `mpm_pbd_attachment`, `mpm_pbd_exchange`,
    `mpm_pbd_heat`, `fem_pbd_heat`, `fem_pbd_binding`, `fem_cloth_coupling`, `mpm_fem_heat_exchange`,
    `mpm_fem_surface_heat`, `sph_fem_heat_exchange`, `sph_fem_permeation`, `sph_mpm_heat_exchange`, `sph_cloth_heat`,
    `sph_porous_cloth`, `cloth_rigid_heat`, `fem_rigid_heat`, `pbd_rigid_heat`, `cable_rigid_heat`, `cable_pbd_heat`,
    `rigid_cloth_cable_heat`, `cloth_cable_eyelet`, `mpm_cable_exchange` and `mpm_cable_heat`. A single non-finite SPH
    or MPM particle is left out of the exchange on its own.
  - PBD: `pbd_thermal_strain`, `pbd_bilayer_curvature`, `pbd_weave_lock`, `pbd_woven_response`,
    `pbd_velocity_tangent`, the cluster, frame, momentum, region-twist and inertia-shape terms (before, a
    `LinAlgError`), `pbd_axial_relaxation`, `pbd_surface_slider`, `pbd_volume_relaxation`, `pbd_crease_strip`,
    `pbd_travelling_mass`, `pbd_gas_cavity`, `pbd_chamber_valves`, `pbd_anchor_budget`, `pbd_mass_ports`,
    `pbd_mass_transfer` and `pbd_chain_collapse`. In the mixed, angle and area steps a NaN node no longer moves fixed
    or padding neighbours through rows that are not solved, on the reference and the device.
  - FEM: every FEM before and after load and heat term, among them `fem_hydrostatic_face`, `fem_thermoelastic_work`,
    `fem_volume_heat`, `fem_surface_radiation` and `fem_surface_convection`, and the history advance of the FEM step.
    Under `fem_phase_enthalpy` a held row reads a NaN temperature. In `fem_interface_tie` a collapsed live tie
    triangle gives no tie force for that step.
  - MPM: `mpm_return_energy_limit`, `mpm_porous_region` and the heat terms `mpm_phase_enthalpy`,
    `mpm_convective_heat`, `mpm_thermal_subcycle`, `mpm_combined_heat_boundary`, `mpm_thermal_boundary`,
    `mpm_moving_heat` and `mpm_source_boundary_path`. In the heat terms a single non-finite particle is left out on
    its own and keeps its state.
  - Cloth: a chamber whose cooling exceeds its stored energy, and the seam damage term, which now adds no damage on a
    NaN trial force.
  - Sensors and render: `imu_specific_force`, `view_imu_preintegration`, `joint_load_envelope`, `view_joint_margins`
    and cascade shadow maps (a held row keeps the ray-traced visibility of the light).
  - Actuation and solvers: `implicit_pd_ball` on cpu, `action_slew_profile`, batched TGS and PGS body records with a
    NaN inertia, and `sim.tool("tgs_restart")` save and restore.
- On the simulator and trainium a diverged row stays NaN, as in the reference, instead of looking finite: the actuator
  activation clamp of the Euler, implicit and fused steps, the maximal-joint warm start, the TGS normal impulse and
  the CG warm-start choice no longer turn NaN into a bound or 0, and the line search passes Inf and NaN through
  instead of freezing `qacc`.
- Index reads on the device stay inside their environment: the GJK and EPA gathers read 0 for a "not found" index,
  and `contact_sensor_gather` reads the zero row for an index out of range. Before, the first was undefined on the
  chip and the second could read another environment's rows.
- MPM heat transfer and `mpm_directional_heat` leave out a non-finite particle, on the reference and the device.
  Before, one NaN particle made all its neighbour nodes NaN, even with zero conductance, or counted in the
  directional heat and spread heat that is not physical.
- Render: a subnormal raster determinant counts as degenerate and non-finite depth keys are dropped, so the tile
  ranking no longer breaks. `light_miss` reads a NaN or zero ray direction as straight up on every device, and the
  environment light guards NaN texel coordinates.
- The implicit integrator in float32 used a tendon actuator-force clamp tolerance of 1e-10, which rounds to zero, so
  a clamped total was treated as unclamped. Float32 now uses 1e-5, on the host and in the kernel; float64 is
  unchanged.
- `pd_law="pd_constraint_projection"` no longer treats contact rows as equality rows: the row mask comes from the
  model's fixed layout, not the stored row type.
- `sim.restore`, `sim.set_state`, `sim.fork`, `ns.load`, `sim.warmup()`, `restore_state` and `restore_shards` give the
  restored rows the constraint row keys (`efc_type`, `efc_id`) a reset gives. Before, the keys stayed 0, so the cone
  step and the PGS clutches read the wrong keys after a restore.
- `sim.tool("tgs_restart")`: a failed restore leaves the Sim as it was, accounting included; a restore uses the
  per-environment centre of mass of body records; the reassembly check allows rounding only, so a spinning
  off-centre body restores.
- On trainium, `sim.forward()` on state placed with `envs_per_partition` above 1 keeps the status flags and overflow
  counters. Before, it reset them to zero.
- A Sim with zero environments steps on trainium with `envs_per_partition` above 1, and the CG cone step runs with
  `nenv=0` on the simulator.
- EPA in the capsule-cylinder and height-field-capsule pairs stops at 1,000 steps, like the other pairs. Before, a
  larger `ccd_iterations` failed the kernel build.
- The fem-rigid link accepts rows with different frame counts, so a partial `sim.reset` no longer breaks the next
  step.
- `ns.randomize.material` and path-trace materials reach the right convex pieces on non-convex Sims; before, MJCF geom
  ids were read as piece ids.
- Scene: a failed `Scene.build` unbinds its entities, cameras and deformables, so the build can be retried; a camera
  missing from the compiled model raises `SceneError`; a failed compile keeps the source keyframes unless a copy
  without them compiles. `add_robot(kp=...)` and `drone_spec` point sensors and custom tuples that name a replaced
  actuator at the new one (or refuse the tuple), and `add_robot(world=False)` keeps world elements a tuple names.
  `Scene(path).to_xml()` writes absolute asset paths, as documented.
- Gym: a failed `GymBatch` or `GymStep` build takes its Options back out of the Scene, and `gym_action` works on
  trainium.
- Randomize: `persist=True` no longer persists an earlier `persist=False` draw on another body. `sim.reset` with
  `on_reset=True` checks the new draw first and raises before any value changes.
- `imu_specific_force` accepts a `mount_quat` typed to four digits.
- `ns.ops.run` on an empty Data batch gives the same result on trainium as on the simulator.
- `stepping_stones` terrain works at every grid spacing: on a coarse grid the stone and gap sizes are scaled up
  together.
- `implicitfast` accepts undamped slack cables.
- The USD reader skips plain `Mesh` prims, and raises `UnsupportedModelError` for time samples, transform operations it
  does not read and unread prim types, as documented; before, these raised `InvalidArgumentError`.
- An MPM model built with `mpm_rebucket` runs its first step; a bricked `write` that is refused leaves the state as it
  was.
- `random_uniform` terrain accepts its default `downsample` above `horizontal_scale` 0.8 m; a coarse spacing finer than
  a quarter of the grid spacing is raised to it.
- `ns.render.Options` refuses a non-numeric `exposure` or `light_size`, or a scalar `cascade`, with an error that names
  the field.
- Steps whose kernels use the matrix engine count its 512-byte identity in their on-chip memory bound; a build that does
  not fit is refused with `CapacityError` when it is built, instead of failing on the chip.
- `ns.rigid.Options(body_override=...)`, `ns.randomize.Options` and the `ns.randomize` body functions can move the
  centre of mass of a body the model compiles as simple, or give it off-diagonal inertia: attaching gives the model the
  full mass-matrix layout, so `M` and `qLD` hold the couplings this creates (and more entries than `sim.mjmodel.nC`).
  Before, the mass matrix of such a body stayed diagonal and was wrong.
- `dynamics_query`, `task_effective_mass` and the trainium `inverse_dynamics` follow each environment's body records
  with `Options(body_override=...)` or randomized bodies, and their velocity bias includes the tendon-armature bias of
  spatial tendons, as the step does.
- Load terms `disturbance_event` and `impulse_envelope` run on the simulator; a missing load-term constant is refused at
  attach.
- With body records (`ns.rigid.Options(body_override=...)` or randomized bodies), `sim.query("body_group_momentum")`,
  `sim.query("view_kinetic_partition")` and `sim.query("gravity_energy_view")` read each environment's record mass,
  centre of mass and inertia on every device. Before, they used the model's values and gave wrong results. A record mass
  written between frames now shows in `mass_delta`. Without body records the results do not change.
- The subtree linear velocity and angular momentum sensors (`subtreelinvel`, `subtreeangmom`) use each environment's
  body records with `ns.rigid.Options(body_override=...)` or randomized bodies, on every device. Before, they used the
  model's mass and inertia, and a simulator or trainium Sim with body records refused them.
- Models with the RK4 integrator build the fused step under `ns.substeps(K)` and the other speed settings, in
  `fused_step.footprint` and `fused_step.max_envs_per_partition`, and with `ns.ops.build("fused_step", model)`. Before,
  they failed with a raw unpacking error. An RK4 stage the fused step cannot run raises the documented
  `ns.errors.SettingError` or `ns.errors.UnsupportedSettingError`.
- `resident_rk4_effects` and `rk4_stage_refresh`, called by name on a model with a render chain, no longer fail with
  `AttributeError`; the render passes are not part of the RK4 stages.
- `entity.inverse_kinematics` and `ns.robotics.inverse_kinematics` with `device="trainium"` on a Sim split across cores
  (`ns.shards`) raise `ns.errors.DeviceError` before anything is written. Before, they wrote the candidate pose and then
  failed inside the solve with `UnsupportedSettingError`.
- On trainium, a maximal-body population with no joints (`ns.rigid.Options(maximal=...)` with `joints=()`) raises
  `NotImplementedError` at attach, naming `maximal_free_motion` and saying to use `"cpu"` or `"simulator"`, where it
  runs. Before, it failed inside the resident program with an internal error.
- `sim.tool("maximal_joint_restart")` accepts every joint kind without carried state (for example `point_line`,
  `cylindrical`, `universal`, `axis`, `distance`, and gears matched by body identity); before it took only ball, hinge,
  slider and fixed. It, and `closed_loop_restore`, `loop_edge_restart` and `partition_closed_loop` under
  `Options(loop='wake')`, ignored the joint state the step carries and restored wrong results. They now raise
  `NotImplementedError` naming those fields (screw, rack, `Joint('latch')`, hinge or slider latches, warm start, wake
  and breakable), before any write. `loop='moving'` still works.
- `sim.tool("maximal_shard_layout")` refuses a population with carried joint state with `NotImplementedError` naming the
  fields, instead of an opaque `ValueError`.
- `maximal_loop_step` can be reached by name: `ns.ops.run("maximal_loop_step", graph, data)` on cpu, and `ns.ops.build`
  with `ns.ops.launch` on a device.
- `sim.tool("loop_edge_restart")` no longer crashes on supported loop graphs with active resident tree edges: it takes
  the resident mask and keeps it in the checkpoint.
- `loop_constraint_history` accepts any number of resident joints; before it refused any count other than two.
- Sphere against ellipsoid: on the simulator and trainium, a sphere whose center is within `ccd_tolerance` outside the
  ellipsoid now makes the same deep contact as cpu.
- Capsule-ellipsoid contacts honour the detection margin on every device. Two ellipsoids with a nonzero margin or gap
  are refused on every device, instead of the margin being dropped on cpu. Sphere-ellipsoid contacts on cpu no longer
  fail for a deep center with a margin or a center on the surface.
- Height fields wider than 512 samples work on the simulator and trainium for sphere, capsule, convex and cone
  contacts. Before, the row product exceeded the matrix engine width and the kernel failed validation.
- A cone within one cell of a height field edge no longer gets a contact candidate on device that cpu never makes.
  The contacts themselves were already right.
- With contact `Options(nonconvex=...)`, contact rows inside the step keep the ids of the convex pieces, so normals and
  bodies are right. Ids are mapped to MJCF geom ids only where contacts leave the engine: `sim.read`, pair events,
  wrench, slip and batch views, `contact_report` and `range_scan` hits; `shape_query` takes and returns MJCF geom ids.
  Checkpoint restore, scene reset and the solver tools copy the stored ids, not the mapped ones. An MJCF contact sensor
  may name a split mesh by geom: it matches every piece on every device, and the net-force paths keep one sign for all
  pieces. Before, the model was refused.
- A model built with contact `Options(nonconvex=...)` that uses an unsupported feature raises
  `ns.errors.UnsupportedModelError` with the same hint as any other model, in `Scene.build` too.
- On a nonconvex Sim, cpu collides declared cones as cones, and cone geom ids (`Cone(geom, ...)` and the MJCF numeric
  `neuron_sim_cones`) are MJCF geom ids, also for a carrier after a decomposed mesh; a cone on a decomposed mesh is
  refused.
- `ns.contact.Options(cones=...)` keeps the cones the model declares (MJCF numeric `neuron_sim_cones`).
- With contact `Options(nonconvex=...)`, a material table with one row per MJCF geom is accepted and expanded to one row
  per convex piece. Before, it was refused; a table with one row per piece still works as given.
- A declared cone over a height field searches the field with its own bound, so it no longer misses contacts on fine
  fields.
- With `cone_groups=True`, `sim.reset` restores the constraint row keys, so the next step no longer fails.
- TGS `load_steps` are refused when attached on `"cpu"` and `"simulator"` (they run on `"trainium"` only), instead of
  failing at the first step.
- Solver sleep layout, `sim.tool("tgs_restart", archive=...)`, `pgs_shard_layout` and `noslip_restore` work beside a
  render or texture chain; TGS archives keep `uint32` and `uint64` extension state.
- On trainium with `ns.solver.Options(cone_groups=True)`, `sim.reset` keeps the friction-cone row keys, so
  `sim.tool("cone_shard_layout", ...)` works on reset environments. Before, it failed for every environment that was
  reset.
- `sim.tool("noslip_restart", ...)` no longer refuses every saved frame that has a contact, and
  `sim.tool("noslip_shard_layout", ...)` no longer refuses every active contact. Both now read the blank contact keys
  that `sim.reset` leaves as the layout keys. Keys that are set are still checked.
- The PGS solver (`ns.solver.Options(method="pgs")`) on cpu no longer raises "unsupported active row type" on an active
  tendon limit. It treats a tendon limit like a joint limit, as the simulator and trainium kernel already did. Inputs
  that ran before give the same results.
- `examples/solver/constraints_and_solvers.py` no longer crashes on its CG run: the Newton and CG runs use the model
  with islands off.
- `actuator_multirate_activation` no longer fails on its first step.
- `pd_coupled_antiwindup`, `implicit_pd_energy_budget`, `pd_energy_tank`, `implicit_pd_sample_hold`,
  `implicit_pd_transfer` and `pd_target_shaping` treat actuators in a group the model turns off (`actuatorgroupdisable`)
  as not driven, as `pd_actuator_allocation` already did. Before, they allocated commands to those actuators, wound up
  their integral, or charged energy and kept force state for a force that was then set to zero. Now
  `pd_coupled_antiwindup` gives the command to the actuators that are on and holds the integral of the others, and the
  energy laws charge nothing for a turned-off actuator. This changes physics only for models that turn off actuator
  groups and use these laws; the default path is unchanged.
- `ns.actuation.Options(drive="cam_profile_drive")` applied its efficiencies in the wrong direction. With
  `drive_efficiency` below 1, the shaft got more power than the actuator gave (energy was created), and with
  `regen_efficiency` below 1 a damping actuator lost strength instead of adding drag. Now `drive_efficiency` scales the
  power the actuator gives the shaft, and `regen_efficiency` divides the power the shaft sends back. Physics changes
  only when an efficiency is below 1; the default efficiencies of 1 give the same results as before.
- The `drive_smooth_allocation` insert (`ns.actuation.Options(inserts=...)`) counted actuator gravity compensation
  twice. Now it counts it once, and the unmet load is measured against the law's joint loads without it. This changes
  physics only on models with actuator gravity compensation and gravity on that use this insert.
- `ns.ops.run("implicit_pd_step", model, data, device=...)` works on the simulator and trainium with the same host batch
  as on cpu. Before, trainium failed because the kernel's inputs were never uploaded. On the simulator and trainium, a
  batch missing a port raises `ValueError` naming it, and a float64 batch raises `TypeError`.
  `ns.ops.of_sim("implicit_pd_step", sim)` is now refused; it could never work. Physics does not change.
- `sim.reset()` restores MPM state on cpu and the simulator; shared material tables of the Maxwell-type MPM stress
  models serve every material.
- `ns.ops.run("mpm_cell_resample", ..., device="simulator")` accepts a history with any trailing shape, as the reference
  does.
- `sim.tool("mpm_shard_layout")` maps every MPM advance: host-composition stresses and wide transfer stencils, added
  state fields and the simulation time. Before, these advances were refused or mapped wrong. An extended step whose
  extra ports are not added state fields or `time` is refused with `ValueError`; before, a step that read the last
  step's grid or wrote back a base input such as `particle_mass` was copied silently.
- `sim.tool("mpm_base_restart")` claimed a full checkpoint but silently dropped added fields. It now refuses both
  actions with `ValueError` naming the added fields, and works with the 27- and 216-wide transfer stencils. The
  simulation time is not saved.
- An MPM term given by another accepted spelling (`'mpm.mpm_heat_transfer'`) crashed at the first step. Term names are
  made canonical in `ns.mpm.Options.attach`, and an unknown name fails there with `ValueError`.
- `sim.tool("mpm_scene_layout")` no longer crashes when the frame carries `material_id` (for example with
  `mpm_species_transport` attached).
- SPH inlet births (`sph_open_boundary`, `sph_open_enthalpy`) take the temperature, smoothing length, material and
  material parameters they do not sample from the first valid particle of their environment in the initial state,
  instead of the stale values of the slot they fill. An environment that starts empty needs all four in the samples.
- SPH split, merge, topology transfer, thermal resample, scene layout and open boundaries carry or reset the declared
  per-particle term state; a merge keeps the mixed polymer history; evaporation and sinks leave no term state in removed
  slots. Resident SPH finds its advance on trainium.
- SPH under `advance="periodic"`: `sph_split_merge` merges at the nearest image, `sph_adaptive_support` and
  `sph_volume_sources` use minimum images, and particles placed by `sph_scene_layout` or born at an inlet start with
  zero box crossings. The terms and queries that pair particles without minimum images refuse; `sph_section_flux` and
  `sph_flux_control` refuse and point to `sph_periodic_section`.
- SPH volume sources and sinks (`sph_volume_sources`) and surface evaporation (`sph_surface_evaporation`) carry the
  declared per-particle term state with the mass they add or remove: species mass and enthalpy are conserved, and
  evaporation takes its latent heat out of `enthalpy`. Before, concentration, enthalpy and the other amounts stayed as
  they were. Only runs with declared term state change.
- FEM term state attaches: the fiber control term field is `fiber_ctrl` (the `fem_active_fiber` constant is still
  `ctrl`).
- FEM `Options(nodal="fem_consistent_damping")` steps meshes with free nodes that no valid element touches. Errors and
  the operator catalogue show the step options of FEM and actuation that take constants as `ns.ops.Use(name, ...)`.
- `fem_damping_heat` on the simulator and trainium takes the nodal heat capacity, as the reference does.
- FEM no longer fails to attach to a model with contact pairs. The FEM term sizes are named `nfem_pair`, `nfem_cavity`
  and `nfem_branch`, so they no longer clash with the model's `npair`.
- `Options(advance=ns.ops.Use("fem_thermal_clock", ...))` no longer fails on the simulator. The kernel is launched once
  per distinct density row.
- `sim.configure` refuses, with `ns.errors.OptionsError`, a new constant that would change the size of a FEM term field
  set at attach: the `cavity` of `fem_chamber_heat`, `nodes_a` and `nodes_b` of `fem_open_interface_heat`, and the
  branch tables of `fem_relaxation_heat`. The message says to attach the term again. Before, the next step failed. A new
  value with the same count is still accepted.
- The FEM term `fem_interface_heat` no longer requires `fraction`; leaving it out gives the result of the old default.
  An array that holds exactly two pairs is no longer split into one value per side; it applies to both sides, like any
  other array. A tuple of two values still gives one value per side.
- PBD and cloth bodies from `scene.add_deformable` built from a scaled shape with an explicit `resolution` got a spacing
  of `resolution` times the scale. `resolution` is now a world spacing in metres, as for every other kind. This changes
  physics for those bodies only; `scale=1` or `resolution=None` is unchanged.
- `sim.tool("pbd_restart")` no longer raises `ValueError` when saving an environment the step never advanced (turned off
  with `enabled=`, or before the first step).
- `ns.ops.run("pbd_resident", model, data, device="trainium")` works with the batch of a trainium Sim and builds the
  program `sim.step()` runs. Before, it always failed with "PBD is not enabled", although that error and the docs
  pointed to this call.
- `ns.cable.Options` works on a core install without the kernel toolchain (it refuses cpu as documented), the thermal
  strain's previous temperature starts at the initial temperature, and `cable_dynamic_pulley` accepts `min_length=None`.
- Cable `axial="thermal"` accepts negative `expansion` and `reference_temperature`.
- On trainium, `sim.tool("cable_restart")` did not bring back the saved payout length: the resident handoff overwrote it
  with the committed length. A restored step now starts from the saved length, as on the simulator. The tool also works
  when another topic shares cable field names.
- Cloth-rigid links attach and step on an install without the kernel toolchain (cpu).
- With `cloth_chamber_exchange` and `cloth_seam_vent` attached together, the chamber gas pressure was applied twice on
  every step after the first. The vent now leaves the force to the exchange term. This changes physics for that pair
  only; each term alone is unchanged.
- A cloth step variant named in `terms=` is refused with the whole call that selects it, for example
  `Options(friction_heat=True, stitch='sliding', parameters=..., fields=...)`.
- `sim.tool("cloth_shard_layout")` works on a Sim where another topic shares cloth field names; its copies name the
  batch field (`cloth_position`).
- `ns.cloth.Options(uv=...)` no longer makes the caller's array read-only: it is copied at attach, and every term and
  step variant reads that copy.
- The resident cloth step builds on trainium next to FEM; before, it failed with "unknown field or untyped port:
  position".
- The cloth `cyclic_damage` membrane (`cloth_cyclic_damage`) takes `rate` and `residual` per face, as `(F,)`, `(F, 1)`
  or `(F, 3)`. Before, a per-face value failed with a broadcast error, or on a three-face mesh was used as one value per
  mode. A 1-D array of length three is always per mode; on a three-face mesh give a per-face value as `(F, 1)`.
- SPH-rigid, PBD-rigid and cable-rigid links attach and step on an install without the kernel toolchain (cpu).
- Coupling links that are only joined give the right refusal message.
- `mpm_pbd_exchange` and `mpm_fem_coupling` add the velocity change the exchange gives the grid to each MPM particle.
  Before, they replaced the particle velocity with the gathered grid velocity, which removed the particles' relative and
  rotational motion every step, even far from any PBD point or FEM node. This changes physics for these two opt-in terms
  (cpu only); the default path is unchanged.
- On trainium, the PBD-rigid link lets bodies in environments with `enabled=False` move freely, as on cpu and the
  simulator. Before, they stayed at their step-entry pose. This changes physics on trainium for disabled environments
  only.
- Disabled pbd-rigid rows (`enabled` 0) read the same on every device: zero outputs, -1 for both claimed slots, no load
  and no link history, so a row enabled again does not warm-start from old links. Before, trainium kept the old
  outputs, loads and link history. A held row reads the same way on trainium, and both claimed slots start and reset
  at -1 on every device.
- Writing new pbd-rigid links with `sim.solver("coupling").write(...)` also sets the reset links, on every device. A
  row that `sim.reset` recovers takes the current links with an empty link history; before, it came back with the old
  links. A batch whose rows hold different link tables is refused with a clear error. A held row's kept link history
  follows its link IDs when the links are reordered, and the step and `pbd_rigid_restore` match the kept history to a
  row that has one, not to row 0.
- `ns.coupling.Options` refuses, at attach, the joined terms that write MPM particle position or velocity
  (`mpm_cable_exchange`, `mpm_cloth_exchange`, `mpm_fem_coupling`, `mpm_pbd_attachment`, `mpm_pbd_exchange` and
  `sph_mpm_drag`) on a model with `ns.mpm.Options(fibers=True)`, with `NotImplementedError`. Before, they failed at the
  first step.
- Tactile readings with `capacity` keep the pad's own deepest contacts; other contacts in the scene no longer use up the
  limit.
- `ns.sensors.Options(sensor_clock_randomization=...)` no longer fails on its first step.
- Normal maps of the path tracer bend the right way on mirrored texture islands: each mesh face keeps the handedness of
  its texture coordinates.
- The default path-traced surface no longer returns more light than it receives at grazing angles.
- The path tracer decodes model colours and texture bytes from sRGB before shading, so they show as written.
- The path tracer keeps the background or environment light of a path that misses before its last bounce, and no longer
  samples emitters with an emission texture or an alpha cutout as lights, which biased the image.
- Path tracing meshes with many faces works on the simulator and trainium: the number of mesh tiles is no longer limited
  by on-chip memory, and the hit test visits only the tiles a ray can reach.
- `sim.warmup()` no longer counts its step as a frame step of `Options.pathtrace` with `every=N`, and a forked Sim has
  its own path-traced frame store.
- `camera.render()["rgb"]` maps NaN colours to 0.
- `render_visibility` keeps layer bits 32 to 63 on the simulator and trainium: signed and unsigned 64-bit masks work,
  and float masks raise `TypeError`.
- On trainium, `ns.render.Options(materials=...)` together with frame `terms=` is no longer refused at attach: the frame
  chain keeps the texture chain.
- `ns.ops.run("raster_clip", model, data, intervals)` runs the reference by name; without `intervals` it uses the table
  that `Options(clip=...)` stored. `Options(clip=...)` renders on the host on cpu and simulator and is refused on
  trainium.
- Naming a render step row in `ns.render.Options(terms=...)` gives an error that lists every field the option needs, for
  example `Options(shadow_map='cascade', shadows=..., cascade=...)`. Before, it suggested an `Options` call that was
  itself refused.
- Shadow maps (`ns.render.Options(shadow_map=...)` other than `"ray"`) work on the simulator at the default
  `shadow_size=256`: the shadow step computes the maps with the reference on the host, and the pose, ray and shading
  kernels still run on the simulator. Before, the step failed with `CapacityError`.
- `ray_batch_bindings` and `render_resident_batches` import without the kernel toolchain, as their "host code" catalogue
  rows say; only binding a ray kernel needs `nki`.
- `sim.tool("render_shutter_samples")` returns a `ShutterSamples` record on every device; on the simulator it returned a
  dict.
- The randomize step switch continues exactly after `sim.restore`, `sim.set_state`, `sim.fork` and `ns.load` when
  every row is restored onto itself, and `sim.reset` with a repeated row draws once.
- `sim.restore`, `sim.set_state`, `sim.fork`, `ns.load` and `sim.warmup()` keep a trainium Sim's own cores and packing
  whatever settings are in force, and work on packed state. On the simulator they work inside `ns.envs_per_partition`.
- Indexed resets work on trainium state split across cores (`ns.shards`) and, for a `GymBatch`, on packed state
  (`ns.envs_per_partition`).
- On trainium, `ns.GymBatch` resets (`reset` and autoreset) went around `sim.reset`: declared topic reset values, the
  `ns.randomize` redraw on reset, the reset-stage terms and `sim.reset_counts` were wrong on the chip. They now reset
  the Sim itself on every device, and repeated `env_ids` are accepted on trainium as on cpu. This changes results on
  trainium only.
- `GymStep` resets (`reset`, and autoreset in `step`) went around `sim.reset`: attached topic state carried over,
  `ns.randomize` did not redraw, reset terms did not run and `sim.reset_counts` did not move. They now reset through
  `sim.reset` on every device, as `ns.GymBatch` does. Repeated ids are refused with `ns.errors.InvalidArgumentError` and
  boolean ids with `ns.errors.InvalidTypeError`; on cpu and simulator a failed reset puts the batch and counts back.
- `SceneStep.reset` (`scene_step_extension`) skipped `sim.reset` on trainium, and on cpu it dropped the `ns.randomize`
  redraw and the reset counts. It now resets the Sim itself on every device, so topic state, the redraw, the reset terms
  and `sim.reset_counts` agree across devices. On cpu and simulator a failed host reset or publication puts the whole
  batch back, counts, view and topic state included; before, only part of it was restored.
- `BackendStep.reset` (`backend_step_extension`) went around `sim.reset`, so attached topic state, `ns.randomize` and
  `sim.reset_counts` were not reset. It now resets through `sim.reset` and publishes like `GymStep`, refuses repeated
  ids, puts the host batch back on failure, and still returns its receipt.
- `GymStep`, `SceneStep` and `BackendStep` crashed on a Sim with other topics attached. They now publish batch views
  through `ns.sensors.Options(views=True)`: `GymStep` adds it by itself for a new Sim or an unbuilt Scene, and on a Sim
  built with other topics and no views the three raise `ns.errors.OptionsError` asking for it.
- After `GymStep.step` (`ns.ops.locate("gym_step_extension", "host")`), `sim.last_run()` describes the step it just ran;
  before, it kept the record of an older step. An autoreset rollback puts the earlier record back.
- CPU state archives (`state_archive`) and shard directories (`archive_shards`) hash the same stable description of the
  model's static configuration as `sim.save`. Archives of models without configuration objects are unchanged. A save
  whose static configuration holds a value with no stable description (for example a lock) now raises `ValueError`
  naming it, as `sim.save` already did.
- `RotorModel.torque` and `Drone.rotor_wrench` raise `ShapeError` when the rotor speeds do not have one value per rotor,
  instead of broadcasting them into wrong tables.
- Dynamics queries and inverse dynamics on packed trainium state are refused, instead of reading the wrong batch.
- Packed environments (`ns.envs_per_partition`) accept models with plain extension fields.
- Resident operators called by name, such as `ns.ops.run("cloth_resident", model, data, device="trainium")`, which could
  not build before, build their program from the fields the Sim declared, so a topic's resident plan expands. Next to
  another topic that declares fields of the same name (cloth next to FEM), the run reads and writes the topic's own
  fields; before, it used the wrong names. A root that two declared steps could own raises `ValueError` naming both.
- The queries `group_observation_stats`, `actuator_work_view`, `drive_tracking_view`, `joint_load_envelope` and
  `support_phase_view` run their host reference on `"simulator"` and `"trainium"`, instead of raising
  `DeviceUnavailable`.
- `sim.read` and `sim.fields()` include the declared state of attached topics on cpu and the simulator, as they already
  did on trainium.
- `sim.configure` raises `ns.errors.OptionsError` for a term constant that only seeds term state at attach (for example
  `ctrl` of `fem_active_fiber`), and names the term field to write with `sim.solver(...).write`. Before, the change was
  accepted and had no effect.
- `sim.query` and `sim.tool` on an operator of a package without a step table (io, envs, robotics and others) raise
  `ns.errors.OptionsError` that says how to call it, instead of a raw `AttributeError`.
- `ns.ops.locate("randomization_restart", "host")` finds `save_randomization` and `restore_randomization`.
- `ns.ops.build("payload_randomization", model, capacity=...)` accepts an engine model; before it crashed. A missing or
  bad `capacity` raises `ValueError`.
- `ns.usd.cloth_layout` raises `ns.errors.InvalidArgumentError` for a fixed node or triangle vertex out of range, as
  documented, instead of a bare `IndexError`.
- The operator catalogue's PBD advance rows name the carried fields and the required advance inputs.
- The docstrings of six PD laws that replace actuator forces (`implicit_pd_transfer`, `implicit_pd_energy_budget`,
  `implicit_pd_sample_hold`, `pd_coupled_antiwindup`, `pd_energy_tank` and `pd_target_shaping`) said `qfrc_actuator`
  changes by the transposed actuator moment times the change in force. They now say the new forces go through the
  standard transmission, with the model's tendon and joint force limits and gravity compensation; the
  `pd_actuator_allocation` docstring now names gravity compensation too. Docs only; the results do not change.
- `docs/topics/constraints.md` said contact rows always read key 0 in `sim.read("efc_type", "efc_id")`. With
  `ns.solver.Options(cone_groups=True)` every row, contact slots included, carries its fixed key from the model's row
  layout, and a reset keeps it. The page and the `ns.solver.Options` docstring now say so.
- The docstring of the `contact_wrench_view` reference said `local_force` is the load on geom 1. It is the load geom 1
  exerts on geom 2, as `contact_force` gives it, and the docstring now says so. The results do not change.
- The constraint docs say that `closed_loop_restore`, `loop_edge_restart` and `partition_closed_loop` refuse
  `loop="wake"`, and that `loop_constraint_history` only plans and works with every loop method. Before, they said all
  four refuse.
- The quick start in the `ns.Sim` and package docstrings calls `control_dofs_position(0.3)`; the old
  `control_dofs_position([0.3] * n_dofs)` raised `ShapeError`.
- The `sim.last_run()` docstring and the speed guide said `"execution"` can be `"mixed"` on any device. It is `"mixed"`
  only on trainium; on the simulator a step with host segments reports `"simulator"`, and `"steps"` shows each segment.
- The state guide described the randomness of reset policies wrongly. `JointUniform`, `FreeBody` and `StateBank` draw
  from the counter-based stream on their own channel, `InitialNoise` from a hash of seed, environment, episode and
  joint, and `RigidTransform` draws nothing; all give the same values for the same seed, row and episode on every
  device.
- `docs/guide/state.md`, the `ns.randomize` module and `Options` docstrings and
  `examples/randomize/randomize_and_reset.py` say that `ns.randomize.Options` draws its values on the host (at attach,
  on `sim.reset` and on `sim.solver("randomize").draw`) and that the step program installs them. Before, they said the
  step program drew them.
- The `ns.randomize` docstrings name the error classes the functions really raise (`UnknownNameError`,
  `OutOfRangeError`, `InvalidTypeError` and `InvalidArgumentError`), and `ns.randomize.material` gives the real clamp
  range of `solimp`: impedances and mid-point in [0.0001, 0.9999], width at least 0, power at least 1. The code does not
  change.
- The MPM topic page gives the checkpoint call that works: `sim.tool("mpm_base_restart", action="checkpoint")`, then
  `action="restore", saved=...`. The cable topic page says that `sim.attach(ns.cable.Options(...))` raises on cpu, not
  building the `Options` object.
- The rendering guide said the `raster_clip` kernel is launched with `ns.ops.launch`, which does not take it; it now
  gives `ns.ops.build("raster_clip", model, intervals)` and `kernel.simulate(data)`. It also said the
  `environment_light` term has no kernel form: its kernel `environment_lighting` is called by name with
  `device="simulator"`.
- The rendering docs say what four calls need: `render_pick` and `render_occlusion_hierarchy` need
  `ns.render.Options(lighting=True)` or every result is invalid, `pose_publish_shard_layout` needs `poses`, and
  `render_world_pose` runs on the simulator only. The catalogue rows show the `Options` and the device. The
  `environment_lighting` call by name returns a dict with `diffuse`, `specular`, `rgb` and `hit`, as the docs now say.
- The operator catalogue no longer prints calls that fail. Query and tool rows name their required keywords (for example
  `sim.tool("mpm_base_restart", action=...)`). Host, ports and resident units show `ns.ops.locate(name, "host")`,
  `ns.ops.build` with `ns.ops.launch`, or the trainium call, instead of an `ns.ops.run` that raises. Constraint maximal
  rows give the `ns.rigid.Options(maximal=ns.rigid.MaximalBodies(..., joints=...))` call, the `pathtrace_frames` row
  gives `ns.render.Options(pathtrace=ns.render.PathTrace(every=N))`, and cloth and constraint loop rows name the
  `Options` fields they need.
- The operator catalogue gives calls that attach. Coupling term and variant rows start with their `ns.coupling.Link`,
  and joined links name the topic options attached with them. Cable, cloth, render and coupling rows show the `Options`
  fields they need (cable terms that read slider, wrap or attachment state show `state=...`). Render query and tool rows
  show their keywords, `sim.tool("mpm_fiber_remesh", split=...)` shows that it takes `split=` or `merge=`, kernels with
  no cpu reference show `device="simulator"`, and the `shadow_camera_union`, `shadow_stable_cascades` and
  `shadow_receiver` rows give the call that selects them.
- The operator catalogue lists `lighting_diffuse` as called by name and gives the call; it said the step runs it, but
  the step lights pixels with `material_lighting`.
- The operator catalogue says that `raster_camera_bindings` `build` needs the `nki` package. Before, it claimed to be
  host code only; without `nki` the call raises `ModuleNotFoundError`.
- The catalogue no longer lists `rk4_warmstart_commit` as run by `ns.rigid.Options(integrator="rk4")`: it is a
  standalone program built with `ns.ops.build`, and the RK4 step uses only its warm-start copy.
- The catalogue no longer offers a by-name resident call for `cholesky_resident`, which could not work. It now shows
  `ns.ops.locate("cholesky_resident", "kernel")`; its `build(nv=...)` returns a child plan that only a parent Newton
  solve can feed.
- The catalogue rows of `sph_density_projection` and `sph_divergence` no longer say they are not run by the SPH advance:
  they run inside it with `ns.sph.Options(pressure="dual")`.
- Simulator, compiled and chip tests are skipped, with a reason that names the fix, when a toolchain package is a
  placeholder or too old, instead of failing. A chip test written for trn2 is skipped, with the reason, on a machine
  whose target is unknown or another one, and a test that needs `NEURON_RT_VISIBLE_CORES` is skipped with the reason
  when it is not set.
- Chip tests no longer read a file that exists only on some machines: their reports take the machine facts from
  `NEURON_SIM_IMAGE`, or from the installed packages and the product name of the instance. They stage packed kernels
  (`G` above 1) in the partition-row layout the launcher expects.
- Mesh-mesh and box-mesh face contacts on the simulator and trainium keep repeated points of the clipped face outline
  before they pick the four contacts, as the reference does. Before, an outline with more than four points and two
  equal consecutive points gave different contacts on the device. This changes physics on the device face path only.
- `scene.add_deformable("fem", ..., pin=..., velocity=...)` starts the pinned nodes at rest, as the PBD, cloth and cable
  builders do. Before, a pinned node kept reporting the start velocity, and with material damping it pushed damping
  forces into the free nodes next to it. Only scenes that set both `pin=` and a nonzero `velocity=` change.
- `ns.ops.run("drive_inverse_map", ..., device="simulator")` runs. Before, it failed at once because its kernel bound
  the inputs to a plain namespace instead of a Data object.
- `examples/rigid/falling_shapes.py` builds again: it excludes contact between the box and the cylinder, a pair with no
  contact routine, which made `scene.build` raise `UnsupportedPairError`. The two start 0.9 m apart, so the motion does
  not change.
- `examples/speed/speed_settings.py` runs `ns.shards(2)` instead of `ns.shards()`, which a host with more than one
  visible chip refused before the change to `ns.shards()` above.
- `examples/fem/beam.py` no longer documents a simulator command at a resolution that does not fit; it says to keep the
  default 0.05 on the simulator and trainium.
- The `sim.sensor` docstring said a sensors-topic schedule keeps its delayed readings out of `sensordata`. Each step
  copies the delivered readings back, so `sim.sensor` returns the delayed readings; the docstring now says so.
- The randomisation snippet of `docs/guide/state.md` made two draws on one body, so the second replaced the first. It
  now gives all the quantities of a body in one call, as the "calls never add up" rule requires.
- `docs/known-limits.md` says that every PD law except `implicit_pd_ball` is refused on trainium, and that body records
  (`ns.rigid.Options(body_override=...)`, randomized body mass or inertia) are refused on the simulator and trainium
  when the model has gravity compensation or fluid forces. `docs/concepts.md` and `docs/faq.md` give every phrase of
  `op.verified`.
- `examples/README.md` gives `pytest tests/examples -m "not simulator"` for the cpu runs only: a plain
  `pytest tests/examples` also starts the simulator runs when the simulator extra is installed.
- `sim.restore`, `sim.set_state`, `sim.fork`, `ns.load` and `sim.warmup()` work on a Sim with a render texture chain;
  before, they and the checkpoint header failed on any render chain. A restore keeps the Sim's own render inputs:
  render inputs and render term state are not part of the saved state. `docs/guide/state.md` lists what a restore does
  not take from the file.
- On trainium, `sim.restore` and `sim.fork` keep the Sim's own reset table. Before, they replaced it, so a later
  `sim.reset` went back to the wrong values.
- The cloth-rigid link (`attach=` on cloth), the FEM-rigid link (`attach=` on FEM) and the six fluid/deformable-rigid
  triple links step in the coupling phase and add their load to `qfrc_coupling`, like the cable-rigid link. Before,
  they stepped as a drive: on a model with no actuators they were refused at attach, and their pull went into
  `qfrc_actuator`, so actuator force sensors were wrong. The total force does not change.
- Links to rigid bodies follow a randomized or overridden centre of mass (`ns.randomize`, `body_override`). On cpu and
  the simulator: coupled liquid (`couple=`) places its boundary samples there, and `sph_rigid_heat` its heat samples;
  FEM, cable and cloth attachments keep their tie points (before, they pulled 0.03 to 0.05 m off the body); the six
  rigid triples, the cable slider and PBD `attach=` place their points from it; the rigid joints of the fem-cable and
  cloth-cable links use the record mass and inertia. Trainium refuses coupled liquid and the FEM, cable, cloth and PBD
  attachments next to a centre-of-mass pass; the six rigid triples have no trainium program.
- A fork of a cable, free or tied to rigid bodies, owns its frame state. Before, stepping the branch changed the
  template.
- After `sim.reset`, a free cable handle reports the reset state, not the state from before the reset.
- `ns.GymBatch` and `GymStep` built from a scene or its built Sim run the scene's per-step deformable work and bind a
  free cable's next frame after every step. Before, cables froze after one step or repeated one frame.
- `sim.reset` and `sim.fork` no longer fail on large read-only lazy fields.
- `sim.clone`, a partial restore and `sim.fork` keep each row's identity: the cloth, FEM and cloth-rigid `env_id` and
  the environment id of the `ns.randomize` record. Before, they copied it, giving two rows one identity, and the next
  step failed.
- A restored Sim with a sensors-topic schedule returns the delayed readings, not the raw ones.
- `sim.reset` restores render inputs on cpu and the simulator as on trainium, and `sim.clone` copies them.
- `sim.warmup()` returns `False`, without stepping, when the state cannot be restored.
- `fem_pbd_heat` and the other joined heat terms are refused at attach with a clear message when the PBD temperatures
  they need are missing or when they sit next to `fem_phase_enthalpy`. Joined cloth, cable and MPM terms that need
  added fields are checked at attach too, and the error names the field. Before, they failed at the first step.
- The PGS and TGS solvers (`ns.solver.Options(method="pgs")`, `"tgs"`) follow per-environment body records
  (randomized or overridden mass, inertia and centre of mass) and fill `efc_force` on every device. Touch, force and
  torque sensors, contact reports and no-slip after PGS now see the contact and limit forces. Before, they used the
  model's values (a drawn centre of mass made a TGS body drift every step) and left `efc_force` empty or zero. TGS spin
  and rolling rows stay zero.
- TGS distance pairs with body records use each environment's centre of mass. Before, they used another environment's
  or crashed with more than one environment.
- After a reset with no forward, the before-step TGS joint terms factor the missing mass rows on the host, and the TGS
  transmission limit recomputes the transmission of the reset rows. Before, the first refused the Sim and the second
  clamped the wrong speed. Neither needs `sim.forward()` after a reset now.
- `ns.solver.Options(noslip="sleep")` and `Sleep(source="noslip")` can be attached. Before, two writers of one field
  refused them.
- After a reset or autoreset, `ns.GymBatch`, `GymStep`, `SceneStep` and `BackendStep` forward the reset rows, so
  their body poses, sensor readings and actuator forces are fresh. Before, they were blank or stale. Other rows keep
  their exact bytes.
- A topic handle reset (`sim.solver(topic).reset`) no longer writes the old reset table back after `sim.reset` has
  drawn a new episode. On cpu and the simulator it undid the new `ns.randomize` draws.
- Path-traced step-loop frames follow `sim.restore`, `sim.set_state`, `sim.fork` and `ns.load` (the frame is marked
  stale), `sim.clone` copies the frame rows, and `sim.reset` restarts the temporal history of the reset rows. Before, a
  camera kept returning the old image, and a new episode blended in frames of the old one. A warm-up in the middle of a
  run keeps the latest frame and the history.
- With body records (`ns.randomize`, `body_override`), the published body velocities (`cvel`) of the batch views and
  of the `GymStep`, `SceneStep` and `BackendStep` observations, and the cameras and lights that track a centre of mass
  in pose export and shadows, use each environment's centre of mass on every device. Before, they used the model's.
- On split (non-convex) meshes every public geom id is an MJCF geom id: `camera.render` and `camera.published`
  segmentation, path-traced segmentation, `render_pick`, `raster_geomid`, `render_geomid`, the shadow id fields,
  `instance_pixel_view`, and the `PathTrace` geom overrides and per-geom tables. Before, they gave convex piece ids.
- `ns.randomize.material(geoms=...)` covers every convex piece of a split mesh, and `Options(groups=...)` takes one
  entry per MJCF geom or one per piece. Before, only the first piece was reached.
- One environment that goes non-finite no longer stops the whole batch. The bad row is kept to itself, and the other
  rows run as without it, in: the drive chain and host PD laws (the row gets standard actuation output, and a NaN or
  huge control gives zero control), the IMU noise process, inverse dynamics on trainium, `shape_query` (reported as a
  miss), `spatial_load_regions`, `contact_pair_events`, `contact_slip_view`, eight cloth thermal host terms, the SPH
  step (the particle is frozen and left out) and the SPH open-boundary, evaporation, adaptive-support, cloud-remap and
  flux-control terms.
- Joined PBD couplings (fem-pbd, cable-pbd, mpm-pbd attachment, exchange and heat, sph-pbd and cloth-pbd heat) honour
  the PBD `enabled` switch. Before, they still moved or heated the PBD nodes of a switched-off environment.
- The joined SPH density is right on the first step, after a reset, and in a row with a stray or bad-mass particle.
  Before, joined terms read zero, or recomputed the row as unstepped.
- `sim.clone` moves the host-held cable controls, last commit and target with the row. A free cable handle after
  `sim.clone`, `sim.restore`, `sim.set_state` or `ns.load` decodes its grid from the batch rows, not the host's old
  grid.
- A cable tied to rigid bodies next to MPM reads its own renamed fields. Before, it read the wrong arrays.
- `impulse_envelope` delivers exactly its share of the impulse on every step. Late in long float32 runs it divided by
  a rounded step length (+2.3% at 512 to 2,048 s with 1 ms steps). Results are the same while the time is exact.
- `material_override_step` no longer installs values that attach would refuse, the `disturbance_envelope` simulator
  entry checks its knots like the reference, and a refused `Solver.write` of the rigid, coupling, FEM, PBD, solver or
  render topic changes nothing. Before, the fields ahead of the refused one stayed written.
- On the bricked MPM path, `sim.tool("mpm_base_restart")` runs; scene layout and the resample tools raise
  `NotImplementedError` instead of giving wrong identities.
- `mpm_pbd_attachment` checks its targets against the frame of the first step, not only the initial frame.
- `fem_interface_tie` reads only live rows, not padded ones.
- `gravity_energy_view` no longer crashes on cpu with a valid mask, and `sensor_mount_randomization` takes one site
  given as a scalar. `instance_pixel_view` takes an empty selection and unsigned ids, and `rolling_camera_projection`
  and `rolling_shutter_view` run on the simulator with no bodies or no points.
- `ns.ops.launch` on a kernel that spreads one environment over more than one partition returns `(nenv, *tail)` per
  port, as `Kernel.simulate` does. A flat wide output it cannot rebuild is refused.
- Inverse kinematics on trainium leaves out environments with a non-finite start instead of failing the batch, and
  refuses repeated `env_ids`, which gave wrong answers.
- Bad input no longer crashes or hangs: `ns.terrain` `stepping_stones` with a tiny pitch and `random_uniform` with a
  tiny downsample, shape sampling (now capped), VTK files with negative counts, truncated ASCII STL, cable `attach=`
  and `hover_speed` with `nenv=0`, `ns.usd.limit_sources` with no degrees of freedom, the FEM step and
  `fem_plastic_heat` with `nenv=0`, and an sph-rigid link with no environment (now refused at attach).
- `Drone.hover_speed` uses the record masses of `ns.randomize` and `body_override`; it takes `env_ids` and returns one
  speed per environment when the masses differ.
- USD: each deformable reader reads its own prims, so one stage can hold rigid bodies with `TetMesh`, `Points` or
  `BasisCurves`. `scene.add_deformable(tets=...)` keeps the node numbering of the arrays and refuses nodes that no
  tetrahedron uses.
- Smaller fixes: the actuation `Solver.reset` no longer raises "explicit drives not enabled" for implicit PD and other
  drives; `scene_drive_thermal` takes unnamed actuators and short names; `GymStep.step` after `close()` raises
  `ns.errors.InvalidArgumentError` instead of `AttributeError`; the render `raster_uv` write raises the same error
  classes on the host as on trainium; `fem_surface_load` takes its faces as a list.
- `sim.fork` and branch restore of a trainium Sim with zero environments give the branch its own empty device
  containers. Before, they failed with "shared resident storage".
- `sph_resident.build(model)` on a cell-sorted model gives prefixed names, so `bind` works.
- The `fem_resident` catalogue row no longer calls the wide and streamed launches verified on Trainium.
- The SPH docs and the cell-sorted build refusal say that the same mass needs the same material and the same volume
  per particle. Before, they said one material and one resolution were enough, which Poisson sampling and a
  non-uniform scale break. The terrain docs say height-field contact works on every device for spheres, capsules,
  boxes and meshes, and the quadruped-on-terrain examples use `world=False`.

### Checkpoint compatibility

Files saved by an earlier build do not restore in these cases, because what they record (a phase, a binding, a
segment name or the digest of the static configuration) has changed:

- a Sim with a cloth-rigid link or one of the six fluid/deformable-rigid triple links;
- a Sim with an FEM-rigid link, or with batch views next to `ns.randomize` or `body_override`;
- a Sim with render poses or shadows next to a centre-of-mass pass;
- a Sim whose model has configuration objects (solver variants, sensor terms, maximal loops, coupling and others),
  saved before the stable description of the static configuration; plain models are not affected.

These files load differently:

- cpu state archives (`state_archive`, `archive_shards`, control checkpoints) of a Sim with attached per-row topics
  are refused on save and on restore; use `sim.save` and `sim.restore`;
- a restore keeps the Sim's own render inputs and render term state, which are not saved; on trainium it keeps the
  Sim's own reset table;
- a partial restore and `sim.fork` keep each row's identity fields (cloth, FEM, cloth-rigid and randomize ids) instead
  of taking them from the file;
- every restore (`sim.restore`, `sim.set_state`, `sim.fork`, `ns.load`, `restore_state`, `restore_shards`) gives the
  restored rows the constraint row keys of a reset; before, they stayed 0;
- `sim.tool("tgs_restart")` refuses an archive that is not the mapping its save returned, or that holds another batch
  size or dtype, with a `ValueError`; it takes the centre of mass from the Sim's body records and accepts an archive
  whose reassembly differs by rounding only;
- the other restart tools (`maximal_joint_restart`, `loop_edge_restart`, `closed_loop_restore`, `pbd_restart`,
  `cloth_restart`, `sph_restart`, `sleep_restart`, `pbd_rigid_restore`, `mpm_rigid_restore`) refuse a checkpoint of
  the wrong kind with a `ValueError`;
- a partial restore that puts back pbd-rigid rows saved before new links were written leaves rows with different link
  tables, and the next step refuses them; write the links again with `sim.solver("coupling").write(...)`;
- `EpisodeCheckpoint` refuses a `GymBatch` built with autoreset.
