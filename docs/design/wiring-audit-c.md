# Wiring audit C: the last public operators the Sim did not reach

Audit of 2026-12-27. Scope: the **68 public operators** (`internal=False`) that `neuron_sim/ops/_manifest.py`
still marked `wired: False` after audits [A](wiring-audit-a.md) and [B](wiring-audit-b.md). Each one is now wired
with a test, declared a standalone utility in its own declaration, listed here as dead or a duplicate, or listed
here as still open (it should be reached by the Sim once a named prerequisite exists, so it is not declared
standalone and its catalogue row reads "not reachable from a Sim yet"). Nothing was deleted.

| Outcome | Operators |
|---|---:|
| Wired into the Sim, with tests | 2 |
| Declared `standalone=True` | 57 |
| Dead or a duplicate (listed below, kept) | 2 |
| Still open: not reached yet, waits for a prerequisite (listed below) | 7 |
| **All** | **68** |

After this audit the manifest has 1,319 public operators: 1,253 wired, 57 standalone, 9 neither (the dead or
duplicate two and the seven still open).
278 building blocks (`internal=True`) still read `wired: False`; they are outside this audit.

## What changed

- **A declaration field `standalone`** (`neuron_sim/ops/operator.py`). `standalone=True` says: this utility is
  called by name (`ns.ops.run`, `ns.ops.locate`) or by importing its module, and no Sim path reaches it by design
  (a host table, a reader, a leaf of a resident program no step builds, a layer on top of an entry class). The
  manifest writes it (`'standalone': True`), and `ns.ops.get(name).standalone` reads it.
- **`tools/build_manifest.py` refuses a contradiction**: a unit declared `standalone=True` that the Sim reaches
  stops the build ("declared standalone=True but the Sim reaches it; drop standalone"). Wiring a standalone unit
  later therefore forces its declaration to change with it. Test:
  `tests/tools/test_build_manifest_wired.py::test_standalone_is_written_for_an_unreached_unit_and_refused_on_a_reached_one`.
- **The catalogue says it.** A standalone row of `docs/operators/<topic>.md` opens with "standalone utility, no Sim
  path runs it", then the by-name call. A public operator of a topic without an option table that the Sim does not
  reach and that is not standalone opens with "not reachable from a Sim yet". `docs/operators/index.md` counts
  both. Test: `tests/tools/test_build_docs_catalogue.py::test_reach_text_says_standalone_and_not_reached`.

## Wired (2)

Both are wired into `ns.usd.compile` (`neuron_sim/io/usd/usd_step_extension.py`), which `ns.Sim("stage.usda")`
calls, so the Sim reaches them over static imports. Audit B had them as class c.

| Operator | Wired as | Tests |
|---|---|---|
| `usd_joint_drives` | `PhysicsDriveAPI` on a joint is no longer refused. `angular` on a revolute joint, `linear` on a prismatic joint, `transX` ... `rotZ` on a generic joint. `read_usd_joint_drives` converts the attributes to SI (degrees, the stage's `metersPerUnit`; `kilogramsPerUnit` scales gains and force). Each force drive becomes one MJCF `general` actuator `<joint>:<axis>:drive`, in joint order: gain kp, affine bias `(kp tp + kd tv, -kp, -kd)`, `forcerange` from a finite `maxForce`. So force = kp (tp + ctrl - q) + kd (tv - qdot); `ctrl = 0` is the authored drive, `ctrl` moves the position target (the velocity target on a drive with zero stiffness, gain kd). A drive with zero stiffness and damping adds no actuator. Acceleration drives (inertia-scaled) raise NotImplementedError. A drive on a locked axis, or a drive instance that does not fit its joint, raises ValueError. | `tests/io/usd/test_usd_drives_and_groups.py`: linear drive with and without a force limit, and angular drive with degree conversion and a target velocity, each a 3-step trajectory against an independently written MJCF actuator on reference and simulator (7 environments). Also: `ctrl` moves the target, velocity-only gain, `kilogramsPerUnit`, generic-joint order, no-gain drives, six refusals. The trajectory check tells a drive with and without its force limit apart (qpos error 1.8 times the tolerance). |
| `usd_collision_groups` | `PhysicsCollisionGroup` prims are read: `collection:colliders` includes and excludes, expansion rule, `includeRoot`, `physics:filteredGroups`, from the stage and its sublayers; a `prepend` list of targets in a stronger layer adds to the targets of the weaker ones, and an `expansionRule` outside the three USD tokens is refused. The reader's resolution step is now `resolve_collision_groups(prims, geoms, collections, groups)`; `parse_usda_collision_groups` and compile both call it. Two bodies (the world for static geometry) whose collider pairs are all filtered get `<contact><exclude>`. A body pair with some filtered and some unfiltered collider pairs raises NotImplementedError, since an exclude acts on whole bodies. Other collections and group properties (`invertFilteredGroups`, `mergeGroup`) are refused. | `tests/io/usd/test_usd_drives_and_groups.py`: two overlapping free spheres, filtered by a self-filtering group or a one-direction pair, and an unfiltered pair, each a trajectory against MJCF with and without the exclude, on reference and simulator. The check separates the two (qpos error 59 times the tolerance). Also: a static ground, a group in a sublayer, a partial filter refused, a whole-body filter accepted, a root-layer `prepend` composing over a sublayer (and an explicit list replacing it), five refusals. The reader's own 27 tests pass unchanged. |

All 1,369 USD tests (`tests/io/usd*`, `tests/api/test_usd.py`, `tests/api/test_sim_usda.py`; 9 more that need the Neuron compiler skip) pass on reference and
the simulator. No chip run was made for this audit; the actuator and exclude paths these stages use are the ones an
MJCF model with the same elements uses.

## Dead or duplicate (2)

| Operator | Topic | Evidence | Kept because |
|---|---|---|---|
| `resident_contact_overflow` | contact | Its solver row is `Stage('standalone')`. The step commits contact counts and overflow inside `contact_compact`, so this separate commit has no caller in the package. `grep -rn resident_contact_overflow neuron_sim` finds only its own unit and its table row; only its own tests (`tests/contact/core/test_resident_contact_overflow.py`, `tests/chip/contact/test_resident_contact_overflow.py`) call it. | It is verified on Trainium and costs nothing kept; removing it is the maintainers' call. |
| `usd_mass_properties` | io | Duplicate. `ns.usd.compile` reads the same `physics:mass`, `physics:centerOfMass`, `physics:diagonalInertia` and `physics:principalAxes` itself (`usd_step_extension._MASS`) and composes bodies with `usd_compound_mass` (wired). No module of the package imports it; only `tests/io/usd_physics/test_usd_mass_properties.py` does. | Same. |

Neither is declared standalone. In the catalogue `usd_mass_properties` reads "not reachable from a Sim yet" (io
has no option table) and `resident_contact_overflow` keeps the by-name text of its contact table row.

## Still open, not declared standalone (7)

Each of these should be reached by the Sim once the prerequisite in its row exists, so it is not declared standalone:
its catalogue row reads "not reachable from a Sim yet" and it counts among the public operators the Sim does not
reach. Status: `environment_clone` is verified on Trainium, the other six on the reference device only.

| Operator | Topic | Audit | Evidence |
|---|---|---|---|
| `interface_control_outcome` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 1. Wiring it as a GymBatch `frame_skip` option needs a decision: whether `max_episode_steps` counts control or physics steps, and the state of rows that end mid-period. |
| `environment_clone` | io | B | `Sim.clone` copies rows with `state_branch` (`sim.py`, `Sim.clone`), not with this unit. It adds per-field inherit / reset-from-template policies and generation counters that `Sim.clone` does not offer. Wiring needs an API decision: `Sim.clone(..., inherit=, reset=, template=)`. |
| `usd_analytic_shapes` | io | B | Reader of analytic shapes in USDA text, callable on its own. `ns.usd.compile` reads Cube, Sphere and Cylinder itself and refuses Capsule; capsule bodies in compile need capsule mass and inertia in `usd_compound_mass` first (open, below). |
| `usd_mesh_mass` | io | B | Not reachable: rigid compile skips plain Mesh prims, so there is no mesh collider to give mass to. Wiring needs Mesh colliders in `ns.usd.compile` first; this unit then gives their mass and inertia. |
| `usd_mesh_topology` | io | B | Not reachable. `ns.usd.meshes` reads Mesh prims with `usda_mesh`, which refuses non-triangle faces; this reader triangulates simple planar polygons with a face map. Wiring needs a decision to switch `ns.usd.meshes` (cloth input) to it, with tests that triangle meshes read the same. |
| `usd_physics_materials` | io | B | Not reachable: materials are bound to Mesh prims, which rigid compile skips. Wiring needs Mesh colliders in compile, then friction / restitution per geom from the bound material. |
| `usd_regular_terrain` | io | B | Not reachable. Wiring needs `ns.usd.compile` to turn a regular triangle grid Mesh into a height-field geom (today the rigid scene skips Mesh prims). |

## Standalone (57)

Each row's declaration now holds `standalone=True`. Evidence comes from audit A or B (column "Audit"), checked
again for this pass: none of them is reached by the Sim after the changes above. By topic: contact 5, envs 24, io 1, render 4, rigid 4, runtime 3, sensors 5, solver 11. By status: 20 verified on
Trainium, 37 on the reference device only.

| Operator | Topic | Audit | Evidence |
|---|---|---|---|
| `contact_candidate_identity` | contact | B | Solver row `Stage('standalone')`: static candidate codes and slot-to-pair lookup of resident contact plans; no step stage. |
| `contact_candidate_provenance` | contact | B | Solver row `Stage('standalone')`: traces the slots of a finished assembly back to their narrowphase candidates (diagnostic). |
| `contact_pair_inputs` | contact | B | Solver row `Stage('standalone')`: model-only gather indices for resident narrowphase inputs; no step stage. |
| `contact_record_unpack` | contact | B | Solver row `Stage('standalone')`: restores dense contact record order from fixed slots for interchange; the Sim never builds that order. |
| `mixed_contact_groups` | contact | B | Solver row `Stage('standalone')`: imports packed external contact groups into the slot banks for interchange; the Sim never builds packed groups. |
| `backend_control_cycle` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `backend_control_window`, `backend_scene_publication`, `checkpoint_control_phase`. Tests: 4. |
| `backend_control_window` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 1. |
| `backend_resume_validation` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 1. |
| `backend_scene_observation` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `backend_scene_publication`. Tests: 5. |
| `backend_scene_publication` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 4. |
| `backend_step_extension` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 3. Wraps a JointBackend. |
| `batch_action_addresses` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 1. |
| `checkpoint_control_phase` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 1. |
| `checkpoint_episode_payload` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 1. |
| `control_checkpoint` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `checkpoint_control_phase`. Tests: 2. |
| `control_episode_boundary` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 1. |
| `gym_actuator_binding` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `batch_action_addresses`. Tests: 3. |
| `gym_episode_events` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `checkpoint_episode_payload`. Tests: 4. |
| `gym_episode_transition` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 2. |
| `gym_step_extension` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `backend_step_extension`, `scene_step_extension`. Tests: 10. Wraps a GymBatch with post-integration batch views; opt-in by construction. |
| `gym_terminal_observation` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 2. Overlaps `GymBatch.step`, which builds `info['final_observation']` itself. |
| `gym_transition_binding` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `checkpoint_episode_payload`. Tests: 2. |
| `interface_scene_index` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 1. |
| `interface_step_identity` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 3. |
| `scene_command_batch` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `scene_step_extension`. Tests: 2. |
| `scene_control_transaction` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `batch_action_addresses`. Tests: 3. |
| `scene_entity_binding` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: `batch_action_addresses`, `scene_control_transaction`. Tests: 4. |
| `scene_entity_snapshot` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 2. |
| `scene_step_extension` | envs | B | Host code the caller uses with GymBatch, JointBackend or envs.Scene; none of the three entry modules imports it. Used by: nothing. Tests: 4. Wraps an envs.Scene. |
| `archive_schema` | io | B | Host utility: describe, fingerprint and compare an archive's Data layout. `ns.save` / `ns.load` check compatibility with `archive_model_compat` and `state_archive`, which do not call it. Its own test only. |
| `raster_camera_bindings` | render | A | table row standalone: raster port and per-camera pixel-interval tables of a resident raster workspace; not composed into a step. build needs the nki package (the simulator toolchain): it builds the raster_setup and raster kernels and traces their ports with the NKI compiler frontend. Host raster port tables; its only in-package consumer is render_resident_batches, itself by-name only. |
| `ray_batch_bindings` | render | A | table row standalone: routing of dense ray batches to launch ports; not composed into a step. Host ray routing; its only in-package consumer is render_resident_batches, itself by-name only. |
| `ray_launch_extent` | render | A | table row standalone: environment and ray bounds of one resident ray launch; not composed into a step. Host planning table for a resident program that no step builds; no consumer in the package, only its own test. |
| `render_resident_batches` | render | A | table row standalone: routes of ray and raster batches to resident launches; not composed into a step. Host routing of ray and raster batches to resident launches; no step composes it; uses raster_camera_bindings and ray_batch_bindings; only its own tests call it. |
| `rk4_external_inputs` | rigid | B | Solver row `Stage('standalone')`: RK4 schedule description (which stage reads which protected input); not a step stage. Checked by its tests. |
| `rk4_stage_refresh` | rigid | B | Solver row `Stage('standalone')`: RK4 schedule description (field versions of the four evaluations); not a step stage. |
| `smooth_force_sources` | rigid | B | Solver row `Stage('standalone')`: description of the force inputs summed into `qfrc_smooth`; not a step stage. |
| `tendon_path_index` | rigid | B | Solver row `Stage('standalone')`: tendon port description; not a step stage. |
| `render_delta_exchange` | runtime | B | Standalone kernel: no module of the package names it; only its own test (`tests/runtime/sync/test_render_delta_exchange.py`). Call it with `ns.ops.run`. |
| `resident_linesearch_args` | runtime | B | Building block of `linesearch_resident` (which imports it); the solver table lists `linesearch_resident` as `Stage('standalone')`, so the Sim reaches neither. Runs with its standalone user only. |
| `resident_rk4_effects` | runtime | B | Building block of `rk4_stage_refresh` (which imports it), a standalone RK4 schedule description (b, rigid). The Sim reaches neither. |
| `sensor_frame_indices` | sensors | A | table row standalone: building block of resident observation programs; no step builds one. Host planning table for a resident program that no step builds; no consumer in the package, only its own test. |
| `sensor_input_versions` | sensors | A | table row standalone: building block of resident observation programs; no step builds one. Host table of resident observation programs; uses sensor_stage_inputs; only its own test calls it. |
| `sensor_output_bindings` | sensors | A | table row standalone: building block of resident observation programs; no step builds one. Host planning table for a resident program that no step builds; no consumer in the package, only its own test. |
| `sensor_shared_derivations` | sensors | A | table row standalone: building block of resident observation programs; no step builds one. Host planning table for a resident program that no step builds; no consumer in the package, only its own test. |
| `sensor_stage_inputs` | sensors | A | table row standalone: building block of resident observation programs; no step builds one. Host table of resident observation programs; its only in-package consumer is sensor_input_versions, itself by-name only. |
| `cg_active_workspace` | solver | A | table row standalone: host table of the stage ownership of a resident CG solve; no step builds a resident CG workspace (the step runs solve_cg). Host planning table for a resident program that no step builds; no consumer in the package, only its own test. |
| `cg_iteration_bindings` | solver | A | table row standalone: host dataflow plan of the ports of the CG kernels; no step builds it (the step runs solve_cg). Host planning table for a resident program that no step builds; no consumer in the package, only its own test. |
| `cholesky_resident` | solver | A | table row standalone: packed island factor plan of a resident Newton solve: build(nv=...) returns a child plan whose matrix, grad and ndof ports only a parent Newton solve supplies, and emit_factor and emit_solve emit inside a kernel; no step runs that plan (newton_islands factors in place). Building block of a resident island Newton solve that does not exist yet (newton_islands factors in place). Becomes reachable only together with a resident island Newton path; nothing to wire on its own. |
| `linesearch_resident` | solver | A | table row standalone: its by-name kernel (build) is the solver_linesearch leaf alone, without the row refresh; the resident plan of one line search followed by its row refresh is linesearch_resident.plan(model), a child of a solver iteration whose ports only the parent solve supplies; no step builds either (the line search of the step is solver_linesearch). Building block of a resident solver iteration; the step line search is solver_linesearch. Reachable only once a resident solve composes linesearch_resident.plan(model). |
| `newton_iteration_bindings` | solver | A | table row standalone: host def-use graph of one Newton solve; no step builds that table (the step runs solve_newton or newton_islands). Host planning table for a resident program that no step builds; no consumer in the package, only its own test. |
| `postconstraint_load_ports` | solver | A | table row standalone: host table of the loads rne_postconstraint reads; no step builds it (the step runs rne_postconstraint). Host planning table for a resident program that no step builds; no consumer in the package, only its own test. |
| `postconstraint_tree` | solver | A | table row standalone: host traversal tables of the post-constraint pass; no step builds them (the step runs rne_postconstraint). Host planning table for a resident program that no step builds; no consumer in the package, only its own test. |
| `postconstraint_wrench_frames` | solver | A | table row standalone: host wrench-frame bindings of the post-constraint loads; no step builds them (the step runs rne_postconstraint). Host planning table for a resident program that no step builds; no consumer in the package, only its own test. |
| `solver_build_options` | solver | A | table row standalone: build-time option record of a resident line search; no step builds that search. Host planning table for a resident program that no step builds; no consumer in the package, only its own test. |
| `solver_island_binding` | solver | A | table row standalone: index contract and checks of resident island snapshots; no step builds those snapshots. Host planning table for a resident program that no step builds; no consumer in the package, only its own test. |
| `solver_workspace_shapes` | solver | A | table row standalone: per-environment solver interface shapes; no step reads them. Host planning table for a resident program that no step builds; no consumer in the package, only its own test. |

## Still open

- **Four USD readers wait for Mesh colliders in `ns.usd.compile`**: `usd_mesh_mass`, `usd_physics_materials` and
  `usd_regular_terrain` give mass, friction and restitution, or a height field, to Mesh prims, which the rigid
  scene skips today. `usd_mesh_topology` could replace `usda_mesh` behind `ns.usd.meshes` (cloth input) once
  triangle meshes are shown to read the same. All four stay callable by name until then.
- **Capsules in `ns.usd.compile`** (`usd_analytic_shapes`): `usd_compound_mass` has no capsule mass or inertia yet.
- **`environment_clone` and `interface_control_outcome`** are API decisions: `Sim.clone(..., inherit=, reset=,
  template=)` and a GymBatch `frame_skip` (does `max_episode_steps` count control or physics steps, and what
  state do rows that end mid-period have).
- **Resident-program tables** (CG, Newton, line search, post-constraint, sensors, render): reachable only when a
  resident program that uses them is wired into the step.
- **Chip.** The two wired readers ran on reference and the simulator only.
