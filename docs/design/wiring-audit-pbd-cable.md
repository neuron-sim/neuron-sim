# Wiring audit: run-time NumPy references on a device path (pbd, cable)

Audit of 2026-12-28. Scope: every `ops.reference(` call in `neuron_sim/pbd/` and `neuron_sim/cable/` outside the
`reference.py` modules, at commit cdbae195: 18 call sites (pbd 15, cable 3). The question for each: when a Sim
runs on `"simulator"` or `"trainium"`, does the glue run the operator's kernel there, or does it touch the NumPy
reference role on the host?

Classes (as in the other wiring audits):

- **A**: a run-time call on a device path, and the operator has an array-level device entry. Routed: the glue
  calls `ops.run(name, ..., device=<the Sim's device>)`.
- **B**: a port-only operator (no array-level entry), marked chip. Build/launch glue.
- **C**: legitimately host-side: setup at attach, the cpu branch of a path that already launches the kernel on a
  device, or a helper library with no standalone kernel. Left, with the reason.
- **D**: the reference role used to build an input record or a constant the device path passes to the kernel.
  Moved to the operator's static role (`<unit>/static.py`, re-exported by the reference, listed in the unit's
  `static=`), read with `ops.locate(name, 'static')`.

## Summary

| Topic | Sites | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| pbd | 15 | 0 | 0 | 1 | 14 |
| cable | 3 | 1 | 0 | 2 | 0 |
| **All** | **18** | **1** | **0** | **3** | **14** |

The cable A site also has a host call at attach (C): `_frames.directors` serves both and takes the device now.

## What we found

- **pbd**: every PBD term and advance variant already called `ops.run(name, ..., device=device)` (or, for
  `pbd_multirate`, `ops.build` and `ops.launch`), so the operators' kernels ran on the device. But 14 sites
  built the operator's input records with the NumPy reference role, for example
  `ops.reference('pbd_hinge_plastic', 'HingeHistory')(...)`, on every device. On a device path the glue therefore
  imported and read the reference role. These records are plain `NamedTuple`s and run no reference code, so the
  strict witness (`kernel_contract_checks.simulator_only`) never saw them. A test that refuses any
  `ops.reference` call during the step does see them. Before the change it failed with
  "the glue called ops.reference('pbd_hinge_plastic', 'HingeHistory')".
- **cable**: `sim.query('cable_bend_twist', ...)` on a cable without the `cable_material` field (no rotational
  term or bending variant selected) took the directors of the committed pose from `cable_frame_transport`'s NumPy
  reference on every device. Its kernel (`run`, chip) now runs on the Sim's device.

## What changed

- 11 static modules, one per PBD unit whose record the glue builds:
  - `pbd_hinge_plastic` (`HingeHistory`)
  - `pbd_travelling_mass` (`LoadHistory`)
  - `pbd_edge_refine` (`Chain`, `Refinement`)
  - `pbd_dynamic_topology` (`EdgeHistory`)
  - `pbd_zip_front` (`ZipHistory`)
  - `pbd_frame_history` (`FrameHistory`)
  - `pbd_compliance_switch` (`KEEP_FORCE`, `RESET`, `DISABLE`)
  - `pbd_axial_creep` (`AxialCreepHistory`)
  - `pbd_mass_transfer` (`TransferHistory`)
  - `pbd_chain_collapse` (`ChainState`)
  - `pbd_multirate` (`RateGroup`)

  The definitions moved verbatim. Each reference re-exports them, so `ops.reference(name, record)` and every
  import of the reference still work. The units' `reference=` and `static=` tuples and the manifest follow. The
  kernels keep their own copies of these records (same fields), as before.
- `cable/wiring/_frames.directors(target, groups, dtype, device='reference')` calls
  `ops.run('cable_frame_transport', ..., device=device)`. `cable_bend_twist.run` passes the query's device. The
  attach keeps the default, so the initial `cable_material` field is still made on the host.
- No kernel and no reference changed: instruction counts are those of cdbae195.

## Tests

| Test | What it proves |
|---|---|
| `tests/pbd/wiring/test_wiring_on_device.py::test_glue_runs_the_kernel_without_the_reference_role` (10 cases) | Replays the Sim of each term's or variant's cpu wiring test on `'sim'` in float32. In the repeat: `ops.reference` is never called (patched to raise), no function of any NumPy reference module runs (`simulator_only`), the operator goes through `ops.run` on `'sim'` and builds its kernel (`wiring_device.routed`). The last call is the kernel's and agrees with the reference within 16 float32 eps of 1 + \|reference\| (`wiring_device.agree`). |
| `...::test_multirate_builds_and_launches_its_kernel` | `pbd_multirate` (port-only): kernel built, one `ops.launch` on `'sim'` per step, no `ops.reference`, no reference code. After two steps, positions, velocities and group history match the cpu Sim within 64 float32 eps of 1 + \|cpu\|. |
| `...::test_no_glue_reads_a_reference_role` (cpu) | The only `ops.reference` left in `neuron_sim/pbd/wiring` is the cpu branch of `pbd_multirate`. |
| `tests/cable/wiring/test_wiring_on_device.py::test_bend_twist_directors_run_the_frame_transport_kernel` | On a simulator cable without `cable_material`: `cable_frame_transport` runs through `ops.run` on `'sim'` (once per chain), builds its kernel and never calls its reference. Its result agrees with the reference within 16 float32 eps. The query's couples match the reference directors' within the query test's bound (64 float32 eps of 1 + the largest magnitude). Before the change: "cable_frame_transport: the wiring made no ops.run call". |
| `tests/chip/pbd/test_wiring_on_device.py`, `tests/chip/cable/test_wiring_on_device.py` | The same cases with every launch on the NeuronCore (`chip_rerun.rerun`). Not run: no chip. |

Verified on the simulator only. The chip rerun files have not run.

## Call sites

Line numbers are those of cdbae195.

| file:line | operator | class | action |
|---|---|---|---|
| pbd/wiring/pbd_hinge_plastic.py:20 | pbd_hinge_plastic (`HingeHistory`) | D | record moved to `pbd_hinge_plastic/static.py`; glue reads `ops.locate(..., 'static')` |
| pbd/wiring/pbd_travelling_mass.py:45 | pbd_travelling_mass (`LoadHistory`) | D | record moved to `pbd_travelling_mass/static.py` |
| pbd/wiring/pbd_edge_refine.py:32 | pbd_edge_refine (`Chain`) | D | record moved to `pbd_edge_refine/static.py` |
| pbd/wiring/pbd_edge_refine.py:35 | pbd_edge_refine (`Refinement`) | D | record moved to `pbd_edge_refine/static.py` |
| pbd/wiring/pbd_edge_refine.py:37 | pbd_dynamic_topology (`EdgeHistory`) | D | record moved to `pbd_dynamic_topology/static.py` |
| pbd/wiring/pbd_zip_front.py:21 | pbd_zip_front (`ZipHistory`) | D | record moved to `pbd_zip_front/static.py` |
| pbd/wiring/pbd_edge_flip.py:29 | pbd_dynamic_topology (`EdgeHistory`) | D | as above (shared record) |
| pbd/wiring/pbd_release_energy.py:20 | pbd_frame_history (`FrameHistory`) | D | record moved to `pbd_frame_history/static.py` |
| pbd/wiring/pbd_compliance_switch.py:27 | pbd_frame_history (`FrameHistory`) | D | as above |
| pbd/wiring/pbd_compliance_switch.py:32 | pbd_compliance_switch (`KEEP_FORCE`) | D | policies moved to `pbd_compliance_switch/static.py` |
| pbd/wiring/pbd_axial_creep.py:16 | pbd_axial_creep (`AxialCreepHistory`) | D | record moved to `pbd_axial_creep/static.py` |
| pbd/wiring/pbd_mass_transfer.py:56 | pbd_mass_transfer (`TransferHistory`) | D | record moved to `pbd_mass_transfer/static.py` |
| pbd/wiring/pbd_chain_collapse.py:70 | pbd_chain_collapse (`ChainState`) | D | record moved to `pbd_chain_collapse/static.py` |
| pbd/wiring/pbd_multirate.py:15 | pbd_multirate (`RateGroup`) | D | record moved to `pbd_multirate/static.py`; used on both branches of `advance` |
| pbd/wiring/pbd_multirate.py:31 | pbd_multirate (`RateHistory`) | C | `_reference`, the cpu branch of `advance`. It runs only when the Sim's device is cpu; on a device `_launch` builds and launches the kernel (the record is not used there). |
| cable/wiring/_frames.py:21 | cable_frame_transport | A (query) + C (attach) | `ops.run(..., device=device)`. `cable_bend_twist.run` passes the Sim's device (A). The attach-time initial `cable_material` (`solver._STATE` default) keeps `'reference'`: setup run once when the Sim attaches (C). |
| cable/wiring/_frames.py:38 | vector_math (`normalize_with_norm`) | C | attach-time setup of the initial `cable_section_quat` (`solver._STATE` default, run once). `vector_math` is a library of kernel helpers with no array-level device entry. |
| cable/wiring/_frames.py:39 | vector_math (`axis_angle_to_quat`) | C | as above |

## Trainium refusals checked the same day

Device lists and trainium refusals in `deformables/`, `envs/`, `io/`, `randomize.py` and `scene.py`. Each lifted
one has a test on `tests/support/simulated_trainium.py` (the trainium code, its launches in the NKI simulator) and a
chip file that has not run.

| Where | What was refused on trainium | Verdict | Evidence / test |
|---|---|---|---|
| `deformables/materials.py` `Cloth.weight_devices`, `build_cloth.py:609` | a cloth with weight | stale, lifted | the cloth solver takes `cloth_mass_load` on trainium (b840571b). `tests/api/deformables/test_trainium_materials.py`: 10 steps against cpu, the term's kernel on the device, never its reference |
| `materials.py` `MpmLiquid`, `MpmPlastic`, `MpmSand` `devices`, `build_mpm.py:2027` | the three materials | stale, lifted | the host MPM advance runs on trainium (54f695a4). `_device_path` now keys on `MpmElastic` (was: "trainium" in the list), so the three keep the simulator's one-partition frame. Same test file: 3 steps, bit for bit with the simulator, first step against cpu, the stress kernel built and its reference never called |
| `io/usd/usd_step_extension.py:678` `load_usd` | a stage with no moving degree of freedom (also on the simulator) | stale, lifted | the step runs with `nv` 0 on both devices. `tests/io/usd/test_usd_compile_for.py::test_load_usd_steps_a_stage_without_a_moving_dof`: 3 steps against cpu |
| `materials.py` `FemPlastic`, `FemViscoelastic` (`_HOST`) | FEM history materials | still true | `fem/solver.py:1206` refuses material history on trainium |
| `build_fem.py:1220,1236` | `attach=` on a mesh too wide for one partition | still true | `coupling/fem_rigid/fem_rigid_step.py:559` (`_TRAINIUM_WIDE`) |
| `build_pbd.py:441` | PBD `attach=` | still true | the trainium pbd-rigid program takes one free body and a frame-mode plan. A builder scene with one free body, the check bypassed, stops in `pbd_rigid_resident.build`: "expected frame topology and equal current/history capacities" |
| `randomize.py:1236` | body mass/com/shape ranges next to gravity compensation or fluid forces (simulator too) | still true | their kernels read the model's body mass (`body_override_com_pos/static.py` `record_consumers`) |
| `randomize.py` docstrings | rigid links next to body records | still true | each link's resident program refuses a centre-of-mass pass (`_refuse_com_pass` and its peers) |
| `io/checkpoint/state_archive.py:251` | state archives (simulator too) | still true, by design | it reads the host arrays; `sim.save` / `sim.restore` are the device path |
| `scene.py` build (Raises) | trainium without `/dev/neuron0` or the toolchain; packed or sharded Sims with topic extensions | still true | runtime packing and sharding limits |

`envs/` has no device list or trainium refusal.

## Open

- On the simulator a cloth with any term runs the wired host cloth step: `cloth_step_entry.reference.run`, with
  the full-step, node-step and batch-state references. Only the term's operator (for example `cloth_mass_load`)
  runs its kernel there. On trainium the resident cloth program runs the step. Found while lifting the trainium
  refusal of a cloth with weight. It is outside this audit's topics (cloth).
