# Wiring audit: solver, sensors, rigid, contact, constraint, runtime, ops

Audit of 2026-12-28. Question: when a Sim runs on `"simulator"` or `"trainium"`, does every operator that has a
device kernel run that kernel, or does the glue call the NumPy reference? Scope: every `ops.reference(` call in
`neuron_sim/solver`, `sensors`, `rigid`, `contact`, `constraint`, `runtime` and `ops` (the `reference.py` modules
excluded) at commit `1a31b3ed`: **103 call sites**. The same audit found 15 more run-time calls that pinned a
device-ready operator to the reference with `ops.run(..., device='reference')`; they are listed in a second table.

Line numbers are those of `1a31b3ed`. Classes:

- **A**: run-time call on a device path; the operator has an array-level device entry. Routed with
  `ops.run(name, ..., device=<the Sim's device>)`.
- **B**: run-time call; the operator is port-only (or `prepared` / `segment`) and marked chip. Routed with build and
  launch glue: `ops.build` once per set of build arguments, `ops.launch` on its ports.
- **C**: legitimately host-side; left as is. The row says why.
- **D**: the reference module was used only for a container type on the device path. The device path now takes the
  kernel role's own type.
- **A-blocked**: class A, but the kernel cannot do what the call needs; left on the reference, reason in the row.

A row with two operators is counted by its first.

## Summary

| Topic | Sites | A routed | B routed | C | D | A-blocked |
|---|---:|---:|---:|---:|---:|---:|
| solver | 76 | 30 | 27 | 18 | 1 | 0 |
| sensors | 13 | 0 | 1 | 12 | 0 | 0 |
| rigid | 4 | 0 | 0 | 2 | 2 | 0 |
| contact | 1 | 0 | 0 | 1 | 0 | 0 |
| constraint | 2 | 0 | 0 | 2 | 0 | 0 |
| runtime | 1 | 0 | 0 | 1 | 0 | 0 |
| ops | 6 | 0 | 0 | 6 | 0 | 0 |
| **all** | **103** | **30** | **28** | **42** | **3** | **0** |

Pinned `device='reference'` calls (second table): 15, of which 5 A and 10 B, all routed.

How the device reaches the glue:

- Solver hooks (PGS, TGS, NoSlip, sleep variants): `Options.attach` passes `device=sim._device` to every hook
  (`functools.partial`); the hooks run inside the host solve, which is unchanged. These variants are refused on
  `"trainium"` at attach, so on a Sim they launch on the simulator; the chip tests send those launches to a
  NeuronCore with `tests.support.chip_rerun.launched`.
- Solver before terms of the sleep advance read the `device` row source; terms and tools that read `sim` use
  `sim._device`.
- Sensor in-step terms: `sensor_terms.extension(model, terms, device)` keeps the device in its static
  configuration (`sensor_terms.device`) and passes it to each term's `advance`.
- Sensor queries and rigid load terms already received `device`; they now use it.
- Port glue: `neuron_sim/solver/wiring/_kernel_ports.py` (solver), `neuron_sim/sensors/wiring/_frames.py`
  (`kernel`, `launch`, `outputs`), per-module caches in the sensor queries and rigid terms.

## Solver (76)

| Site | Operator | Class | Action |
|---|---|---|---|
| `solver/wiring/noslip_sweep.py:29` | noslip_sweep | A | `ops.run(..., device=device)` |
| `solver/wiring/noslip_sleep.py:100` | noslip_sleep | A | `ops.run` |
| `solver/wiring/noslip_patch_motion.py:34` | noslip_patch_motion | A | `ops.run` |
| `solver/wiring/noslip_anchor_history.py:30` | noslip_anchor_history `AnchorHistory` | D | container of the role that runs (`ops.locate(name, role)`) |
| `solver/wiring/noslip_anchor_history.py:32` | noslip_anchor_history | A | `ops.run` |
| `solver/wiring/noslip_conveyor.py:26` | noslip_conveyor | A | `ops.run` |
| `solver/wiring/noslip_spin_budget.py:25` | noslip_spin_budget | A | `ops.run` |
| `solver/wiring/sleep_after_noslip.py:56` | sleep_after_noslip (segment) | B | `ops.build(name, linked)` cached per model, `ops.launch` on the hook's ports; cpu keeps the reference |
| `solver/wiring/tgs_compliance.py:28` | constraint_assemble `kbi` | C | host arithmetic (solref/solimp to gains) that prepares inputs; the segment kernel computes it inside the assembly, no array-level entry |
| `solver/wiring/tgs_compliance.py:33` | tgs_normal_mass | A | `ops.run` |
| `solver/wiring/tgs_compliance.py:38` | tgs_compliance | A | `ops.run` |
| `solver/wiring/tgs_polynomial_joint.py:33` | tgs_polynomial_joint | A | `ops.run(..., device=sim._device)` |
| `solver/wiring/_tgs.py:64` | tgs_frame_warmstart `FrameHistory` | C | field container, no computation; the kernel entries read the same fields |
| `solver/wiring/tgs_joint_loss.py:47` | tgs_joint_loss | A (was A-blocked) | `ops.run(..., accumulated=..., device=device)`; the kernel takes `accumulated` since round t (below) |
| `solver/wiring/tgs_frame_warmstart.py:24` | tgs_frame_warmstart | A | `ops.run` |
| `solver/wiring/tgs_frame_warmstart.py:33` | tgs_frame_warmstart `save_frame_history` | A | `ops.entry(name, 'save_frame_history', 'save_frame_history')(..., device=device)` |
| `solver/wiring/tgs_frame_transport.py:22` | tgs_frame_transport `FrameHistory` | C | field container |
| `solver/wiring/tgs_frame_transport.py:25` | tgs_frame_transport | A | `ops.run` |
| `solver/wiring/tgs_stick.py:22` | tgs_stick `StickHistory` | C | field container; on a device filled from the kernel's `history_*` outputs |
| `solver/wiring/tgs_stick.py:24` | tgs_stick (prepared), tgs_apply_tangent | B | tgs_stick: `ops.run` on the device (the `prepared` adapter: `bind`, `build`, `Kernel.simulate`; round t fixed `bind`); tgs_apply_tangent: `ops.run` with a slot axis |
| `solver/wiring/tgs_distance_range.py:72` | tgs_distance_range | A (was A-blocked) | `ops.run(..., accumulated=..., device=device)`, one call per pair; kernel input added in round t |
| `solver/wiring/tgs_transmission_limit.py:41` | tgs_transmission_limit | A | `ops.run(..., device=sim._device)` |
| `solver/wiring/tgs_dynamic_islands.py:22` | tgs_dynamic_islands | A | `ops.run` |
| `solver/wiring/tgs_history_timestep.py:27` | tgs_history_timestep | A | `ops.run` |
| `solver/wiring/tgs_rotational_friction.py:26` | tgs_rotational_friction | A | `ops.run` |
| `solver/wiring/tgs_active_rows.py:28` | tgs_active_rows | A | `ops.run` |
| `solver/wiring/tgs_joint_motor_budget.py:31` | tgs_joint_motor_budget | B | build per (ndof, nmotor, substeps, iterations), `ops.launch`; input refusals of the reference kept |
| `solver/wiring/sleep_moving_frame.py:65` | sleep_commit `SleepState` | C | field container, same fields as the kernel role's |
| `solver/wiring/sleep_moving_frame.py:69` | sleep_moving_frame | A | `ops.run` (term reads `device`) |
| `solver/wiring/sleep_constraint_target.py:17` | sleep_constraint_target `ConstraintTargets` | C | container; the kernel role has no type of its own and its entry takes this one |
| `solver/wiring/sleep_constraint_target.py:18` | sleep_constraint_target | A | `ops.run` |
| `solver/wiring/sleep_gravity_change.py:20` | sleep_commit `SleepState` | C | container |
| `solver/wiring/sleep_gravity_change.py:22` | sleep_gravity_change | A | `ops.run` |
| `solver/wiring/sleep_impulse_memory.py:39` | sleep_impulse_memory `History` | C | container, same fields as the kernel's |
| `solver/wiring/sleep_impulse_memory.py:41` | sleep_impulse_memory | A | `ops.run` |
| `solver/wiring/sleep_impulse_memory.py:47` | island_sleep_update `SleepResult` | C | packs the hook's return value only |
| `solver/wiring/loop_sleep_transition.py:27` | loop_sleep_transition | A | `ops.run` |
| `solver/wiring/sleep_state_write.py:31` | sleep_state_write | A | `ops.run(..., device=sim._device)` (tool) |
| `solver/wiring/sleep_support_loss.py:22` | sleep_support_loss `SupportHistory` | C | container |
| `solver/wiring/sleep_support_loss.py:23` | sleep_support_loss | A | `ops.run` |
| `solver/wiring/island_impulse_wake.py:17` | island_impulse_wake | A | `ops.run` |
| `solver/wiring/sleep_hysteresis.py:37` | sleep_hysteresis `HysteresisState` | C | container |
| `solver/wiring/sleep_hysteresis.py:39` | sleep_hysteresis | A | `ops.run` |
| `solver/wiring/sleep_hysteresis.py:43` | island_sleep_update `SleepResult` | C | container |
| `solver/wiring/sleep_island_energy.py:26` | sleep_island_energy | B | build per nbody, `ops.launch` |
| `solver/wiring/sleep_island_energy.py:32` | island_sleep_update | A | `ops.run` |
| `solver/wiring/sleep_excitation.py:30` | sleep_excitation `History` | C | container; its fields fill the kernel's old-history ports |
| `solver/wiring/sleep_excitation.py:32` | sleep_excitation | B | build per (nbody, nisland), `ops.launch` |
| `solver/wiring/sleep_reset_history.py:33` | sleep_reset_history | B | state, target and edge rows packed as the kernel test packs them, `ops.launch`, unpacked to `ResetHistory` (tool) |
| `solver/wiring/sleep_mass_change.py:68` | sleep_mass_change (prepared) | B | `ops.run(..., device=sim._device)` (the prepared adapter builds and launches); output dict wrapped back into `MassChangeResult` (tool) |
| `solver/wiring/_pgs.py:41` | pgs_rigid_step `ContactHistory` | C | record type of the host PGS solve, which runs on every device |
| `solver/wiring/_pgs.py:48` | pgs_body_response | B | `contact_rows(args, device)` launches the kernel's `efc_J` |
| `solver/wiring/pgs_anisotropic.py:21` | pgs_anisotropic | B | build per (nbody, ncon, iterations, nhistory), launch with the `old_*` history ports |
| `solver/wiring/pgs_color_sweep.py:16` | pgs_color_sweep | B | build and launch |
| `solver/wiring/pgs_normal_patch.py:17` | pgs_normal_patch | B | build and launch |
| `solver/wiring/pgs_patch.py:24` | pgs_patch | B | build and launch |
| `solver/wiring/pgs_patch_transfer.py:43` | pgs_patch_transfer | B | build and launch, one launch per patch |
| `solver/wiring/pgs_patch_transfer.py:60` | pgs_rigid_step `ContactHistory` | C | record type, as `_pgs.py:41` |
| `solver/wiring/pgs_island_step.py:36` | pgs_island_step | B | build and launch |
| `solver/wiring/pgs_joint_contact.py:36` | pgs_joint_contact | A | `ops.run` |
| `solver/wiring/pgs_island_transfer.py:47` | pgs_island_transfer | B | build with `history_rows` (0 without warm start), six history ports |
| `solver/wiring/pgs_island_transfer.py:48` | pgs_island_transfer `EQUALITY`, `LIMIT`, `CONTACT` | C | integer row-kind constants |
| `solver/wiring/pgs_island_transfer.py:71` | pgs_island_transfer `IslandHistory` | C | record built from the Sim state, fed to either path |
| `solver/wiring/pgs_coupled_sweep.py:30` | pgs_coupled_sweep | B | build and launch; no rows: zeros, no launch |
| `solver/wiring/pgs_joint_dry_friction.py:25` | pgs_joint_dry_friction | B | build and launch, dt per environment; no rows: zeros, no launch |
| `solver/wiring/pgs_polynomial_joint.py:44` | pgs_polynomial_joint | B | joint pairs at build, coefficients, beta and dt per environment |
| `solver/wiring/pgs_tendon_coupling.py:24` | pgs_tendon_coupling | B | build from rest lengths, equality ids and coefficients |
| `solver/wiring/pgs_tendon_rows.py:60` | pgs_tendon_rows | B | one launch for all environments (the reference loops over them) |
| `solver/wiring/pgs_compliant_joint.py:31` | constraint_assemble `kbi` | C | as `tgs_compliance.py:28` |
| `solver/wiring/pgs_compliant_joint.py:36` | pgs_compliant_joint | B | build and launch |
| `solver/wiring/pgs_joint_block.py:56` | pgs_joint_block | B | build and launch |
| `solver/wiring/pgs_joint_rows.py:33` | pgs_joint_rows | B | build and launch with the warm-start seed |
| `solver/wiring/pgs_clutch.py:43` | pgs_clutch | B | build and launch; impulse and connected come back as the clutch state |
| `solver/wiring/pgs_motor_limit.py:55` | pgs_motor_limit | B | build and launch |
| `solver/wiring/pgs_split_impulse.py:34` | pgs_split_impulse | B | after term, `sim._device`; `slop` broadcast to the penetration shape |
| `solver/wiring/pgs_loop_drift.py:92` | pgs_loop_drift | B | after term, `sim._device` |

## Sensors (13)

| Site | Operator | Class | Action |
|---|---|---|---|
| `sensors/wiring/sensor_crosstalk_randomization.py:42` | sensor_crosstalk_randomization | C | `check()`: the operator runs once on a zero frame when the Options attach, so its own validation refuses a bad parameter as `OptionsError` before any step; host setup that must also work without the NKI toolchain |
| `sensors/wiring/sensor_drift_process.py:26` | sensor_drift_process | C | same, `check()` |
| `sensors/wiring/imu_noise_process.py:35` | imu_noise_process | C | same, `check()` |
| `sensors/wiring/sensor_calibration_batch.py:52` | sensor_calibration_batch | C | same, `check()` |
| `sensors/wiring/observation_noise.py:26` | observation_noise | C | same, `check()` |
| `sensors/wiring/sensor_clock_randomization.py:50` | sensor_clock_randomization | C | same, `check()` |
| `sensors/wiring/observation_decimator.py:34` | observation_decimator | C | same, `check()` |
| `sensors/wiring/sensor_digitizer.py:26` | sensor_digitizer | C | same, `check()` |
| `sensors/wiring/support_phase_view.py:33` | support_phase_view | B | build per end count, frame packed as the kernel's `SupportStream.step` packs it, `ops.launch`; returns the kernel's `SupportPhase` |
| `sensors/wiring/task_velocity_view.py:28` | support `jac` | C | `support` has no kernel role (reference and static only): host Jacobian helper |
| `sensors/wiring/task_wrench_view.py:37` | support `jac` | C | same |
| `sensors/wiring/sensor_mount_randomization.py:36` | sensor_mount_randomization `sensor_mount_world` | C | inside `if device == 'reference'`; the device branch already builds and launches the kernel |
| `sensors/wiring/view_force_budget.py:23` | support `mul_m` | C | `support` has no kernel role; `M qacc` on the host |

## Rigid, contact, constraint, runtime, ops (14)

| Site | Operator | Class | Action |
|---|---|---|---|
| `rigid/wiring/disturbance_event.py:19` | disturbance_event `DisturbanceHistory` | C | now built on the cpu branch only; the device path needs no container |
| `rigid/wiring/disturbance_envelope.py:20` | disturbance_event `DisturbanceHistory` | D | on a device the kernel role's own `DisturbanceHistory` (the call already used `ops.run(..., device=device)`) |
| `rigid/wiring/correlated_external_load.py:27` | correlated_external_load `LoadHistory` | D | `ops.locate(name, role).LoadHistory`, role of the device (the call already used `ops.run(..., device=device)`) |
| `rigid/wiring/impulse_envelope.py:50` | impulse_envelope `ImpulseHistory` | C | now built on the cpu branch only |
| `contact/wiring/_state.py:47` | contact_force | C | the operator has only a reference role (no kernel); decodes solved rows on the host |
| `constraint/maximal/step_maximal_joint.py:341` | pgs_loop_drift | C | the `Sweep(drift=...)` of the maximal step runs on cpu only; on the simulator the maximal step refuses that sweep before the glue (`NotImplementedError: ... not in the maximal joint step kernel`). Routing needs the drift sweep in the maximal step's device program, not wiring |
| `constraint/wiring/equality_violation.py:35` | equality_violation | C | manifest status "reference", no kernel role |
| `runtime/attach.py:354` | any term operator | C | `inspect.signature` of the reference at attach, to find required constants; nothing runs |
| `ops/__init__.py:26` | pbd_velocity_recovery | C | docstring example |
| `ops/registry.py:556` | - | C | error message text |
| `ops/registry.py:742` | - | C | docstring |
| `ops/registry.py:750` | - | C | error message text |
| `ops/registry.py:805` | - | C | docstring |
| `ops/registry.py:917` | - | C | error message text |

## Pinned to the reference with `device='reference'` (15, all routed)

| Site | Operator | Class | Action |
|---|---|---|---|
| `sensors/wiring/sensor_calibration_batch.py:90` | sensor_calibration_batch | A | `ops.run(..., device=device)` (sensor_terms passes the Sim's device) |
| `sensors/wiring/sensor_crosstalk_randomization.py:60` | sensor_crosstalk_randomization | A | `ops.run` |
| `sensors/wiring/observation_noise.py:42` | observation_noise | A | `ops.run` |
| `sensors/wiring/sensor_digitizer.py:41` | sensor_digitizer | A | `ops.run` |
| `sensors/wiring/sensor_clock_randomization.py:77` | sensor_clock_randomization | A | `ops.run` |
| `sensors/wiring/imu_noise_process.py:57` | imu_noise_process | B | kernel `bind`, build once, `ops.launch` |
| `sensors/wiring/sensor_drift_process.py:43` | sensor_drift_process | B | build per channel count, `ops.launch` |
| `sensors/wiring/observation_decimator.py:49` | observation_decimator | B | build per channel count, `ops.launch` |
| `sensors/wiring/sensor_availability.py:70` | sensor_availability | B | random stream on the device, packed into the kernel's byte and limb ports, `ops.launch` |
| `sensors/wiring/actuator_work_view.py:23` | actuator_work_view | B | kernel `bind`, build per (nv, groups), `ops.launch`, kernel `unpack` |
| `sensors/wiring/drive_tracking_view.py:27` | drive_tracking_view | B | build per (nu, command slots, sample slots), `bind`, launch, `unpack` |
| `sensors/wiring/group_observation_stats.py:30` | group_observation_stats | B | build per (lanes, groups, channels, clip); this kernel reduces across environment rows in one launch, so it runs its physical batch with `kernel.simulate_batch` inside `executor.using(device)` (with `ops.launch`'s trainium no-launch guard) instead of `ops.launch`, which splits environments |
| `sensors/wiring/joint_load_envelope.py:27` | joint_load_envelope | B | build per (nv, dof addresses), history flattened into the kernel's ports |
| `rigid/wiring/disturbance_event.py:24` | disturbance_event | B | build per (nbody, capacity), previous `(user, load)` as history ports |
| `rigid/wiring/impulse_envelope.py:57` | impulse_envelope | B | build per (nbody, nevent, nknot); the reference's input checks run first on the host (the kernel checks nothing) |

## Tests

Every routed operator has a simulator test next to its wiring tests (`tests/solver/wiring/`,
`tests/sensors/wiring/`, `tests/rigid/wiring/`): on a `"simulator"` Sim the kernel builds (a wrapped `build`
counted at least once) and the operator's NumPy reference is never called; on `"cpu"` the reverse; the result
matches cpu within the bound of the operator's own kernel tests (16 float32 eps of 1 + |value| for floats, equal
integers and flags; the solve's `qvel` / `qfrc_constraint` within the existing variant bound rtol 1e-4,
atol 1e-5). `tests/solver/test_solver_rows.py` now checks statically that every solver term or tool whose operator
has a kernel reads the Sim's device and pins no call to the reference. Each routed operator's chip file
(`tests/chip/<topic>/test_<op>.py`) runs the simulator test inside `launched()`, so the next chip run sends those
launches to a NeuronCore. Verified on the simulator only; the chip tests have not run.

## Round t (2026-12-28): the open items of this audit

- **tgs_joint_loss, tgs_distance_range** (were A-blocked). Root cause: the kernels had no `accumulated` input
  (`tgs_joint_loss/kernel.py:17-21`, `tgs_distance_range/kernel.py:17-21`) and started the first substep's
  accumulator at zero. Both kernels now read `accumulated` (port appended to the binding; on valid slots the
  first substep's accumulator is a masked copy of it). Instruction count: +1 DMA (the new input) and +1 Vector
  (`copy_if`) per build, e.g. tgs_joint_loss (nbody 3, nslot 2, substeps 2, iterations 2) 2466 -> 2468,
  tgs_distance_range (substeps 2, iterations 2) 1088 -> 1090; SBUF +4 bytes per partition per slot. The
  references were already right. The inserts call `ops.run(..., device=device)`; the simulator tests
  (`test_tgs_joint_loss_on_simulator`, `test_tgs_distance_range_on_simulator`) show the kernel builds, the
  reference never runs and the steps match cpu within 16 float32 eps, with three sweeps per substep (a zero start
  would charge the substep budget once per sweep).
- **`ops.run('tgs_stick', ..., device='sim')`** raised `AttributeError` at `runtime/conv.py:530`: the kernel's
  `bind` (`tgs_stick/kernel.py:232-245`) returned a `SimpleNamespace` with no `dtype` and no output arrays, and
  the `prepared` adapter hands it to `Kernel.simulate`. `bind` now returns the kernel's batch (`make_data_class`
  of reads and writes, float32, an output array per write `[env, step, slot, ...]`); the wiring calls `ops.run`.
  The adapter refuses a `bind` that returns no batch with a `TypeError` naming it. Every other `prepared`
  operator (26) was replayed through `ops.run(..., device="simulator")` on the arguments its own kernel test
  passes to `bind`/`prepare`, and gave the outputs of `prepare -> build -> simulate` bit for bit (a probe, not a
  committed test; seven of them, whose kernel tests need the compiler, from their tests' input builders).
- **Solver variants and in-step sensor operators on trainium.** Not a blanket rule but one structural gap:
  every refused variant is a hook inside the host form of a stage of the step (`plan.Implementation(...,
  host=True)`: the PGS, TGS and NoSlip solves, the sleep advance, `sensor_terms`). On trainium a step with
  declared extensions runs stage by stage (`launcher.run_plan` -> `_resident_steps` -> `_run_extension`), each
  stage a resident program on the device batch; between stages the host has control, so ordering is not the
  obstacle. What is missing is a host stage on trainium: `_resident_steps` builds every extension with
  `build`/`build_resident` (which raise for these), and no path copies a stage's ports off the device, runs its
  host form (whose hooks would launch their kernels on `'trn'`) and writes its outputs back. That path belongs in
  `runtime/launcher.py` (outside this round); a resident segment of a solve with a variant in it does not exist
  either. The attach refusals stay, with this reason in the message. What could be lifted without it was: the
  sleep before terms (`supports`, `contacts`, `targets`, `gravity`) only added carried state to the sleep advance,
  which forced the host advance; the plain advance (resident `step_sleep` on trainium) now carries that state and
  the terms run before the step through the solver handle (`sim.read`/`sim.write` of the resident batch).
  Verified on trainium code whose launches run in the NKI simulator (`tests/solver/wiring/test_sleep_terms_trainium.py`).
- **observation_decimator**: `check` refuses a `period` above 2**31 - 1 when the options attach, on every device
  (`OptionsError`), since the phase is int32 state everywhere; the `ValueError` at the first device step is gone.
  int64 support would need a new state kind (no signed 64-bit kind exists) and int64 counters in the kernel.

## Round t, host stages (2026-12-29): the in-step variants on trainium

The launcher now has a host stage in the trainium step (`plan.Implementation(host=True, host_trainium=True)`,
`launcher._run_host_stage`, merged in aa2be937 for the actuation chain, PD laws and the MPM advance). The five
host forms that carry the variants of this audit set it: `step_pgs._variant` (`pgs_solve`), `step_tgs._variant`
(`step_tgs`), `step_noslip._variant` (`step_noslip`), `step_sleep._variant` (`step_sleep`) and
`sensor_terms.extension` (`sensor_terms`). The attach refusals are gone (`solver.py` `_host`, and the
`sensor_terms` branch of `sensors.Options._attach`). Nothing in `runtime/` changed: the hooks already took the
Sim's device and launch through `ops.run` / `ops.launch` / `_kernel_ports`, which reach the NeuronCore on `'trn'`.

| Variant | Trainium | Checked by |
|---|---|---|
| `pgs_contact` (4), `pgs_warmstart`, `pgs_solve` (3), `pgs_rows` (8), `clutches`, `motors` | lifted | 18 replays |
| `tgs_contact` (4), `tgs_friction` (2), `tgs_warmstart`, `distance_pairs`, `joint_loss`, `rotational_friction` | lifted | 10 replays |
| `tgs_exit` (record hook, no kernel; restore stays cpu only on every device) | lifted | 1 replay |
| `noslip` (`sweep`, `spin_budget`, `anchor_history`, `patch_motion`, `sleep`), `conveyor` | lifted | 6 replays |
| `Sleep(source="noslip")`, `decision` (`hysteresis`, `island_energy`, `impulse_memory`), `wake="excitation"`, `joints` | lifted | 6 replays |
| in-step sensor operators (9) | lifted | 9 replays |
| TGS `load_steps` next to a TGS variant | still refused (`OptionsError`, every device): the variant's host solve has no load steps | unchanged |

Each replay (`tests/solver/wiring/_trainium.check`, used by `tests/solver/wiring/test_variants_trainium.py` and
`tests/sensors/wiring/test_sensor_terms_trainium.py`) runs the variant's own simulator test twice: as written,
and with every Sim it makes on the simulator with an in-step host stage made on `"trainium"` inside
`tests/support/simulated_trainium.py`. The test's own checks pass with the trainium Sim (cpu bounds, kernel builds,
no NumPy reference of the hooks' operators); every record (`qpos`, `qvel`, `qacc`, `qfrc_constraint`, `efc_force`,
`sensordata`, `time` and every field of the solver or sensors handle) equals the simulator's bit for bit over the
test's steps and two more; each trainium step runs the variant's stage with `execution="host"` and every other
stage as a resident launch. Two test helpers compared the glue's device with the literal `"sim"`
(`_pgs_device.check`, `test_sensor_terms_device.run_case`); they compare it with the Sim's own device now.
The reference PGS, TGS and NoSlip solves and the reference sleep step themselves stay NumPy on the host on the
simulator and trainium alike; only the hooks' operators run kernels. Chip files: `tests/chip/solver/
test_variants_trainium.py`, `tests/chip/sensors/test_sensor_terms_trainium.py` (records within rtol 1e-4,
atol 1e-5 of the simulator's); they have not run on a chip.

## Still open

- The containers left as C (`SleepState`, `History`, `FrameHistory`, ...) are NamedTuples imported from the
  reference module on the device path; no computation runs. Switching them to the kernel role's types is cosmetic.
- The in-step variants on a NeuronCore: the chip files above are written, not run.
