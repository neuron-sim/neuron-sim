# Wiring audit: actuation (no run-time reference on a device path)

Audit of 2026-12-28. Scope: every `ops.reference(` call in `neuron_sim/actuation/` outside the `reference.py` modules, on main at 1a31b3ed: **133 call sites**, all in `neuron_sim/actuation/wiring/`. Goal: on a Sim on `"simulator"` every operator with a device kernel runs that kernel, never the NumPy reference.

## Classes

- **A**: a run-time call on a device path whose operator has an array-level device entry (`entry`, `prepared`, or a `segment`). Routed: `ops.run(name, ..., device=device)` with the Sim's device (`chain.run` for a `prepared` operator, whose kernel returns `{output: array}`).
- **B**: a port-only operator (invocation `ports`, no array-level entry) marked chip. The wiring builds its kernel (cached per shape) and launches it with `ops.launch(kernel, device=device, **ports)`, as `mpm_affine_transfer` does; the reference stays on the cpu branch.
- **C**: legitimately host-side or cpu-only; left, with the reason.
- **D**: the reference used to build a Binding or static layout. None in this topic.

| Class | Sites |
|---|---:|
| A | 105 |
| B | 21 |
| C | 7 |
| D | 0 |

## How the device reaches the wiring

The drive chain (`Options(drive=...)`, `Options(inserts=...)`) and the PD laws (`Options(pd_law=...)`) are step extensions that run on the host, between the simulator's kernels. Before, their members had no device and called the references on every device. Now:

- `wiring/chain.py` passes the Sim's device (`"reference"` or `"sim"`) to each member whose `apply` has a `device` parameter (`chain.takes_device`), and to a drive law's `transmit` that has one; its own standard `actuation` call is `ops.run('actuation', ..., device=device)`. `solver.py` passes `sim._device`.
- `wiring/pd_law.py` already passed the device to a law whose `apply` takes it.
- Every routed member's `apply` takes `device='reference'`.
- Follow-up of the same day: on trainium the chain and the host PD laws run as a host stage of the resident step (`plan.Implementation.host_trainium`, `launcher._run_host_stage`): their reads are copied from the resident batch, members get `device="trn"` and launch on the NeuronCore, and their writes are copied back before the next launch. Before, `solver.py` refused them at attach on trainium.

## Tests

`tests/actuation/wiring/device_routing.py` replays an operator's own cpu wiring test with every Sim on the simulator. In the steps it checks that the operator's `reference.py` is never entered, that a kernel whose segment is the operator's launches, and that every Sim field and actuation solver field after each step matches the cpu run (integers and booleans equal, reals within 1e-5 + 1e-4 max|row|, the bound of the step on the simulator against cpu in `test_implicit_pd_ball.py`, scaled by each environment's row so near-cancelling entries are not held to their own magnitude).

- `test_on_simulator_chain.py`: `drive_slew`, `action_slew_profile`, `pd_nullspace`, the chain's own `actuation` segment, and a diverged environment on the simulator (other rows bit for bit as a run without it).
- `test_on_simulator_drives.py`: 38 chain members, the 5 members that call `actuation` themselves, and the cam and slider-crank `transmit`.
- `test_on_simulator_prepared.py`: the 12 `prepared` members.
- `test_on_simulator_pd.py`: the 42 PD laws.
- `test_on_simulator_ports_a.py`, `test_on_simulator_ports_b.py`: the 21 port-only operators.
- `tests/chip/actuation/test_on_simulator_*.py`: the same cases with every launch on a NeuronCore (`chip_rerun`). Not run yet: no chip was available. Everything here is verified on the simulator only.
- `test_on_trainium.py` (follow-up): 19 members and the `transmit` kernel replayed on trainium code with every launch in the NKI simulator (`tests/support/simulated_trainium.py`), three steps, bit for bit against the simulator; `tests/chip/actuation/test_on_trainium.py` is the chip run, not run yet.

## Still open

- Closed, follow-up of the same day: `transmit` of `actuation` (chain.py:363, pd_law.py:211) now has a kernel entry (`actuation_transmit`, `ops.entry('actuation', 'transmit', 'transmit')`), so force-stage inserts and allocating PD laws run it on the device (`tests/actuation/core/test_actuation_transmit.py`).
- Closed, 2026-12-29: a diverged environment. Before, on cpu a member whose reference refused a non-finite batch handed those rows to standard actuation, and most kernels did not refuse, so on the simulator that row got the kernel's output instead. Now one rule in the chain decides on every device (`chain.per_environment`, below in "One environment with a NaN").
- Closed, follow-up of the same day: the range checks the references made at step time on constants that the kernels do not repeat are now in the member's `check` at attach, for 16 members (`tests/actuation/wiring/test_attach_range_checks.py`).
- Closed, 2026-12-29: the constant checks that the reference and the kernel's bind both made at the first step (each device refusing with its own message), and those the reference alone made that the 16 above left out, are in the members' `check` at attach too: 80 members (chain inserts and laws, PD laws), one `OptionsError` naming the member and the constant on every device. Tests: `tests/actuation/wiring/test_attach_range_checks_a.py`, `_b.py`, `_c.py` (no refused case is refused by the `check` of c9073995; most of the a and b cases were also stepped on cpu, where the reference refused them at the first step, and the others were checked against the references by reading; the cases the references accept, such as a NaN on an inactive branch, still attach).
- Still at the step, on purpose (a rule only one side makes; moving it would change what the other side accepts): the kernels' int32 caps on tick and count constants (`actuator_multirate_activation` period and phase, `pd_observation_gap`, `pd_task_priority` priorities, `drive_power_priority` priority, `implicit_pd_sample_hold` ticks; the references take int64); the kernels' refusal of NaN force limits in `pd_motion_envelope` and `pd_stopping_envelope` (the references take NaN); an empty `group_slots` in the `pd_energy_tank` and `regen_diversion` kernels; force bounds with an environment axis in the `implicit_pd_ball` device build.
- Closed, 2026-12-29 (follow-up): the shapes those 80 left at the step are checked at attach too, with the shape-only helper where NaN must pass (`implicit_pd_coupled.shaped`, `check_bounds`): the force limits of `pd_stopping_envelope`, `pd_trajectory_clock` and `pose_implicit_pd` (nv), `pd_sync_graph` (per edge) and `pd_task_subspace` (6 task axes); `pd_bimanual` `weight` and `endpoint_enabled` (2), `offset` (2, 3) and the wrench bounds (2, 6); `pd_coupled_antiwindup` `weight` and force bounds (nu) and `backcalc` (one per environment). Each with one leading environment axis of the Sim's length or 1, as the references broadcast them; the same `OptionsError` wording as the 80 (`chain.constant`). Tests: `tests/actuation/wiring/test_attach_shape_checks.py` (16 refused shapes, none refused by the `check` of 9abde988; the six joint-space ones were also stepped there on cpu, where the reference refused them at the first step with numpy's broadcast error, the others checked against the references by reading; 7 accepted shapes the references take, the joint-space ones and `pd_bimanual` stepped on cpu; the same refusal on cpu, the simulator and simulated trainium for two of them); chip file `tests/chip/actuation/test_attach_shape_checks.py`, not run.
- Open, for decision: some attach checks are stricter than their references. They are left as they are; the section [Attach checks stricter than their references](#attach-checks-stricter-than-their-references) says, for each, what the reference accepts, what the check refuses, what the simulator kernel does with the value, and a recommendation.
- Closed, follow-up of the same day: on trainium the chain and the host PD laws were refused at attach; they now run as a host stage of the resident step and launch the same kernels (`tests/actuation/wiring/test_on_trainium.py`, trainium code with every launch in the NKI simulator; not run on a chip).
- Each replayed wiring test steps its Sim once, so the simulator tests compare one step per operator, with the default options of that test.

## Attach checks stricter than their references

Measured 2026-12-29 on 9abde988 plus this branch: each member's `check` patched to a no-op, the member's own wiring-test scene with the value the check refuses, one step on cpu and on the simulator, every output and state field compared (bit for bit, or within the member's baseline difference between the devices with valid values). Nothing is relaxed; Hokin decides.

| Member | The reference accepts | The check refuses | What the devices do with it | Recommendation |
|---|---|---|---|---|
| `pd_coupled_antiwindup` (f467a6d2) | any `weight`, `force_min`, `force_max` (NaN, inf, zero, unordered) on an actuator that is not available: it puts fallbacks there before its checks (`pd/pd_coupled_antiwindup/reference.py:64-70`) | the same values on every actuator (`wiring/pd_coupled_antiwindup.py`, `check`) | not available: cpu and simulator agree, identical to valid values (the kernel puts the same fallbacks). Available: cpu raises at the step; the simulator does not, it gives NaN forces and integrals (NaN weight) or a wrong allocation (unordered bounds) | **Keep.** `available` is a per-step input (`Solver.write`): a value inert today becomes live when the actuator becomes available, and then the devices part (cpu raises, the simulator gives NaN). |
| `drive_smooth_allocation` | bad `lower`, `upper`, `rise`, `fall`, `derate`, `weight`, `change_weight` where `available` is false (`drives/drive_smooth_allocation/reference.py:90-101`) | the same values on every actuator (`wiring/drive_smooth_allocation.py`, `check`) | not available: cpu and simulator agree, identical to valid values (the kernel masks the same way). Available: cpu raises; the simulator gives finite forces that differ | **Keep.** `available` is a constant here, but it may have an environment axis, and the check would then have to follow it per environment; a bad value on an actuator available in one environment gives the cpu error and simulator garbage. The relaxation buys only accepting values that are never used. |
| `pd_rotation_slew` | a NaN `force_min` or `force_max` (`implicit_pd_coupled/reference.py:44`: `force_min > force_max` is false for NaN) | NaN bounds (`chain.bracket`) | disabled axis: both identical to valid values. Enabled axis: **the devices disagree**: cpu gives NaN torque on the ball joint's three axes (`np.clip` with a NaN bound); the simulator kernel's clip treats NaN as no bound (a comparison with NaN is false), one torque -52.19 where the valid bound clipped it to -6 | **Keep.** Relaxing makes one user value give NaN on cpu and an unbounded torque on the simulator; `enabled` is a per-step input, so "disabled" is no safe place for it either. |
| `pd_target_shaping` | a NaN force bound (`transmission_pd/reference.py:51`, clip at `:64`) | NaN bounds (`chain.constant`, infinities allowed) | disabled actuator: both identical to valid values. Enabled: **the devices disagree**: cpu gives NaN `actuator_force`, `qfrc_actuator`, `delta_qvel`; the simulator treats NaN as unbounded (`transmission_pd/kernel.py:76-80`) | **Keep**, as `pd_rotation_slew`. |
| `pd_voltage_envelope` | `rounds=True` (`isinstance(True, int)`; `range(True)` is one round; `pd/pd_voltage_envelope/reference.py:55`, `:91`). `np.True_` is refused by the reference and the kernel build too | a bool `rounds` (`chain.count`) | `rounds=True` is bit for bit `rounds=1` on cpu, and cpu equals the simulator (checked in a scene with coupled inertia where 1 and 8 rounds differ by up to 2.85 in force) | **Keep.** It is the same as `rounds=1`; a bool for a count is almost surely a mistake (for example a flag passed in the wrong place), and refusing it costs nothing. |
| `current_feedback_range` | a non-finite or float32-overflowing `torque_constant`: the operator reference never takes it; the wiring uses it for the target current, the back EMF and the force | `torque_constant` not finite in float32 (`chain.constant`) | the devices agree: a non-finite back EMF marks every environment's row invalid (code -1, voltage 0, current held), and `actuator_force` and `qfrc_actuator` are ±inf or NaN | **Keep.** One bad value invalidates every environment and puts non-finite forces into the step on every device. |
| `control_packet_state` | a non-finite `safe_ctrl` (the reference checks its shape and dtype only, `core/control_packet_state/reference.py:36-38`, and selects it on a timeout, `:74`) | `safe_ctrl` not finite (`chain.constant`) | the devices agree: on a timeout, ±inf on a control-limited channel is the ctrlrange bound (the chain's bad-control guard clamps it); NaN, or inf on a channel without a ctrlrange, gives the whole environment zero control (the guard) | **Keep**, though relaxing would not part the devices: the behaviour comes from the bad-control guard, not from the member (NaN on one channel zeroes every channel of the environment), and the bound itself is the explicit way to saturate. Relax only if a "saturate on timeout" spelling with inf is wanted; then document the guard's effect. |
| `drive_flux_curve` | non-finite `emf_constant` and `torque_constant` (used raw, `drives/drive_flux_curve/reference.py:89`, `:93`); tables that are not finite or not increasing (that environment is marked `bad` and its outputs zeroed, `:77-82`, `:100`) | both (`chain.constant`, `chain.increasing`) | constants: the devices agree; force on that actuator ±inf or NaN, so `qfrc_actuator` non-finite. Tables: the devices agree; only the affected environment(s) get zero force, flux, current and energy and `bad=True` | **Keep** for the constants (non-finite forces). Tables: **keep** too; relaxing would not part the devices (both zero the environment), but a constant table is wrong for the Sim's whole life, so the reference's per-environment fallback only hides a user error behind zero force. Relax only to support per-environment tables of which some are deliberately invalid. |
| `drive_dc_link` | a NaN `torque_constant` (±inf is already allowed): the operator reference never reads it; the wiring divides by it, and the reference checks currents only on connected channels with `group_id >= 0` (`drives/drive_dc_link/reference.py:54-60`) | NaN `torque_constant` (`chain.constant`, infinities allowed) | unconnected or `group_id = -1`: both identical to valid values. Connected: cpu raises "expected finite nonnegative active currents"; the simulator (measured on 38a0cec9) did not, the forces and currents were NaN and the link sag of every environment became 0 (valid: 41.27, 5.71, 0). The constant is one per actuator, shared by every environment, so every environment had a NaN current; the kernel does not mix environments (2026-12-29, `tests/actuation/wiring/test_drive_dc_link_environments.py`). Since then the simulator and trainium refuse as cpu does (first `drive_dc_link._refuse`, now the chain's rule for a diverged environment, `chain.per_environment`) | **Keep.** Relaxing gives a refusal of the step on every device for a value that is wrong in every environment. Closed, 2026-12-29: the "NaN crosses environments" finding was the shared constant; a NaN current in one environment changes no other one, and a bad environment now gets cpu's result on every device. |

The scratch scripts of this measurement are not part of the repo; each case is the member's wiring test with one constant changed and the check patched out.

## One environment with a NaN

Measured 2026-12-29 with `tests/actuation/wiring/env_isolation.py` on every member of the `test_on_simulator_*` files
(117, the chain's standard `actuation` included): environment 1 of the member's own wiring test gets NaN in one
input, the records of every step are compared with the run without it.

- Other environments: none changed, on cpu or on the simulator, bit for bit, in 1,439 cases per device (each float
  state field of the chain or law on its own, the joint velocity, the `ctrl` and the candidate force the member's
  `apply` receives). `tests/actuation/wiring/test_env_isolation.py` keeps this (on the simulator with the state
  fields poisoned together). The `drive_dc_link` finding of the table above was a constant shared by every
  environment, not a leak.
- The NaN environment itself, before 2026-12-29: with every state field NaN, or the joint velocity NaN, 35 members
  gave it another result on the simulator (and on simulated trainium) than on cpu (beyond the bound of
  `device_routing`, over every record; 36 cases with the chain's `actuation` case): on cpu the reference refused (the
  chain then kept the row's state and gave it the standard actuation) or treated the NaN otherwise than the kernel
  (a clip or a comparison with NaN), on the simulator the kernel took the value.
  Drive chain: `actuator_second_order`, `drive_backlash`, `drive_brake_blend`, `drive_dc_bus`, `drive_energy_store`,
  `drive_fractional_delay`, `drive_inverse_map`, `drive_irregular_clock`, `drive_joint_limits`,
  `drive_notch_response`, `drive_overload_budget`, `drive_power`, `drive_power_efficiency`, `drive_power_window`,
  `drive_relay`, `drive_shared_cooling`, `drive_slew` (also as the `actuation` case), `drive_source_polarization`,
  `drive_thermal_cycles`, `dual_encoder_elastic`. PD laws: `implicit_pd_antiwindup`, `implicit_pd_energy_budget`,
  `implicit_pd_transfer`, `pd_bimanual`, `pd_constraint_projection`, `pd_coupled_antiwindup`, `pd_elastic_force`,
  `pd_energy_tank`, `pd_measurement_delay`, `pd_nullspace`, `pd_rank_adaptation`, `pd_replan`, `pd_rotation_slew`,
  `pd_target_region`, `pd_voltage_envelope`. `drive_dc_link` had been one of them (its own `_refuse`, 95ae8767).
- Closed, 2026-12-29: one rule in the chain for every device, not one per member (`chain.per_environment`, used by
  the drive chain and by `pd_law`). Per environment, the same way on cpu, simulator and trainium: an environment
  is refused when a float field the chain or law reads holds a NaN or an infinity (`ctrl` aside: its guard), or
  when a member's outputs or updated state come out non-finite there (checked after every member, before every
  force-stage member and after the last transmission). A refused environment keeps its member state and gets the
  standard `actuation` outputs on its guarded control (a PD law: the loads ordinary actuation left); the members run
  on the others, the refused rows replaced by a finite environment's (`copy_rows`), until no new environment is
  refused (each pass refuses at least one more). No member's reference or kernel ever receives a non-finite batch
  value, so what each does with one no longer matters. A member that refuses an all-finite batch (a value out of
  range) still refuses the step on every device. Fields that hold an infinity on purpose are declared by the member
  (`INFINITE`): only `pd_async_measurement`'s held packet times (-inf before a packet); a scan of every cpu
  actuation test with the check reporting instead of refusing found no other non-finite value outside the tests
  that poison on purpose. `drive_dc_link._refuse` keeps only the range refusals (negative current, voltage outside
  `[0, voltage_limit]`); its non-finite part is the chain's now.
  - Where it runs: the chain and the host PD laws run on the host on every device (on trainium a host stage of the
    resident step), so the rule is a host check there: no kernel instruction and no extra launch (a clean step
    launches what it launched before; a refused environment adds the standard `actuation` launch that cpu's
    refusal path already made). Host cost on cpu, one insert (`drive_slew`), measured with the machine loaded:
    68 us of a 10.5 ms step at 3 environments, 0.55 ms of 22 ms at 1,024, 1.5 ms of 84 ms at 8,192 (0.6-2.5 %).
    `implicit_pd_ball` (the one law with a device build, inside the resident trainium step) makes the same check in
    its kernel (`implicit_pd_ball._refusal`: `x - x` summed per field, 0 when finite, NaN otherwise; the outputs put
    back with a predicated copy): on the one-ball test model 453 -> 513 vector instructions and 16 -> 19 DMAs (the
    law state it keeps is now read), 31 scalar and 7 GpSimd unchanged; on cpu it checks the same fields (`qvel`,
    `qfrc_actuator`, its `READS`, its state).
  - After: `tests/actuation/wiring/test_env_isolation.py` replays every one of the 117 cases with every float state
    field NaN, the joint velocity NaN and every output of the member NaN (`'output'`, a member that diverged from
    finite inputs): environment 1 equals cpu's within the bound over every record, and the other environments equal
    the same device's run without it bit for bit, on the simulator and on simulated trainium. 0 of 117 differ (36
    before). `tests/actuation/wiring/test_implicit_pd_ball_environments.py`: 9 kinds (NaN and +inf in the state, the
    law inputs and the law state), cpu, simulator and simulated trainium, the law staying a device launch (12 of 27
    failed before). Chip file `tests/chip/actuation/test_bad_environment.py`, not run.
  - Left as it is: a member handed a non-finite `ctrl` or candidate force directly (the sweep's `'ctrl'` and
    `'force'` kinds patch the member's `apply`, past the chain) still raises on cpu for 12 members whose reference
    refuses it (`drive_brake_blend`, `drive_dc_bus`, `drive_dc_link`, `drive_inverse_map`, `drive_joint_limits`,
    `drive_overload_budget`, `drive_power_efficiency`, `drive_relay`, `drive_shared_cooling`, `drive_slew`,
    `drive_source_polarization`, `dual_encoder_elastic`; 16 before), where the kernel's non-finite output is
    refused by the chain. The chain never hands a member such a value now: the control is guarded and every
    member's output and every transmitted force is checked before the next member gets it.

## Call sites

| Site (main 1a31b3ed) | Operator | Invocation | Class | Action |
|---|---|---|---|---|
| `neuron_sim/actuation/wiring/action_delay_batch.py:46` | `action_delay_batch` | entry | A | Routed: `ops.run(..., device=device)` (device entry `action_delay_batch`). |
| `neuron_sim/actuation/wiring/action_delay_batch.py:51` | `actuation` | segment | A | Routed: `ops.run('actuation', m, d', device=device)`, the segment kernel on the simulator. |
| `neuron_sim/actuation/wiring/action_interpolation.py:43` | `action_interpolation` | entry | A | Routed: `ops.run(..., device=device)` (device entry `interpolate`). |
| `neuron_sim/actuation/wiring/action_slew_profile.py:45` | `action_slew_profile` | prepared | A | Routed through `chain.run` (`ops.run`: bind, build, simulate; outputs by name). |
| `neuron_sim/actuation/wiring/actuator_antagonistic.py:40` | `actuator_antagonistic` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/actuator_bus_network.py:49` | `actuator_bus_network` | ports | B | Port glue: kernel built (cached per shape) and launched with `ops.launch(kernel, device=device, **ports)` on the simulator; outputs mapped back to the fields the wiring read; reference on cpu. |
| `neuron_sim/actuation/wiring/actuator_current_loop.py:45` | `actuator_current_loop` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/actuator_flux_feedback.py:53` | `actuator_flux_feedback` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/actuator_multirate_activation.py:66` | `actuator_multirate_activation` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/actuator_parallel_elastic.py:41` | `actuator_parallel_elastic` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/actuator_second_order.py:40` | `actuator_second_order` | prepared | A | Routed through `chain.run` (`ops.run`: bind, build, simulate; outputs by name). |
| `neuron_sim/actuation/wiring/actuator_winding_heat.py:49` | `actuator_winding_heat` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/cam_profile_drive.py:75` | `cam_profile_drive` | entry | A | Routed: the law's `transmit` takes `device` (the chain now passes it to a `transmit` that has the parameter) and runs the cam geometry on it. |
| `neuron_sim/actuation/wiring/cam_profile_drive.py:89` | `cam_profile_drive` | entry | A | Routed: `functools.partial(ops.run, 'cam_profile_drive', device=device)` for both calls (geometry, loaded force). |
| `neuron_sim/actuation/wiring/cam_profile_drive.py:95` | `actuation` | segment | A | Routed: `ops.run('actuation', m, d', device=device)`, the segment kernel on the simulator. |
| `neuron_sim/actuation/wiring/chain.py:363` | `actuation.transmit` | entry | A | Routed (follow-up): `ops.entry('actuation', 'transmit', 'transmit')(..., device=device)`, the new `actuation_transmit` kernel (the segment kernel's limit-and-project tail, from a given force). |
| `neuron_sim/actuation/wiring/chain.py:419` | `actuation` | segment | A | Routed: the chain's standard actuation (no drive law, and the rows a refused batch leaves to it) is `ops.run('actuation', m, d, device=device)`, the segment kernel on the simulator. |
| `neuron_sim/actuation/wiring/control_clock.py:44` | `control_clock` | entry | A | Routed: `ops.run(..., device=device)` (device entry `control_clock`). |
| `neuron_sim/actuation/wiring/control_packet_state.py:43` | `control_packet_state` | entry | A | Routed: `ops.run(..., device=device)` (device entry `control_packet_state`). |
| `neuron_sim/actuation/wiring/current_feedback_range.py:65` | `current_feedback_range` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/current_gain_schedule.py:61` | `current_gain_schedule` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/drive_backlash.py:44` | `drive_backlash` | ports | B | Port glue: kernel built (cached per shape) and launched with `ops.launch(kernel, device=device, **ports)` on the simulator; outputs mapped back to the fields the wiring read; reference on cpu. |
| `neuron_sim/actuation/wiring/drive_brake_blend.py:61` | `drive_brake_blend` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/drive_branch_fallback.py:56` | `drive_branch_fallback` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/drive_calibration_map.py:38` | `drive_calibration_map` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/drive_calibration_map.py:40` | `actuation` | segment | A | Routed: `ops.run('actuation', m, d', device=device)`, the segment kernel on the simulator. |
| `neuron_sim/actuation/wiring/drive_clutch_sync.py:52` | `drive_clutch_sync` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/drive_common_shaft.py:51` | `drive_common_shaft` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/drive_current_slew.py:40` | `drive_current_slew` | ports | B | Port glue: kernel built (cached per shape) and launched with `ops.launch(kernel, device=device, **ports)` on the simulator; outputs mapped back to the fields the wiring read; reference on cpu. |
| `neuron_sim/actuation/wiring/drive_dc_bus.py:58` | `drive_dc_bus` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/drive_dc_link.py:91` | `drive_dc_link` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`); on the simulator and trainium the reference's refusals are made first (`_refuse`). |
| `neuron_sim/actuation/wiring/drive_electrothermal.py:51` | `drive_electrothermal` | prepared | A | Routed through `chain.run` (`ops.run`: bind, build, simulate; outputs by name). |
| `neuron_sim/actuation/wiring/drive_end_cushion.py:33` | `drive_end_cushion` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/drive_energy_store.py:49` | `drive_energy_store` | ports | B | Port glue: the kernel module's `bind`, build cached per (nu, nv, groups); axis speeds `moment @ qvel` formed on the host as the kernel tests do. |
| `neuron_sim/actuation/wiring/drive_flux_curve.py:48` | `drive_flux_curve` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/drive_fractional_delay.py:64` | `drive_fractional_delay` | prepared | A | Routed through `chain.run`; the kernel writes the ring flat (`history_time`, `history_ctrl`, `cursor`, `length`), rebuilt into `History` on the device branch. |
| `neuron_sim/actuation/wiring/drive_inverse_map.py:57` | `drive_inverse_map` | prepared | A | Routed through `chain.run` (`ops.run`: bind, build, simulate; outputs by name). |
| `neuron_sim/actuation/wiring/drive_irregular_clock.py:59` | `drive_irregular_clock` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/drive_irregular_clock.py:67` | `actuation` | segment | A | Routed: `ops.run('actuation', m, d', device=device)`, the segment kernel on the simulator. |
| `neuron_sim/actuation/wiring/drive_joint_limits.py:40` | `drive_joint_limits` | prepared | A | Routed through `chain.run` (`ops.run`: bind, build, simulate; outputs by name). |
| `neuron_sim/actuation/wiring/drive_lag.py:34` | `drive_lag` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/drive_loss_dispatch.py:37` | `drive_loss_dispatch` | ports | B | Port glue: kernel built once per (drives, knots), launched with `ops.launch`; the kernel's `invalid` output raises ValueError as the reference does. |
| `neuron_sim/actuation/wiring/drive_mutual_inductance.py:43` | `drive_mutual_inductance` | ports | B | Port glue: kernel built (cached per shape) and launched with `ops.launch(kernel, device=device, **ports)` on the simulator; outputs mapped back to the fields the wiring read; reference on cpu. |
| `neuron_sim/actuation/wiring/drive_notch_response.py:86` | `drive_notch_response` | ports | B | Port glue: kernel built (cached per shape) and launched with `ops.launch(kernel, device=device, **ports)` on the simulator; outputs mapped back to the fields the wiring read; reference on cpu. |
| `neuron_sim/actuation/wiring/drive_overload_budget.py:45` | `drive_overload_budget` | prepared | A | Routed through `chain.run` (`ops.run`: bind, build, simulate; outputs by name). |
| `neuron_sim/actuation/wiring/drive_parameter_drift.py:74` | `drive_parameter_drift` | ports | B | Port glue: the kernel module's `bind` (mixing, history, frozen, reset = ~primed), `DriveSpec` cached per (nu, nv, innovation width). |
| `neuron_sim/actuation/wiring/drive_path_timing.py:53` | `drive_path_timing` | ports | B | Port glue: kernel built (cached per shape) and launched with `ops.launch(kernel, device=device, **ports)` on the simulator; outputs mapped back to the fields the wiring read; reference on cpu. |
| `neuron_sim/actuation/wiring/drive_power.py:34` | `drive_power` | ports | B | Port glue: kernel built (cached per shape) and launched with `ops.launch(kernel, device=device, **ports)` on the simulator; outputs mapped back to the fields the wiring read; reference on cpu. |
| `neuron_sim/actuation/wiring/drive_power_efficiency.py:27` | `drive_power_efficiency` | prepared | A | Routed through `chain.run` (`ops.run`: bind, build, simulate; outputs by name). |
| `neuron_sim/actuation/wiring/drive_power_priority.py:43` | `drive_power_priority` | prepared | A | Routed through `chain.run` (`ops.run`: bind, build, simulate; outputs by name). |
| `neuron_sim/actuation/wiring/drive_power_window.py:47` | `drive_power_window` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/drive_presliding.py:49` | `drive_presliding` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/drive_relay.py:38` | `drive_relay` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/drive_reversal.py:41` | `drive_reversal` | ports | B | Port glue: kernel built (cached per shape) and launched with `ops.launch(kernel, device=device, **ports)` on the simulator; outputs mapped back to the fields the wiring read; reference on cpu. |
| `neuron_sim/actuation/wiring/drive_shared_cooling.py:52` | `drive_shared_cooling` | ports | B | Port glue: kernel built (cached per shape) and launched with `ops.launch(kernel, device=device, **ports)` on the simulator; outputs mapped back to the fields the wiring read; reference on cpu. |
| `neuron_sim/actuation/wiring/drive_slew.py:38` | `drive_slew` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/drive_slider_crank.py:73` | `drive_slider_crank` | entry | A | Routed: the law's `transmit` takes `device` (passed by the chain) and runs the slider-crank geometry on it. |
| `neuron_sim/actuation/wiring/drive_slider_crank.py:91` | `drive_slider_crank` | entry | A | Routed: `functools.partial(ops.run, 'drive_slider_crank', device=device)` for both calls. |
| `neuron_sim/actuation/wiring/drive_slider_crank.py:97` | `actuation` | segment | A | Routed: `ops.run('actuation', m, d', device=device)`, the segment kernel on the simulator. |
| `neuron_sim/actuation/wiring/drive_smooth_allocation.py:78` | `drive_smooth_allocation` | ports | B | Port glue: kernel built (cached per shape) and launched with `ops.launch(kernel, device=device, **ports)` on the simulator; outputs mapped back to the fields the wiring read; reference on cpu. |
| `neuron_sim/actuation/wiring/drive_source_polarization.py:52` | `drive_source_polarization` | ports | B | Port glue: kernel built (cached per shape) and launched with `ops.launch(kernel, device=device, **ports)` on the simulator; outputs mapped back to the fields the wiring read; reference on cpu. |
| `neuron_sim/actuation/wiring/drive_speed_loop.py:48` | `drive_speed_loop` | ports | B | Port glue: built once per (nu, nv); a `period` above the int32 range raises NotImplementedError instead of wrapping. |
| `neuron_sim/actuation/wiring/drive_thermal.py:45` | `drive_thermal` | prepared | A | Routed through `chain.run` (`ops.run`: bind, build, simulate; outputs by name). |
| `neuron_sim/actuation/wiring/drive_thermal_cycles.py:72` | `drive_thermal_cycles` | ports | B | Port glue: the kernel module's `pack` / `unpack`, build cached per (nu, knots). |
| `neuron_sim/actuation/wiring/drive_torque_ripple.py:46` | `drive_torque_ripple` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/drive_torsion_chain.py:62` | `drive_torsion_chain` | entry | A | Routed: one kernel call per actuator slot, in the existing loop. |
| `neuron_sim/actuation/wiring/drive_visco_link.py:42` | `drive_visco_link` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/drive_wakeup.py:72` | `drive_wakeup.run` | entry | C | Left: the cpu branch of the before-step term; the device branch already calls `ops.run(NAME, ..., device=device)`. |
| `neuron_sim/actuation/wiring/dual_encoder_elastic.py:59` | `dual_encoder_elastic` | prepared | A | Routed through `chain.run`; the kernel's 18 flat outputs are mapped to the reference's nested result (mapping of the kernel test `_kernel_check`). |
| `neuron_sim/actuation/wiring/friction_brake_drive.py:56` | `friction_brake_drive` | ports | B | Port glue: `BrakeSpec(shaft_id, nshaft, nv)` build cached per routing, ports from the kernel module's `bind`. |
| `neuron_sim/actuation/wiring/implicit_pd.py:50` | `implicit_pd_scalar` | reference | C | Left: `implicit_pd_scalar` has status reference; the call is on the cpu branch only. On the simulator the law already launches the `implicit_pd` kernel (`_kernel`). |
| `neuron_sim/actuation/wiring/implicit_pd_antiwindup.py:35` | `implicit_pd_antiwindup` | ports | B | Port glue (PD law): the kernel module's `bind`, build cached per nv. |
| `neuron_sim/actuation/wiring/implicit_pd_ball.py:63` | `implicit_pd_ball` | entry | C | Left: `apply` runs on cpu only. On the simulator and trainium the step runs the law's `build` (the `implicit_pd_ball` kernel inside the step program). |
| `neuron_sim/actuation/wiring/implicit_pd_coupled.py:33` | `implicit_pd_coupled` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/implicit_pd_energy_budget.py:50` | `implicit_pd_energy_budget` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/implicit_pd_sample_hold.py:76` | `implicit_pd_sample_hold` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/implicit_pd_soft_limits.py:36` | `implicit_pd_soft_limits` | entry | A | Routed: `ops.run(..., device=device)` (device entry `solve`). |
| `neuron_sim/actuation/wiring/implicit_pd_transfer.py:68` | `implicit_pd_transfer` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/motor_current.py:54` | `motor_current` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/motor_power_off.py:41` | `motor_power_off` | ports | B | Port glue: kernel built (cached per shape) and launched with `ops.launch(kernel, device=device, **ports)` on the simulator; outputs mapped back to the fields the wiring read; reference on cpu. |
| `neuron_sim/actuation/wiring/motor_switch_cycle.py:45` | `motor_switch_cycle` | ports | B | Port glue: the kernel module's `bind`, `MotorSpec(nu, nv)` cached. |
| `neuron_sim/actuation/wiring/overrunning_drive.py:51` | `overrunning_drive` | prepared | A | Routed through `chain.run` (`ops.run`: bind, build, simulate; outputs by name). |
| `neuron_sim/actuation/wiring/pd_actuator_allocation.py:53` | `pd_actuator_allocation` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_async_measurement.py:82` | `pd_async_measurement` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_bimanual.py:38` | `pd_bimanual` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_constraint_projection.py:48` | `pd_constraint_projection` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_coupled_antiwindup.py:53` | `pd_coupled_antiwindup` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_elastic_force.py:47` | `pd_elastic_force` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_encoder_unwrap.py:56` | `pd_encoder_unwrap` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_energy_tank.py:49` | `pd_energy_tank` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_gain_transition.py:45` | `pd_gain_transition` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_hybrid_force.py:44` | `pd_hybrid_force` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_inverse_feedforward.py:34` | `pd_inverse_feedforward` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_law.py:211` | `actuation.transmit` | entry | A | Routed (follow-up), as chain.py:363: `replace_forces` and `actuator_load` pass the Sim's device to `chain.actuation_transmit`. |
| `neuron_sim/actuation/wiring/pd_measurement_delay.py:53` | `pd_measurement_delay` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_modal_gain.py:52` | `pd_modal_gain` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_momentum_observer.py:42` | `pd_momentum_observer` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_motion_envelope.py:42` | `pd_motion_envelope` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_moving_reference.py:41` | `pd_moving_reference` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_multi_endpoint.py:46` | `pd_multi_endpoint` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_nullspace.py:44` | `pd_nullspace` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_observation_gap.py:52` | `pd_observation_gap` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_path_follow.py:49` | `pd_path_follow` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_payload.py:42` | `pd_payload` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_periodic_track.py:52` | `pd_periodic_track` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_rank_adaptation.py:49` | `pd_rank_adaptation` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_relative_frame.py:41` | `pd_relative_frame` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_replan.py:57` | `pd_replan` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_rotation_curve.py:53` | `pd_rotation_curve` | entry | A | Routed: one kernel call per ball joint, in the existing loop. |
| `neuron_sim/actuation/wiring/pd_rotation_slew.py:55` | `pd_rotation_slew` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_stopping_envelope.py:41` | `pd_stopping_envelope` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_sync_graph.py:45` | `pd_sync_graph` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_target_fusion.py:46` | `pd_target_fusion` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_target_region.py:37` | `pd_target_region` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_target_shaping.py:67` | `pd_target_shaping` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_task_priority.py:51` | `pd_task_priority` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_task_subspace.py:39` | `pd_task_subspace` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_trajectory_clock.py:49` | `pd_trajectory_clock` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pd_voltage_envelope.py:37` | `pd_voltage_envelope` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/pneumatic_drive.py:54` | `pneumatic_drive` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/pose_implicit_pd.py:35` | `pose_implicit_pd` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/power_group_batch.py:53` | `power_group_batch.PowerGroupState` | entry | C | Left: builds the 4-field `PowerGroupState` tuple (no computation, not reference.py code); the kernel entry's `bind` takes that tuple as `previous`. |
| `neuron_sim/actuation/wiring/power_group_batch.py:55` | `power_group_batch` | entry | A | Routed: `ops.run(..., previous=<the PowerGroupState tuple>, device=device)`. |
| `neuron_sim/actuation/wiring/regen_diversion.py:51` | `regen_diversion` | prepared | A | Routed through `chain.run` (`ops.run`: bind, build, simulate; outputs by name). |
| `neuron_sim/actuation/wiring/resident_act_derivative_pack.py:16` | `actuation` | segment | C | Left: `run` is the cpu implementation of the extension; the simulator and trainium run its `build`. |
| `neuron_sim/actuation/wiring/reversible_drive_energy.py:49` | `reversible_drive_energy` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/series_elastic_drive.py:35` | `series_elastic_drive` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/shared_current_limit.py:71` | `shared_current_limit` | ports | B | Port glue: built once per (nu, nv, ngroup, nslot); the kernel's `valid` output false raises ValueError as the reference does. |
| `neuron_sim/actuation/wiring/trajectory_implicit_pd.py:30` | `trajectory_implicit_pd` | entry | A | Routed: `ops.run(..., device=device)` (device entry `step`). |
| `neuron_sim/actuation/wiring/variable_ratio_drive.py:61` | `variable_ratio_drive` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
| `neuron_sim/actuation/wiring/view_action_chunks.py:20` | `view_action_chunks.ActionChunks` | entry | C | Left: picks the reference role's `ActionChunks` class for a cpu Sim; the device branch already takes the kernel role's class and calls `ops.run(..., device=device)`. |
| `neuron_sim/actuation/wiring/view_control_ownership.py:21` | `view_control_ownership.ControlOwnership` | ports | C | Left: picks the reference role's `ControlOwnership` class for a cpu Sim; the device branch already uses the kernel role's arbiter. |
| `neuron_sim/actuation/wiring/winding_implicit_thermal.py:41` | `winding_implicit_thermal` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
