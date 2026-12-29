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
- A diverged environment: on cpu a member whose reference refuses a non-finite batch hands those rows to standard actuation. Most kernels do not refuse, so on the simulator that row gets the kernel's output instead; the other rows are unchanged (tested). The 11 port-only members of `test_on_simulator_ports_a.py` check on the device branch the inputs their reference refuses, so they match cpu there.
- Closed, follow-up of the same day: the range checks the references made at step time on constants that the kernels do not repeat are now in the member's `check` at attach, for 16 members (`tests/actuation/wiring/test_attach_range_checks.py`).
- Closed, 2026-12-29: the constant checks that the reference and the kernel's bind both made at the first step (each device refusing with its own message), and those the reference alone made that the 16 above left out, are in the members' `check` at attach too: 80 members (chain inserts and laws, PD laws), one `OptionsError` naming the member and the constant on every device. Tests: `tests/actuation/wiring/test_attach_range_checks_a.py`, `_b.py`, `_c.py` (no refused case is refused by the `check` of c9073995; most of the a and b cases were also stepped on cpu, where the reference refused them at the first step, and the others were checked against the references by reading; the cases the references accept, such as a NaN on an inactive branch, still attach).
- Still at the step, on purpose (a rule only one side makes; moving it would change what the other side accepts): the kernels' int32 caps on tick and count constants (`actuator_multirate_activation` period and phase, `pd_observation_gap`, `pd_task_priority` priorities, `drive_power_priority` priority, `implicit_pd_sample_hold` ticks; the references take int64); the kernels' refusal of NaN force limits in `pd_motion_envelope` and `pd_stopping_envelope` (the references take NaN); an empty `group_slots` in the `pd_energy_tank` and `regen_diversion` kernels; force bounds with an environment axis in the `implicit_pd_ball` device build. Shapes that must let NaN through are checked at attach only where a member has the shape-only helper (`implicit_pd_coupled.shaped`); the force-limit shapes of `pd_stopping_envelope`, `pd_sync_graph`, `pd_task_subspace`, `pose_implicit_pd`, `pd_trajectory_clock` and the shapes of `pd_bimanual` and `pd_coupled_antiwindup` are still refused at the step.
- Open: some attach checks are stricter than their references: `pd_coupled_antiwindup` (f467a6d2) and `drive_smooth_allocation` refuse bad weights and bounds on every actuator, while their references look only where `available` is true; `pd_rotation_slew` and `pd_target_shaping` refuse NaN force limits the reference takes; `pd_voltage_envelope` refuses `rounds=True`; `current_feedback_range`, `control_packet_state`, `drive_flux_curve` and `drive_dc_link` refuse non-finite constants their references accept or never read. Left as they are (relaxing a check is a separate decision).
- Closed, follow-up of the same day: on trainium the chain and the host PD laws were refused at attach; they now run as a host stage of the resident step and launch the same kernels (`tests/actuation/wiring/test_on_trainium.py`, trainium code with every launch in the NKI simulator; not run on a chip).
- Each replayed wiring test steps its Sim once, so the simulator tests compare one step per operator, with the default options of that test.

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
| `neuron_sim/actuation/wiring/drive_dc_link.py:56` | `drive_dc_link` | entry | A | Routed: `ops.run(..., device=device)` (device entry `run`). |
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
