# Wiring audit A: actuation, pbd, sensors, mpm, solver, render

The manifest (`neuron_sim/ops/_manifest.py`) marked 445 public operators of these six topics `wired: False`. This page classifies each of them. Classes:

- **a**: used inside the step, a term, a `sim.tool` / `sim.query` call or another operator that the Sim reaches. The old rule (static imports only) missed it because the wiring reaches it by name. Fixed in the manifest rule.
- **b**: callable only by name through `ns.ops` (a standalone utility); no Sim path reaches it.
- **c**: a real feature that no Sim path reaches; wiring it is listed, or done with a test.
- **d**: dead or duplicate, with the evidence (nothing is deleted).

## What changed

`tools/build_manifest.py` now computes `wired` as reach from `neuron_sim.sim` and the topic `solver.py` modules over static imports **plus** the by-name edges the wiring uses:

- `ops.reference` / `run` / `locate` / `build` / `entry` / `device_entry` / `of_sim` calls whose name is a literal or a top-level string constant, also through a module-level helper that forwards one of its parameters as that name;
- `Binding(segment, ...)` and top-level `SEGMENT` constants (the launcher dispatches a planned segment with `ops.locate(segment, role)`);
- solver `OPERATORS` rows of mode before / after / reset / query / tool **without** an `entry` (`runtime.attach` runs them through `ns.ops.run(name, ...)`). A `step` row or a row with an `entry` counts only through the code it calls.

`ops.get`, `ops.label` and `ops.signature` read the manifest only and do not count. A name computed at run time (for example a variable segment) is still not followed. Tests: `tests/tools/test_build_manifest_wired.py`.

## Numbers

- Operators in this audit: 445.
- Class a (now wired): 424. Class b: 20. Class c: 1. Class d: 0.
- Whole repository: public unwired 771 -> 115 with the new rule, 114 after wiring newton_resident_plan; internal unwired 362 -> 327; no operator lost `wired`.

| Topic | a | b | c | d |
|---|---|---|---|---|
| actuation | 97 | 0 | 0 | 0 |
| pbd | 85 | 0 | 0 | 0 |
| sensors | 66 | 5 | 0 | 0 |
| mpm | 69 | 0 | 0 | 0 |
| solver | 52 | 11 | 1 | 0 |
| render | 55 | 4 | 0 | 0 |

How the class-a operators are reached (first edge found from the Sim): in the step 198, term, after the step 108, sim.query 50, sim.tool 38, building block 19, term, before the step 11.

## Still open

- `newton_resident_plan` (c) is wired as `ns.solver.Options(newton_resident=True)` on device "trainium", with host and chip tests. Measured on one NeuronCore with the two-slide test scene, it is slower than the default solve_newton (128 environments: 7.27 vs 4.41 ms per step; 1024: 29.33 vs 22.42 ms), so the default stays solve_newton. Still open for it: the islands-on case (the plan solves the whole system; the option refuses islands on) and larger scenes.
- The 20 class-b operators are host tables and leaves of resident programs (CG, Newton, line search, post-constraint, sensors, render) that no step builds. They become reachable only when a resident program that uses them is wired; until then they are by-name utilities, as their option-table rows say.
- No operator was found dead or duplicate (class d) with evidence strong enough to list.
- Option-table rows that say `standalone` for an operator the step now reaches as a building block keep their wording: the row is about calling the operator itself, which only `ns.ops` does.

## Operators

### actuation

| Operator | Class | Evidence | Action |
|---|---|---|---|
| `action_delay_batch` | a | in the step via `Options(drive='action_delay_batch')`; reached: `neuron_sim.actuation.wiring.action_delay_batch:46 ops.reference("action_delay_batch")` | manifest rule: wired=True |
| `action_repeat_reduce` | a | sim.tool via `sim.tool("action_repeat_reduce", ...)`; reached: `neuron_sim.actuation.wiring.action_repeat_reduce:52 ops.run("action_repeat_reduce")` | manifest rule: wired=True |
| `action_routing` | a | sim.tool via `sim.tool("action_routing", ...)`; reached: `neuron_sim.actuation.wiring.action_routing:20 ops.run("action_routing")` | manifest rule: wired=True |
| `action_slew_profile` | a | in the step via `Options(inserts=('action_slew_profile',))`; reached: `neuron_sim.actuation.wiring.action_slew_profile:45 ops.reference("action_slew_profile")` | manifest rule: wired=True |
| `actuation_muscle` | a | building block of `actuation`; reached: `neuron_sim.actuation.core.actuation.reference imports neuron_sim.actuation.core.actuation_muscle` | manifest rule: wired=True |
| `actuator_antagonistic` | a | in the step via `Options(inserts=('actuator_antagonistic',))`; reached: `neuron_sim.actuation.wiring.actuator_antagonistic:40 ops.reference("actuator_antagonistic")` | manifest rule: wired=True |
| `actuator_bus_network` | a | in the step via `Options(inserts=('actuator_bus_network',))`; reached: `neuron_sim.actuation.wiring.actuator_bus_network:49 ops.reference("actuator_bus_network")` | manifest rule: wired=True |
| `actuator_current_loop` | a | in the step via `Options(inserts=('actuator_current_loop',))`; reached: `neuron_sim.actuation.wiring.actuator_current_loop:45 ops.reference("actuator_current_loop")` | manifest rule: wired=True |
| `actuator_flux_feedback` | a | in the step via `Options(inserts=('actuator_flux_feedback',))`; reached: `neuron_sim.actuation.wiring.actuator_flux_feedback:53 ops.reference("actuator_flux_feedback")` | manifest rule: wired=True |
| `actuator_parallel_elastic` | a | in the step via `Options(inserts=('actuator_parallel_elastic',))`; reached: `neuron_sim.actuation.wiring.actuator_parallel_elastic:41 ops.reference("actuator_parallel_elastic")` | manifest rule: wired=True |
| `actuator_winding_heat` | a | in the step via `Options(inserts=('actuator_winding_heat',))`; reached: `neuron_sim.actuation.wiring.actuator_winding_heat:49 ops.reference("actuator_winding_heat")` | manifest rule: wired=True |
| `cam_profile_drive` | a | in the step via `Options(drive='cam_profile_drive')`; reached: `neuron_sim.actuation.wiring.cam_profile_drive:89 ops.reference("cam_profile_drive")` | manifest rule: wired=True |
| `control_packet_state` | a | in the step via `Options(inserts=('control_packet_state',))`; reached: `neuron_sim.actuation.wiring.control_packet_state:43 ops.reference("control_packet_state")` | manifest rule: wired=True |
| `current_feedback_range` | a | in the step via `Options(inserts=('current_feedback_range',))`; reached: `neuron_sim.actuation.wiring.current_feedback_range:65 ops.reference("current_feedback_range")` | manifest rule: wired=True |
| `drive_backlash` | a | in the step via `Options(inserts=('drive_backlash',))`; reached: `neuron_sim.actuation.wiring.drive_backlash:44 ops.reference("drive_backlash")` | manifest rule: wired=True |
| `drive_brake_blend` | a | in the step via `Options(inserts=('drive_brake_blend',))`; reached: `neuron_sim.actuation.wiring.drive_brake_blend:61 ops.reference("drive_brake_blend")` | manifest rule: wired=True |
| `drive_branch_fallback` | a | in the step via `Options(inserts=('drive_branch_fallback',))`; reached: `neuron_sim.actuation.wiring.drive_branch_fallback:56 ops.reference("drive_branch_fallback")` | manifest rule: wired=True |
| `drive_calibration_map` | a | in the step via `Options(drive='drive_calibration_map')`; reached: `neuron_sim.actuation.wiring.drive_calibration_map:38 ops.reference("drive_calibration_map")` | manifest rule: wired=True |
| `drive_clutch_sync` | a | in the step via `Options(inserts=('drive_clutch_sync',))`; reached: `neuron_sim.actuation.wiring.drive_clutch_sync:52 ops.reference("drive_clutch_sync")` | manifest rule: wired=True |
| `drive_common_shaft` | a | in the step via `Options(inserts=('drive_common_shaft',))`; reached: `neuron_sim.actuation.wiring.drive_common_shaft:51 ops.reference("drive_common_shaft")` | manifest rule: wired=True |
| `drive_current_slew` | a | in the step via `Options(inserts=('drive_current_slew',))`; reached: `neuron_sim.actuation.wiring.drive_current_slew:40 ops.reference("drive_current_slew")` | manifest rule: wired=True |
| `drive_dc_bus` | a | in the step via `Options(inserts=('drive_dc_bus',))`; reached: `neuron_sim.actuation.wiring.drive_dc_bus:58 ops.reference("drive_dc_bus")` | manifest rule: wired=True |
| `drive_dc_link` | a | in the step via `Options(inserts=('drive_dc_link',))`; reached: `neuron_sim.actuation.wiring.drive_dc_link:56 ops.reference("drive_dc_link")` | manifest rule: wired=True |
| `drive_electrothermal` | a | in the step via `Options(inserts=('drive_electrothermal',))`; reached: `neuron_sim.actuation.wiring.drive_electrothermal:51 ops.reference("drive_electrothermal")` | manifest rule: wired=True |
| `drive_end_cushion` | a | in the step via `Options(inserts=('drive_end_cushion',))`; reached: `neuron_sim.actuation.wiring.drive_end_cushion:33 ops.reference("drive_end_cushion")` | manifest rule: wired=True |
| `drive_energy_store` | a | in the step via `Options(inserts=('drive_energy_store',))`; reached: `neuron_sim.actuation.wiring.drive_energy_store:49 ops.reference("drive_energy_store")` | manifest rule: wired=True |
| `drive_flux_curve` | a | in the step via `Options(inserts=('drive_flux_curve',))`; reached: `neuron_sim.actuation.wiring.drive_flux_curve:48 ops.reference("drive_flux_curve")` | manifest rule: wired=True |
| `drive_inverse_map` | a | in the step via `Options(inserts=('drive_inverse_map',))`; reached: `neuron_sim.actuation.wiring.drive_inverse_map:57 ops.reference("drive_inverse_map")` | manifest rule: wired=True |
| `drive_joint_init` | a | sim.tool via `sim.tool("drive_joint_init", ...)`; reached: `neuron_sim.actuation.wiring.drive_joint_init:13 ops.run("drive_joint_init")` | manifest rule: wired=True |
| `drive_joint_limits` | a | in the step via `Options(inserts=('drive_joint_limits',))`; reached: `neuron_sim.actuation.wiring.drive_joint_limits:40 ops.reference("drive_joint_limits")` | manifest rule: wired=True |
| `drive_loss_dispatch` | a | in the step via `Options(inserts=('drive_loss_dispatch',))`; reached: `neuron_sim.actuation.wiring.drive_loss_dispatch:37 ops.reference("drive_loss_dispatch")` | manifest rule: wired=True |
| `drive_mutual_inductance` | a | in the step via `Options(inserts=('drive_mutual_inductance',))`; reached: `neuron_sim.actuation.wiring.drive_mutual_inductance:43 ops.reference("drive_mutual_inductance")` | manifest rule: wired=True |
| `drive_notch_response` | a | in the step via `Options(inserts=('drive_notch_response',))`; reached: `neuron_sim.actuation.wiring.drive_notch_response:86 ops.reference("drive_notch_response")` | manifest rule: wired=True |
| `drive_overload_budget` | a | in the step via `Options(inserts=('drive_overload_budget',))`; reached: `neuron_sim.actuation.wiring.drive_overload_budget:45 ops.reference("drive_overload_budget")` | manifest rule: wired=True |
| `drive_path_timing` | a | in the step via `Options(inserts=('drive_path_timing',))`; reached: `neuron_sim.actuation.wiring.drive_path_timing:53 ops.reference("drive_path_timing")` | manifest rule: wired=True |
| `drive_power_efficiency` | a | in the step via `Options(inserts=('drive_power_efficiency',))`; reached: `neuron_sim.actuation.wiring.drive_power_efficiency:27 ops.reference("drive_power_efficiency")` | manifest rule: wired=True |
| `drive_power_priority` | a | in the step via `Options(inserts=('drive_power_priority',))`; reached: `neuron_sim.actuation.wiring.drive_power_priority:43 ops.reference("drive_power_priority")` | manifest rule: wired=True |
| `drive_presliding` | a | in the step via `Options(inserts=('drive_presliding',))`; reached: `neuron_sim.actuation.wiring.drive_presliding:49 ops.reference("drive_presliding")` | manifest rule: wired=True |
| `drive_relay` | a | in the step via `Options(drive='drive_relay')`; reached: `neuron_sim.actuation.wiring.drive_relay:38 ops.reference("drive_relay")` | manifest rule: wired=True |
| `drive_reversal` | a | in the step via `Options(inserts=('drive_reversal',))`; reached: `neuron_sim.actuation.wiring.drive_reversal:41 ops.reference("drive_reversal")` | manifest rule: wired=True |
| `drive_shared_cooling` | a | in the step via `Options(inserts=('drive_shared_cooling',))`; reached: `neuron_sim.actuation.wiring.drive_shared_cooling:52 ops.reference("drive_shared_cooling")` | manifest rule: wired=True |
| `drive_slew` | a | in the step via `Options(inserts=('drive_slew',))`; reached: `neuron_sim.actuation.wiring.drive_slew:38 ops.reference("drive_slew")` | manifest rule: wired=True |
| `drive_slider_crank` | a | in the step via `Options(drive='drive_slider_crank')`; reached: `neuron_sim.actuation.wiring.drive_slider_crank:91 ops.reference("drive_slider_crank")` | manifest rule: wired=True |
| `drive_smooth_allocation` | a | in the step via `Options(inserts=('drive_smooth_allocation',))`; reached: `neuron_sim.actuation.wiring.drive_smooth_allocation:78 ops.reference("drive_smooth_allocation")` | manifest rule: wired=True |
| `drive_source_polarization` | a | in the step via `Options(inserts=('drive_source_polarization',))`; reached: `neuron_sim.actuation.wiring.drive_source_polarization:52 ops.reference("drive_source_polarization")` | manifest rule: wired=True |
| `drive_thermal` | a | in the step via `Options(inserts=('drive_thermal',))`; reached: `neuron_sim.actuation.wiring.drive_thermal:45 ops.reference("drive_thermal")` | manifest rule: wired=True |
| `drive_torque_ripple` | a | in the step via `Options(inserts=('drive_torque_ripple',))`; reached: `neuron_sim.actuation.wiring.drive_torque_ripple:46 ops.reference("drive_torque_ripple")` | manifest rule: wired=True |
| `drive_torsion_chain` | a | in the step via `Options(inserts=('drive_torsion_chain',))`; reached: `neuron_sim.actuation.wiring.drive_torsion_chain:62 ops.reference("drive_torsion_chain")` | manifest rule: wired=True |
| `drive_visco_link` | a | in the step via `Options(inserts=('drive_visco_link',))`; reached: `neuron_sim.actuation.wiring.drive_visco_link:42 ops.reference("drive_visco_link")` | manifest rule: wired=True |
| `drive_wakeup` | a | term, before the step via `Options(terms=["drive_wakeup"])`; reached: `neuron_sim.actuation.wiring.drive_wakeup:78 ops.run("drive_wakeup")` | manifest rule: wired=True |
| `dual_chamber_drive` | a | building block of `general_drive_step`; reached: `neuron_sim.actuation.core.general_drive_step.kernel imports neuron_sim.actuation.drives.dual_chamber_drive` | manifest rule: wired=True |
| `friction_brake_drive` | a | in the step via `Options(inserts=('friction_brake_drive',))`; reached: `neuron_sim.actuation.wiring.friction_brake_drive:56 ops.reference("friction_brake_drive")` | manifest rule: wired=True |
| `implicit_orientation_pd` | a | building block of `pd_multi_endpoint`; reached: `neuron_sim.actuation.pd.pd_multi_endpoint.reference imports neuron_sim.actuation.pd.implicit_orientation_pd`; table row is standalone (the implicit PD step reuses only its orientation error helper) for the operator itself | manifest rule: wired=True |
| `implicit_pd` | a | in the step via `Options(pd_law='implicit_pd')`; reached: `neuron_sim.actuation.wiring.implicit_pd:39 ops.build("implicit_pd")` | manifest rule: wired=True |
| `implicit_pd_antiwindup` | a | in the step via `Options(pd_law='implicit_pd_antiwindup')`; reached: `neuron_sim.actuation.wiring.implicit_pd_antiwindup:35 ops.reference("implicit_pd_antiwindup")` | manifest rule: wired=True |
| `implicit_pd_energy_budget` | a | in the step via `Options(pd_law='implicit_pd_energy_budget')`; reached: `neuron_sim.actuation.wiring.implicit_pd_energy_budget:50 ops.reference("implicit_pd_energy_budget")` | manifest rule: wired=True |
| `implicit_pd_scalar` | a | in the step via `Options(pd_law='implicit_pd')`; reached: `neuron_sim.actuation.wiring.implicit_pd:50 ops.reference("implicit_pd_scalar")` | manifest rule: wired=True |
| `implicit_pd_soft_limits` | a | in the step via `Options(pd_law='implicit_pd_soft_limits')`; reached: `neuron_sim.actuation.wiring.implicit_pd_soft_limits:36 ops.reference("implicit_pd_soft_limits")` | manifest rule: wired=True |
| `implicit_pd_transfer` | a | in the step via `Options(pd_law='implicit_pd_transfer')`; reached: `neuron_sim.actuation.wiring.implicit_pd_transfer:68 ops.reference("implicit_pd_transfer")` | manifest rule: wired=True |
| `motor_envelope` | a | building block of `implicit_pd_loaded_step`; reached: `neuron_sim.actuation.pd.implicit_pd_loaded_step.kernel imports neuron_sim.actuation.drives.motor_envelope` | manifest rule: wired=True |
| `motor_power_off` | a | in the step via `Options(inserts=('motor_power_off',))`; reached: `neuron_sim.actuation.wiring.motor_power_off:41 ops.reference("motor_power_off")` | manifest rule: wired=True |
| `motor_switch_cycle` | a | in the step via `Options(inserts=('motor_switch_cycle',))`; reached: `neuron_sim.actuation.wiring.motor_switch_cycle:45 ops.reference("motor_switch_cycle")` | manifest rule: wired=True |
| `overrunning_drive` | a | in the step via `Options(inserts=('overrunning_drive',))`; reached: `neuron_sim.actuation.wiring.overrunning_drive:51 ops.reference("overrunning_drive")` | manifest rule: wired=True |
| `pd_bimanual` | a | in the step via `Options(pd_law='pd_bimanual')`; reached: `neuron_sim.actuation.wiring.pd_bimanual:38 ops.reference("pd_bimanual")` | manifest rule: wired=True |
| `pd_constraint_projection` | a | in the step via `Options(pd_law='pd_constraint_projection')`; reached: `neuron_sim.actuation.wiring.pd_constraint_projection:48 ops.reference("pd_constraint_projection")` | manifest rule: wired=True |
| `pd_coupled_antiwindup` | a | in the step via `Options(pd_law='pd_coupled_antiwindup')`; reached: `neuron_sim.actuation.wiring.pd_coupled_antiwindup:53 ops.reference("pd_coupled_antiwindup")` | manifest rule: wired=True |
| `pd_elastic_force` | a | in the step via `Options(pd_law='pd_elastic_force')`; reached: `neuron_sim.actuation.wiring.pd_elastic_force:47 ops.reference("pd_elastic_force")` | manifest rule: wired=True |
| `pd_energy_tank` | a | in the step via `Options(pd_law='pd_energy_tank')`; reached: `neuron_sim.actuation.wiring.pd_energy_tank:49 ops.reference("pd_energy_tank")` | manifest rule: wired=True |
| `pd_hybrid_force` | a | in the step via `Options(pd_law='pd_hybrid_force')`; reached: `neuron_sim.actuation.wiring.pd_hybrid_force:44 ops.reference("pd_hybrid_force")` | manifest rule: wired=True |
| `pd_modal_gain` | a | in the step via `Options(pd_law='pd_modal_gain')`; reached: `neuron_sim.actuation.wiring.pd_modal_gain:52 ops.reference("pd_modal_gain")` | manifest rule: wired=True |
| `pd_motion_envelope` | a | in the step via `Options(pd_law='pd_motion_envelope')`; reached: `neuron_sim.actuation.wiring.pd_motion_envelope:42 ops.reference("pd_motion_envelope")` | manifest rule: wired=True |
| `pd_moving_reference` | a | in the step via `Options(pd_law='pd_moving_reference')`; reached: `neuron_sim.actuation.wiring.pd_moving_reference:41 ops.reference("pd_moving_reference")` | manifest rule: wired=True |
| `pd_multi_endpoint` | a | in the step via `Options(pd_law='pd_multi_endpoint')`; reached: `neuron_sim.actuation.wiring.pd_multi_endpoint:46 ops.reference("pd_multi_endpoint")` | manifest rule: wired=True |
| `pd_nullspace` | a | in the step via `Options(pd_law='pd_nullspace')`; reached: `neuron_sim.actuation.wiring.pd_nullspace:44 ops.reference("pd_nullspace")` | manifest rule: wired=True |
| `pd_path_follow` | a | in the step via `Options(pd_law='pd_path_follow')`; reached: `neuron_sim.actuation.wiring.pd_path_follow:49 ops.reference("pd_path_follow")` | manifest rule: wired=True |
| `pd_payload` | a | in the step via `Options(pd_law='pd_payload')`; reached: `neuron_sim.actuation.wiring.pd_payload:42 ops.reference("pd_payload")` | manifest rule: wired=True |
| `pd_rank_adaptation` | a | in the step via `Options(pd_law='pd_rank_adaptation')`; reached: `neuron_sim.actuation.wiring.pd_rank_adaptation:49 ops.reference("pd_rank_adaptation")` | manifest rule: wired=True |
| `pd_relative_frame` | a | in the step via `Options(pd_law='pd_relative_frame')`; reached: `neuron_sim.actuation.wiring.pd_relative_frame:41 ops.reference("pd_relative_frame")` | manifest rule: wired=True |
| `pd_rotation_curve` | a | in the step via `Options(pd_law='pd_rotation_curve')`; reached: `neuron_sim.actuation.wiring.pd_rotation_curve:53 ops.reference("pd_rotation_curve")` | manifest rule: wired=True |
| `pd_rotation_slew` | a | in the step via `Options(pd_law='pd_rotation_slew')`; reached: `neuron_sim.actuation.wiring.pd_rotation_slew:55 ops.reference("pd_rotation_slew")` | manifest rule: wired=True |
| `pd_stopping_envelope` | a | in the step via `Options(pd_law='pd_stopping_envelope')`; reached: `neuron_sim.actuation.wiring.pd_stopping_envelope:41 ops.reference("pd_stopping_envelope")` | manifest rule: wired=True |
| `pd_sync_graph` | a | in the step via `Options(pd_law='pd_sync_graph')`; reached: `neuron_sim.actuation.wiring.pd_sync_graph:45 ops.reference("pd_sync_graph")` | manifest rule: wired=True |
| `pd_target_fusion` | a | in the step via `Options(pd_law='pd_target_fusion')`; reached: `neuron_sim.actuation.wiring.pd_target_fusion:46 ops.reference("pd_target_fusion")` | manifest rule: wired=True |
| `pd_target_region` | a | in the step via `Options(pd_law='pd_target_region')`; reached: `neuron_sim.actuation.wiring.pd_target_region:37 ops.reference("pd_target_region")` | manifest rule: wired=True |
| `pd_target_shaping` | a | in the step via `Options(pd_law='pd_target_shaping')`; reached: `neuron_sim.actuation.wiring.pd_target_shaping:67 ops.reference("pd_target_shaping")` | manifest rule: wired=True |
| `pd_task_priority` | a | in the step via `Options(pd_law='pd_task_priority')`; reached: `neuron_sim.actuation.wiring.pd_task_priority:51 ops.reference("pd_task_priority")` | manifest rule: wired=True |
| `pd_task_subspace` | a | in the step via `Options(pd_law='pd_task_subspace')`; reached: `neuron_sim.actuation.wiring.pd_task_subspace:39 ops.reference("pd_task_subspace")` | manifest rule: wired=True |
| `pd_voltage_envelope` | a | in the step via `Options(pd_law='pd_voltage_envelope')`; reached: `neuron_sim.actuation.wiring.pd_voltage_envelope:37 ops.reference("pd_voltage_envelope")` | manifest rule: wired=True |
| `pneumatic_drive` | a | in the step via `Options(inserts=('pneumatic_drive',))`; reached: `neuron_sim.actuation.wiring.pneumatic_drive:54 ops.reference("pneumatic_drive")` | manifest rule: wired=True |
| `pose_implicit_pd` | a | in the step via `Options(pd_law='pose_implicit_pd')`; reached: `neuron_sim.actuation.wiring.pose_implicit_pd:35 ops.reference("pose_implicit_pd")` | manifest rule: wired=True |
| `power_group_batch` | a | in the step via `Options(inserts=('power_group_batch',))`; reached: `neuron_sim.actuation.wiring.power_group_batch:53 ops.reference("power_group_batch")` | manifest rule: wired=True |
| `regen_diversion` | a | in the step via `Options(inserts=('regen_diversion',))`; reached: `neuron_sim.actuation.wiring.regen_diversion:51 ops.reference("regen_diversion")` | manifest rule: wired=True |
| `reversible_drive_energy` | a | in the step via `Options(inserts=('reversible_drive_energy',))`; reached: `neuron_sim.actuation.wiring.reversible_drive_energy:49 ops.reference("reversible_drive_energy")` | manifest rule: wired=True |
| `shared_current_limit` | a | in the step via `Options(inserts=('shared_current_limit',))`; reached: `neuron_sim.actuation.wiring.shared_current_limit:71 ops.reference("shared_current_limit")` | manifest rule: wired=True |
| `task_position_pd` | a | building block of `pd_hybrid_force`; reached: `neuron_sim.actuation.pd.pd_hybrid_force.reference imports neuron_sim.actuation.pd.task_position_pd` | manifest rule: wired=True |
| `variable_ratio_drive` | a | in the step via `Options(inserts=('variable_ratio_drive',))`; reached: `neuron_sim.actuation.wiring.variable_ratio_drive:61 ops.reference("variable_ratio_drive")` | manifest rule: wired=True |
| `winding_implicit_thermal` | a | in the step via `Options(inserts=('winding_implicit_thermal',))`; reached: `neuron_sim.actuation.wiring.winding_implicit_thermal:41 ops.reference("winding_implicit_thermal")` | manifest rule: wired=True |

### pbd

| Operator | Class | Evidence | Action |
|---|---|---|---|
| `pbd_anchor_budget` | a | term, after the step via `Options(terms=["pbd_anchor_budget"])`; reached: `neuron_sim.pbd.wiring.pbd_anchor_budget:27 ops.run("pbd_anchor_budget")` | manifest rule: wired=True |
| `pbd_arc_transmission` | a | term, after the step via `Options(terms=["pbd_arc_transmission"])`; reached: `neuron_sim.pbd.wiring.pbd_arc_transmission:12 ops.run("pbd_arc_transmission")` | manifest rule: wired=True |
| `pbd_axial_creep` | a | term, after the step via `Options(terms=["pbd_axial_creep"])`; reached: `neuron_sim.pbd.wiring.pbd_axial_creep:18 ops.run("pbd_axial_creep")` | manifest rule: wired=True |
| `pbd_axial_relaxation` | a | term, after the step via `Options(terms=["pbd_axial_relaxation"])`; reached: `neuron_sim.pbd.wiring.pbd_axial_relaxation:29 ops.run("pbd_axial_relaxation")` | manifest rule: wired=True |
| `pbd_bilayer_curvature` | a | term, after the step via `Options(terms=["pbd_bilayer_curvature"])`; reached: `neuron_sim.pbd.wiring.pbd_bilayer_curvature:17 ops.run("pbd_bilayer_curvature")` | manifest rule: wired=True |
| `pbd_chain_collapse` | a | term, after the step via `Options(terms=["pbd_chain_collapse"])`; reached: `neuron_sim.pbd.wiring.pbd_chain_collapse:73 ops.run("pbd_chain_collapse")` | manifest rule: wired=True |
| `pbd_chain_curvature` | a | term, after the step via `Options(terms=["pbd_chain_curvature"])`; reached: `neuron_sim.pbd.wiring.pbd_chain_curvature:12 ops.run("pbd_chain_curvature")` | manifest rule: wired=True |
| `pbd_chamber_valves` | a | term, after the step via `Options(terms=["pbd_chamber_valves"])`; reached: `neuron_sim.pbd.wiring.pbd_chamber_valves:50 ops.build("pbd_chamber_valves")` | manifest rule: wired=True |
| `pbd_cluster_damping` | a | term, after the step via `Options(terms=["pbd_cluster_damping"])`; reached: `neuron_sim.pbd.wiring.pbd_cluster_damping:21 ops.run("pbd_cluster_damping")` | manifest rule: wired=True |
| `pbd_cluster_distance` | a | term, after the step via `Options(terms=["pbd_cluster_distance"])`; reached: `neuron_sim.pbd.wiring.pbd_cluster_distance:27 ops.run("pbd_cluster_distance")` | manifest rule: wired=True |
| `pbd_cluster_gyration` | a | term, after the step via `Options(terms=["pbd_cluster_gyration"])`; reached: `neuron_sim.pbd.wiring.pbd_cluster_gyration:29 ops.run("pbd_cluster_gyration")` | manifest rule: wired=True |
| `pbd_cluster_joint` | a | term, after the step via `Options(terms=["pbd_cluster_joint"])`; reached: `neuron_sim.pbd.wiring.pbd_cluster_joint:25 ops.run("pbd_cluster_joint")` | manifest rule: wired=True |
| `pbd_cluster_targets` | a | term, after the step via `Options(terms=["pbd_cluster_targets"])`; reached: `neuron_sim.pbd.wiring.pbd_cluster_targets:25 ops.run("pbd_cluster_targets")` | manifest rule: wired=True |
| `pbd_color_balance` | a | in the step via `Options(advance='pbd_color_balance')`; reached: `neuron_sim.pbd.wiring.pbd_color_balance:19 ops.run("pbd_color_balance")` | manifest rule: wired=True |
| `pbd_colored_step` | a | in the step via `Options(advance='pbd_colored_step')`; reached: `neuron_sim.pbd.wiring.pbd_colored_step:32 ops.run("pbd_colored_step")` | manifest rule: wired=True |
| `pbd_compliance_switch` | a | in the step via `Options(advance='pbd_compliance_switch')`; reached: `neuron_sim.pbd.wiring.pbd_compliance_switch:38 ops.run("pbd_compliance_switch")` | manifest rule: wired=True |
| `pbd_connected_chambers` | a | term, after the step via `Options(terms=["pbd_connected_chambers"])`; reached: `neuron_sim.pbd.wiring.pbd_connected_chambers:21 ops.run("pbd_connected_chambers")` | manifest rule: wired=True |
| `pbd_crease_strip` | a | term, after the step via `Options(terms=["pbd_crease_strip"])`; reached: `neuron_sim.pbd.wiring.pbd_crease_strip:36 ops.run("pbd_crease_strip")` | manifest rule: wired=True |
| `pbd_curve_length` | a | term, after the step via `Options(terms=["pbd_curve_length"])`; reached: `neuron_sim.pbd.wiring.pbd_curve_length:20 ops.run("pbd_curve_length")` | manifest rule: wired=True |
| `pbd_curve_stitch` | a | term, after the step via `Options(terms=["pbd_curve_stitch"])`; reached: `neuron_sim.pbd.wiring.pbd_curve_stitch:20 ops.run("pbd_curve_stitch")` | manifest rule: wired=True |
| `pbd_dihedral` | a | term, after the step via `Options(terms=["pbd_dihedral"])`; reached: `neuron_sim.pbd.wiring.pbd_dihedral:35 ops.run("pbd_dihedral")` | manifest rule: wired=True |
| `pbd_directional_damping` | a | term, after the step via `Options(terms=["pbd_directional_damping"])`; reached: `neuron_sim.pbd.wiring.pbd_directional_damping:19 ops.run("pbd_directional_damping")` | manifest rule: wired=True |
| `pbd_distance_plastic` | a | term, after the step via `Options(terms=["pbd_distance_plastic"])`; reached: `neuron_sim.pbd.wiring.pbd_distance_plastic:20 ops.build("pbd_distance_plastic")` | manifest rule: wired=True |
| `pbd_dynamic_coloring` | a | in the step via `Options(advance='pbd_dynamic_coloring')`; reached: `neuron_sim.pbd.wiring.pbd_dynamic_coloring:16 ops.run("pbd_dynamic_coloring")` | manifest rule: wired=True |
| `pbd_dynamic_topology` | a | in the step via `Options(advance='pbd_dynamic_topology')`; reached: `neuron_sim.pbd.wiring.pbd_edge_flip:29 ops.reference("pbd_dynamic_topology")` | manifest rule: wired=True |
| `pbd_edge_flip` | a | term, after the step via `Options(terms=["pbd_edge_flip"])`; reached: `neuron_sim.pbd.wiring.pbd_edge_flip:31 ops.run("pbd_edge_flip")` | manifest rule: wired=True |
| `pbd_edge_refine` | a | term, after the step via `Options(terms=["pbd_edge_refine"])`; reached: `neuron_sim.pbd.wiring.pbd_edge_refine:39 ops.run("pbd_edge_refine")` | manifest rule: wired=True |
| `pbd_face_orientation` | a | term, after the step via `Options(terms=["pbd_face_orientation"])`; reached: `neuron_sim.pbd.wiring.pbd_face_orientation:23 ops.run("pbd_face_orientation")` | manifest rule: wired=True |
| `pbd_frame_alignment` | a | term, after the step via `Options(terms=["pbd_frame_alignment"])`; reached: `neuron_sim.pbd.wiring.pbd_frame_alignment:29 ops.run("pbd_frame_alignment")` | manifest rule: wired=True |
| `pbd_gas_cavity` | a | term, after the step via `Options(terms=["pbd_gas_cavity"])`; reached: `neuron_sim.pbd.wiring.pbd_gas_cavity:22 ops.run("pbd_gas_cavity")` | manifest rule: wired=True |
| `pbd_goal_motion` | a | term, after the step via `Options(terms=["pbd_goal_motion"])`; reached: `neuron_sim.pbd.wiring.pbd_goal_motion:17 ops.run("pbd_goal_motion")` | manifest rule: wired=True |
| `pbd_guide_ring` | a | term, after the step via `Options(terms=["pbd_guide_ring"])`; reached: `neuron_sim.pbd.wiring.pbd_guide_ring:13 ops.run("pbd_guide_ring")` | manifest rule: wired=True |
| `pbd_hanging_nodes` | a | term, after the step via `Options(terms=["pbd_hanging_nodes"])`; reached: `neuron_sim.pbd.wiring.pbd_hanging_nodes:34 ops.run("pbd_hanging_nodes")` | manifest rule: wired=True |
| `pbd_hinge_plastic` | a | term, after the step via `Options(terms=["pbd_hinge_plastic"])`; reached: `neuron_sim.pbd.wiring.pbd_hinge_plastic:22 ops.run("pbd_hinge_plastic")` | manifest rule: wired=True |
| `pbd_inertia_shape` | a | term, after the step via `Options(terms=["pbd_inertia_shape"])`; reached: `neuron_sim.pbd.wiring.pbd_inertia_shape:33 ops.run("pbd_inertia_shape")` | manifest rule: wired=True |
| `pbd_isometric_bend` | a | term, after the step via `Options(terms=["pbd_isometric_bend"])`; reached: `neuron_sim.pbd.wiring.pbd_isometric_bend:23 ops.run("pbd_isometric_bend")` | manifest rule: wired=True |
| `pbd_layer_thickness` | a | term, after the step via `Options(terms=["pbd_layer_thickness"])`; reached: `neuron_sim.pbd.wiring.pbd_layer_thickness:24 ops.run("pbd_layer_thickness")` | manifest rule: wired=True |
| `pbd_local_modes` | a | term, after the step via `Options(terms=["pbd_local_modes"])`; reached: `neuron_sim.pbd.wiring.pbd_local_modes:21 ops.run("pbd_local_modes")` | manifest rule: wired=True |
| `pbd_mass_ports` | a | term, after the step via `Options(terms=["pbd_mass_ports"])`; reached: `neuron_sim.pbd.wiring.pbd_mass_ports:96 ops.run("pbd_mass_ports")` | manifest rule: wired=True |
| `pbd_mass_transfer` | a | term, after the step via `Options(terms=["pbd_mass_transfer"])`; reached: `neuron_sim.pbd.wiring.pbd_mass_transfer:59 ops.run("pbd_mass_transfer")` | manifest rule: wired=True |
| `pbd_material_anchor_path` | a | term, after the step via `Options(terms=["pbd_material_anchor_path"])`; reached: `neuron_sim.pbd.wiring.pbd_material_anchor_path:13 ops.run("pbd_material_anchor_path")` | manifest rule: wired=True |
| `pbd_membrane_plasticity` | a | term, after the step via `Options(terms=["pbd_membrane_plasticity"])`; reached: `neuron_sim.pbd.wiring.pbd_membrane_plasticity:14 ops.run("pbd_membrane_plasticity")` | manifest rule: wired=True |
| `pbd_momentum_restore` | a | term, after the step via `Options(terms=["pbd_momentum_restore"])`; reached: `neuron_sim.pbd.wiring.pbd_momentum_restore:23 ops.run("pbd_momentum_restore")` | manifest rule: wired=True |
| `pbd_moving_boundary` | a | term, after the step via `Options(terms=["pbd_moving_boundary"])`; reached: `neuron_sim.pbd.wiring.pbd_moving_boundary:25 ops.run("pbd_moving_boundary")` | manifest rule: wired=True |
| `pbd_multirate` | a | in the step via `Options(advance='pbd_multirate')`; reached: `neuron_sim.pbd.wiring.pbd_multirate:15 ops.reference("pbd_multirate")` | manifest rule: wired=True |
| `pbd_open_chamber` | a | term, after the step via `Options(terms=["pbd_open_chamber"])`; reached: `neuron_sim.pbd.wiring.pbd_open_chamber:21 ops.run("pbd_open_chamber")` | manifest rule: wired=True |
| `pbd_orientation_anchor` | a | term, after the step via `Options(terms=["pbd_orientation_anchor"])`; reached: `neuron_sim.pbd.wiring.pbd_orientation_anchor:24 ops.run("pbd_orientation_anchor")` | manifest rule: wired=True |
| `pbd_orientation_barrier` | a | term, after the step via `Options(terms=["pbd_orientation_barrier"])`; reached: `neuron_sim.pbd.wiring.pbd_orientation_barrier:24 ops.run("pbd_orientation_barrier")` | manifest rule: wired=True |
| `pbd_overlap_clusters` | a | term, after the step via `Options(terms=["pbd_overlap_clusters"])`; reached: `neuron_sim.pbd.wiring.pbd_overlap_clusters:21 ops.run("pbd_overlap_clusters")` | manifest rule: wired=True |
| `pbd_path_ratio` | a | term, after the step via `Options(terms=["pbd_path_ratio"])`; reached: `neuron_sim.pbd.wiring.pbd_path_ratio:12 ops.run("pbd_path_ratio")` | manifest rule: wired=True |
| `pbd_piston_chamber` | a | term, before the step via `Options(terms=["pbd_piston_chamber"])`; reached: `neuron_sim.pbd.wiring.pbd_piston_chamber:19 ops.build("pbd_piston_chamber")` | manifest rule: wired=True |
| `pbd_principal_limits` | a | term, after the step via `Options(terms=["pbd_principal_limits"])`; reached: `neuron_sim.pbd.wiring.pbd_principal_limits:16 ops.run("pbd_principal_limits")` | manifest rule: wired=True |
| `pbd_pulley_chain` | a | term, after the step via `Options(terms=["pbd_pulley_chain"])`; reached: `neuron_sim.pbd.wiring.pbd_pulley_chain:12 ops.run("pbd_pulley_chain")` | manifest rule: wired=True |
| `pbd_rail_slider` | a | term, after the step via `Options(terms=["pbd_rail_slider"])`; reached: `neuron_sim.pbd.wiring.pbd_rail_slider:12 ops.run("pbd_rail_slider")` | manifest rule: wired=True |
| `pbd_reel_chain` | a | term, after the step via `Options(terms=["pbd_reel_chain"])`; reached: `neuron_sim.pbd.wiring.pbd_reel_chain:13 ops.run("pbd_reel_chain")` | manifest rule: wired=True |
| `pbd_region_centroid` | a | term, after the step via `Options(terms=["pbd_region_centroid"])`; reached: `neuron_sim.pbd.wiring.pbd_region_centroid:23 ops.run("pbd_region_centroid")` | manifest rule: wired=True |
| `pbd_region_gap` | a | term, after the step via `Options(terms=["pbd_region_gap"])`; reached: `neuron_sim.pbd.wiring.pbd_region_gap:13 ops.run("pbd_region_gap")` | manifest rule: wired=True |
| `pbd_region_iterations` | a | in the step via `Options(advance='pbd_region_iterations')`; reached: `neuron_sim.pbd.wiring.pbd_region_iterations:21 ops.run("pbd_region_iterations")` | manifest rule: wired=True |
| `pbd_region_twist` | a | term, after the step via `Options(terms=["pbd_region_twist"])`; reached: `neuron_sim.pbd.wiring.pbd_region_twist:16 ops.build("pbd_region_twist")` | manifest rule: wired=True |
| `pbd_region_volume` | a | term, after the step via `Options(terms=["pbd_region_volume"])`; reached: `neuron_sim.pbd.wiring.pbd_region_volume:20 ops.run("pbd_region_volume")` | manifest rule: wired=True |
| `pbd_release_energy` | a | term, before the step via `Options(terms=["pbd_release_energy"])`; reached: `neuron_sim.pbd.wiring.pbd_release_energy:22 ops.run("pbd_release_energy")` | manifest rule: wired=True |
| `pbd_shape_matching` | a | term, after the step via `Options(terms=["pbd_shape_matching"])`; reached: `neuron_sim.pbd.wiring.pbd_shape_matching:21 ops.run("pbd_shape_matching")` | manifest rule: wired=True |
| `pbd_shear` | a | term, after the step via `Options(terms=["pbd_shear"])`; reached: `neuron_sim.pbd.wiring.pbd_shear:23 ops.run("pbd_shear")` | manifest rule: wired=True |
| `pbd_slack_pool` | a | term, after the step via `Options(terms=["pbd_slack_pool"])`; reached: `neuron_sim.pbd.wiring.pbd_slack_pool:12 ops.run("pbd_slack_pool")` | manifest rule: wired=True |
| `pbd_strain_limit` | a | term, after the step via `Options(terms=["pbd_strain_limit"])`; reached: `neuron_sim.pbd.wiring.pbd_strain_limit:20 ops.run("pbd_strain_limit")` | manifest rule: wired=True |
| `pbd_surface_bind` | a | term, after the step via `Options(terms=["pbd_surface_bind"])`; reached: `neuron_sim.pbd.wiring.pbd_surface_bind:26 ops.run("pbd_surface_bind")` | manifest rule: wired=True |
| `pbd_surface_fiber` | a | term, after the step via `Options(terms=["pbd_surface_fiber"])`; reached: `neuron_sim.pbd.wiring.pbd_surface_fiber:41 ops.locate("pbd_surface_fiber")` | manifest rule: wired=True |
| `pbd_surface_growth` | a | term, after the step via `Options(terms=["pbd_surface_growth"])`; reached: `neuron_sim.pbd.wiring.pbd_surface_growth:11 ops.locate("pbd_surface_growth")` | manifest rule: wired=True |
| `pbd_surface_slider` | a | term, after the step via `Options(terms=["pbd_surface_slider"])`; reached: `neuron_sim.pbd.wiring.pbd_surface_slider:32 ops.run("pbd_surface_slider")` | manifest rule: wired=True |
| `pbd_surface_volume` | a | term, after the step via `Options(terms=["pbd_surface_volume"])`; reached: `neuron_sim.pbd.wiring.pbd_surface_volume:13 ops.run("pbd_surface_volume")` | manifest rule: wired=True |
| `pbd_tet_fiber_strain` | a | term, after the step via `Options(terms=["pbd_tet_fiber_strain"])`; reached: `neuron_sim.pbd.wiring.pbd_tet_fiber_strain:25 ops.run("pbd_tet_fiber_strain")` | manifest rule: wired=True |
| `pbd_tet_shear` | a | term, after the step via `Options(terms=["pbd_tet_shear"])`; reached: `neuron_sim.pbd.wiring.pbd_tet_shear:16 ops.run("pbd_tet_shear")` | manifest rule: wired=True |
| `pbd_thermal_strain` | a | term, after the step via `Options(terms=["pbd_thermal_strain"])`; reached: `neuron_sim.pbd.wiring.pbd_thermal_strain:17 ops.run("pbd_thermal_strain")` | manifest rule: wired=True |
| `pbd_transverse_contraction` | a | term, after the step via `Options(terms=["pbd_transverse_contraction"])`; reached: `neuron_sim.pbd.wiring.pbd_transverse_contraction:16 ops.run("pbd_transverse_contraction")` | manifest rule: wired=True |
| `pbd_travelling_mass` | a | term, after the step via `Options(terms=["pbd_travelling_mass"])`; reached: `neuron_sim.pbd.wiring.pbd_travelling_mass:46 ops.run("pbd_travelling_mass")` | manifest rule: wired=True |
| `pbd_triangle_conformal` | a | term, after the step via `Options(terms=["pbd_triangle_conformal"])`; reached: `neuron_sim.pbd.wiring.pbd_triangle_conformal:23 ops.run("pbd_triangle_conformal")` | manifest rule: wired=True |
| `pbd_vector_angle_limits` | a | term, after the step via `Options(terms=["pbd_vector_angle_limits"])`; reached: `neuron_sim.pbd.wiring.pbd_vector_angle_limits:16 ops.run("pbd_vector_angle_limits")` | manifest rule: wired=True |
| `pbd_velocity_tangent` | a | term, after the step via `Options(terms=["pbd_velocity_tangent"])`; reached: `neuron_sim.pbd.wiring.pbd_velocity_tangent:23 ops.run("pbd_velocity_tangent")` | manifest rule: wired=True |
| `pbd_volume_ratio` | a | term, after the step via `Options(terms=["pbd_volume_ratio"])`; reached: `neuron_sim.pbd.wiring.pbd_volume_ratio:20 ops.run("pbd_volume_ratio")` | manifest rule: wired=True |
| `pbd_volume_relaxation` | a | term, after the step via `Options(terms=["pbd_volume_relaxation"])`; reached: `neuron_sim.pbd.wiring.pbd_volume_relaxation:12 ops.build("pbd_volume_relaxation")` | manifest rule: wired=True |
| `pbd_volume_smoothing` | a | term, after the step via `Options(terms=["pbd_volume_smoothing"])`; reached: `neuron_sim.pbd.wiring.pbd_volume_smoothing:13 ops.run("pbd_volume_smoothing")` | manifest rule: wired=True |
| `pbd_volume_step` | a | term, after the step via `Options(terms=["pbd_volume_step"])`; reached: `neuron_sim.pbd.wiring.pbd_volume_step:22 ops.run("pbd_volume_step")` | manifest rule: wired=True |
| `pbd_weave_lock` | a | term, after the step via `Options(terms=["pbd_weave_lock"])`; reached: `neuron_sim.pbd.wiring.pbd_weave_lock:27 ops.run("pbd_weave_lock")` | manifest rule: wired=True |
| `pbd_woven_response` | a | term, after the step via `Options(terms=["pbd_woven_response"])`; reached: `neuron_sim.pbd.wiring.pbd_woven_response:27 ops.run("pbd_woven_response")` | manifest rule: wired=True |
| `pbd_zip_front` | a | term, after the step via `Options(terms=["pbd_zip_front"])`; reached: `neuron_sim.pbd.wiring.pbd_zip_front:23 ops.run("pbd_zip_front")` | manifest rule: wired=True |

### sensors

| Operator | Class | Evidence | Action |
|---|---|---|---|
| `actuator_work_view` | a | sim.query via `sim.query("actuator_work_view", ...)`; reached: `neuron_sim.sensors.wiring.actuator_work_view:22 ops.run("actuator_work_view")` | manifest rule: wired=True |
| `body_group_momentum` | a | sim.query via `sim.query("body_group_momentum", ...)`; reached: `neuron_sim.sensors.wiring.body_group_momentum:36 ops.run("body_group_momentum")` | manifest rule: wired=True |
| `contact_geometry_unreduced` | a | building block of `contact_unreduced_force`; reached: `neuron_sim.sensors.contact.contact_unreduced_force imports neuron_sim.sensors.contact.contact_geometry_unreduced`; table row is standalone (no step runs it) for the operator itself | manifest rule: wired=True |
| `contact_netforce_writeback` | a | building block of `neuron_sim.sensors.wiring.postconstraint_contact_net_direction`; reached: `neuron_sim.sensors.wiring.postconstraint_contact_net_direction:20 ops.locate("contact_netforce_writeback")`; table row is standalone (no step runs it) for the operator itself | manifest rule: wired=True |
| `contact_report` | a | sim.query via `sim.query("contact_report", ...)`; reached: `neuron_sim.sensors.wiring.contact_report:36 ops.locate("contact_report")` | manifest rule: wired=True |
| `contact_unreduced_force` | a | building block of `neuron_sim.sensors.wiring.sensor_acc_mixed_writeback`; reached: `neuron_sim.sensors.wiring.sensor_acc_mixed_writeback:17 ops.locate("contact_unreduced_force")`; table row is standalone (no step runs it) for the operator itself | manifest rule: wired=True |
| `depth_measurement_randomization` | a | sim.tool via `sim.tool("depth_measurement_randomization", ...)`; reached: `neuron_sim.sensors.wiring.depth_measurement_randomization:28 ops.run("depth_measurement_randomization")` | manifest rule: wired=True |
| `depth_point_view` | a | sim.query via `sim.query("depth_point_view", ...)`; reached: `neuron_sim.sensors.wiring.depth_point_view:59 ops.run("depth_point_view")` | manifest rule: wired=True |
| `elastic_energy_view` | a | sim.query via `sim.query("elastic_energy_view", ...)`; reached: `neuron_sim.sensors.wiring.elastic_energy_view:18 ops.run("elastic_energy_view")` | manifest rule: wired=True |
| `env_observation_layout` | a | sim.tool via `sim.tool("env_observation_layout", ...)`; reached: `neuron_sim.sensors.wiring.env_observation_layout:18 ops.run("env_observation_layout")` | manifest rule: wired=True |
| `first_contact_wrench` | a | building block of `contact_report`; reached: `neuron_sim.sensors.contact.contact_report.kernel imports neuron_sim.sensors.contact.first_contact_wrench`; table row is standalone (no step runs it) for the operator itself | manifest rule: wired=True |
| `gravity_attitude_fusion` | a | sim.query via `sim.query("gravity_attitude_fusion", ...)`; reached: `neuron_sim.sensors.wiring.gravity_attitude_fusion:60 ops.run("gravity_attitude_fusion")` | manifest rule: wired=True |
| `gravity_energy_view` | a | sim.query via `sim.query("gravity_energy_view", ...)`; reached: `neuron_sim.sensors.wiring.gravity_energy_view:47 ops.run("gravity_energy_view")` | manifest rule: wired=True |
| `group_observation_stats` | a | sim.query via `sim.query("group_observation_stats", ...)`; reached: `neuron_sim.sensors.wiring.group_observation_stats:30 ops.run("group_observation_stats")` | manifest rule: wired=True |
| `group_wrench_view` | a | sim.query via `sim.query("group_wrench_view", ...)`; reached: `neuron_sim.sensors.wiring.group_wrench_view:77 ops.run("group_wrench_view")` | manifest rule: wired=True |
| `imu_noise_process` | a | in the step via `Options(imu_noise_process=...)`; reached: `neuron_sim.sensors.wiring.imu_noise_process:54 ops.run("imu_noise_process")` | manifest rule: wired=True |
| `imu_specific_force` | a | sim.query via `sim.query("imu_specific_force", ...)`; reached: `neuron_sim.sensors.wiring.imu_specific_force:88 ops.run("imu_specific_force")` | manifest rule: wired=True |
| `instance_pixel_view` | a | sim.query via `sim.query("instance_pixel_view", ...)`; reached: `neuron_sim.sensors.wiring.instance_pixel_view:27 ops.run("instance_pixel_view")` | manifest rule: wired=True |
| `joint_load_envelope` | a | sim.query via `sim.query("joint_load_envelope", ...)`; reached: `neuron_sim.sensors.wiring.joint_load_envelope:25 ops.run("joint_load_envelope")` | manifest rule: wired=True |
| `joint_state_delta` | a | sim.query via `sim.query("joint_state_delta", ...)`; reached: `neuron_sim.sensors.wiring.joint_state_delta:13 ops.run("joint_state_delta")` | manifest rule: wired=True |
| `joint_trajectory_view` | a | sim.query via `sim.query("joint_trajectory_view", ...)`; reached: `neuron_sim.sensors.wiring.joint_trajectory_view:14 ops.run("joint_trajectory_view")` | manifest rule: wired=True |
| `joint_work_ledger` | a | sim.query via `sim.query("joint_work_ledger", ...)`; reached: `neuron_sim.sensors.wiring.joint_work_ledger:21 ops.run("joint_work_ledger")` | manifest rule: wired=True |
| `marker_camera_view` | a | sim.query via `sim.query("marker_camera_view", ...)`; reached: `neuron_sim.sensors.wiring.marker_camera_view:24 ops.run("marker_camera_view")` | manifest rule: wired=True |
| `observation_decimator` | a | in the step via `Options(observation_decimator=...)`; reached: `neuron_sim.sensors.wiring.observation_decimator:47 ops.run("observation_decimator")` | manifest rule: wired=True |
| `observation_derivative` | a | sim.query via `sim.query("observation_derivative", ...)`; reached: `neuron_sim.sensors.wiring.observation_derivative:16 ops.run("observation_derivative")` | manifest rule: wired=True |
| `observation_noise` | a | in the step via `Options(observation_noise=...)`; reached: `neuron_sim.sensors.wiring.observation_noise:39 ops.run("observation_noise")` | manifest rule: wired=True |
| `observation_pack` | a | sim.tool via `sim.tool("observation_pack", ...)`; reached: `neuron_sim.sensors.wiring.observation_pack:32 ops.entry("observation_pack")` | manifest rule: wired=True |
| `observation_packet_view` | a | sim.tool via `sim.tool("observation_packet_view", ...)`; reached: `neuron_sim.sensors.wiring.observation_packet_view:18 ops.run("observation_packet_view")` | manifest rule: wired=True |
| `observation_schedule` | a | building block of `sensor_schedule`; reached: `neuron_sim.sensors.core.sensor_schedule.kernel imports neuron_sim.sensors.observation.observation_schedule` | manifest rule: wired=True |
| `observation_stats` | a | sim.query via `sim.query("observation_stats", ...)`; reached: `neuron_sim.sensors.wiring.observation_stats:24 ops.run("observation_stats")` | manifest rule: wired=True |
| `observation_time_align` | a | sim.query via `sim.query("observation_time_align", ...)`; reached: `neuron_sim.sensors.wiring.observation_time_align:16 ops.run("observation_time_align")` | manifest rule: wired=True |
| `observation_time_view` | a | sim.query via `sim.query("observation_time_view", ...)`; reached: `neuron_sim.sensors.wiring.observation_time_view:16 ops.run("observation_time_view")` | manifest rule: wired=True |
| `observation_validity` | a | sim.tool via `sim.tool("observation_validity", ...)`; reached: `neuron_sim.sensors.solver:208 table row tool, ns.ops.run by name` | manifest rule: wired=True |
| `observation_window` | a | sim.query via `sim.query("observation_window", ...)`; reached: `neuron_sim.sensors.wiring.observation_window:23 ops.run("observation_window")` | manifest rule: wired=True |
| `orientation_history_view` | a | sim.query via `sim.query("orientation_history_view", ...)`; reached: `neuron_sim.sensors.wiring.orientation_history_view:30 ops.run("orientation_history_view")` | manifest rule: wired=True |
| `pose_measurement_update` | a | sim.query via `sim.query("pose_measurement_update", ...)`; reached: `neuron_sim.sensors.solver:214 table row query, ns.ops.run by name` | manifest rule: wired=True |
| `postconstraint_contact_net_direction` | a | in the step via `Options(writeback='postconstraint_contact_net_direction')`; reached: `neuron_sim.sensors.wiring.postconstraint_contact_net_direction:14 SEGMENT constant "postconstraint_contact_net_direction"` | manifest rule: wired=True |
| `relative_acceleration_view` | a | sim.query via `sim.query("relative_acceleration_view", ...)`; reached: `neuron_sim.sensors.wiring.relative_acceleration_view:35 ops.run("relative_acceleration_view")` | manifest rule: wired=True |
| `relative_body_view` | a | sim.query via `sim.query("relative_body_view", ...)`; reached: `neuron_sim.sensors.wiring.relative_body_view:24 ops.run("relative_body_view")` | manifest rule: wired=True |
| `relative_observation` | a | sim.query via `sim.query("relative_observation", ...)`; reached: `neuron_sim.sensors.wiring.relative_observation:23 ops.run("relative_observation")` | manifest rule: wired=True |
| `rolling_camera_projection` | a | sim.query via `sim.query("rolling_camera_projection", ...)`; reached: `neuron_sim.sensors.wiring.rolling_camera_projection:71 ops.run("rolling_camera_projection")` | manifest rule: wired=True |
| `rolling_shutter_view` | a | sim.query via `sim.query("rolling_shutter_view", ...)`; reached: `neuron_sim.sensors.wiring.rolling_shutter_view:31 ops.run("rolling_shutter_view")` | manifest rule: wired=True |
| `scalar_observation_fusion` | a | sim.query via `sim.query("scalar_observation_fusion", ...)`; reached: `neuron_sim.sensors.wiring.scalar_observation_fusion:24 ops.run("scalar_observation_fusion")` | manifest rule: wired=True |
| `sensor_acc_mixed_writeback` | a | in the step via `Options(writeback='sensor_acc_mixed_writeback')`; reached: `neuron_sim.sensors.wiring.sensor_acc_mixed_writeback:11 SEGMENT constant "sensor_acc_mixed_writeback"` | manifest rule: wired=True |
| `sensor_calibration_batch` | a | in the step via `Options(sensor_calibration_batch=...)`; reached: `neuron_sim.sensors.wiring.sensor_calibration_batch:87 ops.run("sensor_calibration_batch")` | manifest rule: wired=True |
| `sensor_crosstalk_randomization` | a | in the step via `Options(sensor_crosstalk_randomization=...)`; reached: `neuron_sim.sensors.wiring.sensor_crosstalk_randomization:57 ops.run("sensor_crosstalk_randomization")` | manifest rule: wired=True |
| `sensor_digitizer` | a | in the step via `Options(sensor_digitizer=...)`; reached: `neuron_sim.sensors.wiring.sensor_digitizer:39 ops.run("sensor_digitizer")` | manifest rule: wired=True |
| `sensor_drift_process` | a | in the step via `Options(sensor_drift_process=...)`; reached: `neuron_sim.sensors.wiring.sensor_drift_process:40 ops.run("sensor_drift_process")` | manifest rule: wired=True |
| `sensor_frame_indices` | b | table row standalone: building block of resident observation programs; no step builds one. Host planning table for a resident program that no step builds; no consumer in the package, only its own test. | leave as by-name |
| `sensor_input_versions` | b | table row standalone: building block of resident observation programs; no step builds one. Host table of resident observation programs; uses sensor_stage_inputs; only its own test calls it. | leave as by-name |
| `sensor_mount_randomization` | a | sim.tool via `sim.tool("sensor_mount_randomization", ...)`; reached: `neuron_sim.sensors.wiring.sensor_mount_randomization:35 ops.run("sensor_mount_randomization")` | manifest rule: wired=True |
| `sensor_output_bindings` | b | table row standalone: building block of resident observation programs; no step builds one. Host planning table for a resident program that no step builds; no consumer in the package, only its own test. | leave as by-name |
| `sensor_shared_derivations` | b | table row standalone: building block of resident observation programs; no step builds one. Host planning table for a resident program that no step builds; no consumer in the package, only its own test. | leave as by-name |
| `sensor_stage_inputs` | b | table row standalone: building block of resident observation programs; no step builds one. Host table of resident observation programs; its only in-package consumer is sensor_input_versions, itself by-name only. | leave as by-name |
| `sensor_touch` | a | building block of `touch_sensor`; reached: `neuron_sim.sensors.core.touch_sensor.static:7 Binding("sensor_touch")` | manifest rule: wired=True |
| `support_phase_view` | a | sim.query via `sim.query("support_phase_view", ...)`; reached: `neuron_sim.sensors.wiring.support_phase_view:33 ops.reference("support_phase_view")` | manifest rule: wired=True |
| `task_velocity_view` | a | sim.query via `sim.query("task_velocity_view", ...)`; reached: `neuron_sim.sensors.wiring.task_velocity_view:32 ops.run("task_velocity_view")` | manifest rule: wired=True |
| `task_wrench_view` | a | sim.query via `sim.query("task_wrench_view", ...)`; reached: `neuron_sim.sensors.wiring.task_wrench_view:48 ops.run("task_wrench_view")` | manifest rule: wired=True |
| `trajectory_error_view` | a | sim.query via `sim.query("trajectory_error_view", ...)`; reached: `neuron_sim.sensors.wiring.trajectory_error_view:30 ops.run("trajectory_error_view")` | manifest rule: wired=True |
| `view_channel_covariance` | a | sim.query via `sim.query("view_channel_covariance", ...)`; reached: `neuron_sim.sensors.wiring.view_channel_covariance:24 ops.run("view_channel_covariance")` | manifest rule: wired=True |
| `view_channel_lag` | a | sim.query via `sim.query("view_channel_lag", ...)`; reached: `neuron_sim.sensors.wiring.view_channel_lag:38 ops.run("view_channel_lag")` | manifest rule: wired=True |
| `view_circular_stats` | a | sim.query via `sim.query("view_circular_stats", ...)`; reached: `neuron_sim.sensors.wiring.view_circular_stats:19 ops.run("view_circular_stats")` | manifest rule: wired=True |
| `view_dwell_events` | a | sim.query via `sim.query("view_dwell_events", ...)`; reached: `neuron_sim.sensors.wiring.view_dwell_events:23 ops.run("view_dwell_events")` | manifest rule: wired=True |
| `view_frame_handover` | a | sim.query via `sim.query("view_frame_handover", ...)`; reached: `neuron_sim.sensors.wiring.view_frame_handover:30 ops.run("view_frame_handover")` | manifest rule: wired=True |
| `view_imu_preintegration` | a | sim.query via `sim.query("view_imu_preintegration", ...)`; reached: `neuron_sim.sensors.wiring.view_imu_preintegration:46 ops.run("view_imu_preintegration")` | manifest rule: wired=True |
| `view_joint_margins` | a | sim.query via `sim.query("view_joint_margins", ...)`; reached: `neuron_sim.sensors.wiring.view_joint_margins:31 ops.run("view_joint_margins")` | manifest rule: wired=True |
| `view_kinetic_partition` | a | sim.query via `sim.query("view_kinetic_partition", ...)`; reached: `neuron_sim.sensors.wiring.view_kinetic_partition:46 ops.run("view_kinetic_partition")` | manifest rule: wired=True |
| `view_material_points` | a | sim.query via `sim.query("view_material_points", ...)`; reached: `neuron_sim.sensors.wiring.view_material_points:63 ops.run("view_material_points")` | manifest rule: wired=True |
| `view_moving_axes` | a | sim.query via `sim.query("view_moving_axes", ...)`; reached: `neuron_sim.sensors.wiring.view_moving_axes:16 ops.run("view_moving_axes")` | manifest rule: wired=True |
| `view_support_wrench` | a | sim.query via `sim.query("view_support_wrench", ...)`; reached: `neuron_sim.sensors.wiring.view_support_wrench:76 ops.run("view_support_wrench")` | manifest rule: wired=True |
| `view_window_quantiles` | a | sim.query via `sim.query("view_window_quantiles", ...)`; reached: `neuron_sim.sensors.wiring.view_window_quantiles:18 ops.run("view_window_quantiles")` | manifest rule: wired=True |

### mpm

| Operator | Class | Evidence | Action |
|---|---|---|---|
| `mpm_adaptive_transfer` | a | in the step via `Options(transfer='mpm_adaptive_transfer')`; reached: `neuron_sim.mpm.wiring.mpm_adaptive_transfer:38 ops.reference("mpm_adaptive_transfer")` | manifest rule: wired=True |
| `mpm_affine_resample` | a | sim.tool via `sim.tool("mpm_affine_resample", ...)`; reached: `neuron_sim.mpm.wiring.mpm_affine_resample:30 ops.reference("mpm_affine_resample")` | manifest rule: wired=True |
| `mpm_angular_ledger` | a | sim.query via `sim.query("mpm_angular_ledger", ...)`; reached: `neuron_sim.mpm.wiring.mpm_angular_ledger:70 ops.reference("mpm_angular_ledger")` | manifest rule: wired=True |
| `mpm_aniso_expansion` | a | in the step via `Options(stress='mpm_aniso_expansion')`; reached: `neuron_sim.mpm.wiring.mpm_aniso_expansion:24 ops.reference("mpm_aniso_expansion")` | manifest rule: wired=True |
| `mpm_boundary_reactions` | a | sim.query via `sim.query("mpm_boundary_reactions", ...)`; reached: `neuron_sim.mpm.wiring.mpm_boundary_reactions:76 ops.reference("mpm_boundary_reactions")` | manifest rule: wired=True |
| `mpm_cell_resample` | a | sim.tool via `sim.tool("mpm_cell_resample", ...)`; reached: `neuron_sim.mpm.wiring.mpm_recirculation:39 ops.reference("mpm_cell_resample")` | manifest rule: wired=True |
| `mpm_combined_heat_boundary` | a | term, after the step via `Options(terms=["mpm_combined_heat_boundary"])`; reached: `neuron_sim.mpm.wiring.mpm_combined_heat_boundary:31 ops.reference("mpm_combined_heat_boundary")` | manifest rule: wired=True |
| `mpm_contact_heat_network` | a | term, after the step via `Options(terms=["mpm_contact_heat_network"])`; reached: `neuron_sim.mpm.wiring.mpm_contact_heat_network:25 ops.reference("mpm_contact_heat_network")` | manifest rule: wired=True |
| `mpm_convected_domain` | a | in the step via `Options(transfer='mpm_convected_domain')`; reached: `neuron_sim.mpm.wiring.mpm_convected_domain:34 ops.reference("mpm_convected_domain")` | manifest rule: wired=True |
| `mpm_convective_heat` | a | term, after the step via `Options(terms=["mpm_convective_heat"])`; reached: `neuron_sim.mpm.wiring.mpm_convective_heat:25 ops.reference("mpm_convective_heat")` | manifest rule: wired=True |
| `mpm_damage` | a | in the step via `Options(stress='mpm_damage')`; reached: `neuron_sim.mpm.wiring.mpm_damage:25 ops.reference("mpm_damage")` | manifest rule: wired=True |
| `mpm_deviatoric_plasticity` | a | in the step via `Options(stress='mpm_deviatoric_plasticity')`; reached: `neuron_sim.mpm.wiring.mpm_deviatoric_plasticity:31 ops.reference("mpm_deviatoric_plasticity")` | manifest rule: wired=True |
| `mpm_directional_heat` | a | term, after the step via `Options(terms=["mpm_directional_heat"])`; reached: `neuron_sim.mpm.wiring.mpm_directional_heat:28 ops.reference("mpm_directional_heat")` | manifest rule: wired=True |
| `mpm_domain_transfer` | a | in the step via `Options(transfer='mpm_domain_transfer')`; reached: `neuron_sim.mpm.wiring.mpm_domain_transfer:30 ops.reference("mpm_domain_transfer")` | manifest rule: wired=True |
| `mpm_fiber_remesh` | a | sim.tool via `sim.tool("mpm_fiber_remesh", ...)`; reached: `neuron_sim.mpm.wiring.mpm_fiber_remesh:56 ops.reference("mpm_fiber_remesh")` | manifest rule: wired=True |
| `mpm_flip_transfer` | a | in the step via `Options(transfer='mpm_flip_transfer')`; reached: `neuron_sim.mpm.wiring.mpm_flip_transfer:38 ops.reference("mpm_flip_transfer")` | manifest rule: wired=True |
| `mpm_fluid_stress` | a | in the step via `Options(stress='mpm_fluid_stress')`; reached: `neuron_sim.mpm.wiring.mpm_fluid_stress:29 ops.reference("mpm_fluid_stress")` | manifest rule: wired=True |
| `mpm_frame_remesh` | a | sim.tool via `sim.tool("mpm_frame_remesh", ...)`; reached: `neuron_sim.mpm.wiring.mpm_frame_remesh:48 ops.reference("mpm_frame_remesh")` | manifest rule: wired=True |
| `mpm_frictional_yield` | a | in the step via `Options(stress='mpm_frictional_yield')`; reached: `neuron_sim.mpm.wiring.mpm_frictional_yield:42 ops.reference("mpm_frictional_yield")` | manifest rule: wired=True |
| `mpm_gap_conductance` | a | term, after the step via `Options(terms=["mpm_gap_conductance"])`; reached: `neuron_sim.mpm.wiring.mpm_gap_conductance:30 ops.reference("mpm_gap_conductance")` | manifest rule: wired=True |
| `mpm_gas_energy` | a | in the step via `Options(stress='mpm_gas_energy')`; reached: `neuron_sim.mpm.wiring.mpm_gas_energy:28 ops.reference("mpm_gas_energy")` | manifest rule: wired=True |
| `mpm_gradient_fit` | a | in the step via `Options(gradient='mpm_gradient_fit')`; reached: `neuron_sim.mpm.wiring.mpm_gradient_fit:23 ops.reference("mpm_gradient_fit")` | manifest rule: wired=True |
| `mpm_grid_recenter` | a | in the step via `Options(transfer='mpm_grid_recenter')`; reached: `neuron_sim.mpm.wiring.mpm_grid_recenter:38 ops.reference("mpm_grid_recenter")` | manifest rule: wired=True |
| `mpm_grid_transfer` | a | sim.query via `sim.query("mpm_grid_transfer", ...)`; reached: `neuron_sim.mpm.wiring.mpm_grid_transfer:41 ops.reference("mpm_grid_transfer")` | manifest rule: wired=True |
| `mpm_heat_capacity_curve` | a | building block of `mpm_fem_surface_heat`; reached: `neuron_sim.coupling.deformable.mpm_fem_surface_heat.kernel imports neuron_sim.mpm.thermal.mpm_heat_capacity_curve`; table row is standalone (enthalpy-temperature curve of a material, called by mpm_source_boundary_path, mpm_thermal_inlet and mpm_thermal_remesh and by the MPM heat couplings of ns.coupling) for the operator itself | manifest rule: wired=True |
| `mpm_heat_transfer` | a | term, after the step via `Options(terms=["mpm_heat_transfer"])`; reached: `neuron_sim.coupling.wiring.sph_mpm_heat_exchange:48 ops.reference("mpm_heat_transfer")` | manifest rule: wired=True |
| `mpm_history_remap` | a | sim.tool via `sim.tool("mpm_history_remap", ...)`; reached: `neuron_sim.mpm.wiring.mpm_history_remap:50 ops.reference("mpm_history_remap")` | manifest rule: wired=True |
| `mpm_inlet_spawn` | a | term, after the step via `Options(terms=["mpm_inlet_spawn"])`; reached: `neuron_sim.mpm.wiring.mpm_inlet_spawn:36 ops.reference("mpm_inlet_spawn")` | manifest rule: wired=True |
| `mpm_interface_dissipation` | a | in the step via `Options(force_terms=('mpm_interface_dissipation',))`; reached: `neuron_sim.mpm.wiring.mpm_interface_dissipation:61 ops.reference("mpm_interface_dissipation")` | manifest rule: wired=True |
| `mpm_joint_resample` | a | sim.tool via `sim.tool("mpm_joint_resample", ...)`; reached: `neuron_sim.mpm.wiring.mpm_joint_resample:55 ops.reference("mpm_joint_resample")` | manifest rule: wired=True |
| `mpm_material_coarsen` | a | sim.tool via `sim.tool("mpm_material_coarsen", ...)`; reached: `neuron_sim.mpm.wiring.mpm_material_coarsen:28 ops.reference("mpm_material_coarsen")` | manifest rule: wired=True |
| `mpm_mixed_boundary` | a | in the step via `Options(transfer='mpm_mixed_boundary')`; reached: `neuron_sim.mpm.wiring.mpm_mixed_boundary:35 ops.reference("mpm_mixed_boundary")` | manifest rule: wired=True |
| `mpm_moving_domain` | a | in the step via `Options(transfer='mpm_moving_domain')`; reached: `neuron_sim.mpm.wiring.mpm_moving_domain:37 ops.reference("mpm_moving_domain")` | manifest rule: wired=True |
| `mpm_moving_grid` | a | in the step via `Options(transfer='mpm_moving_grid')`; reached: `neuron_sim.mpm.wiring.mpm_frame_remesh:30 ops.reference("mpm_moving_grid")` | manifest rule: wired=True |
| `mpm_moving_heat` | a | term, after the step via `Options(terms=["mpm_moving_heat"])`; reached: `neuron_sim.mpm.wiring.mpm_moving_heat:32 ops.reference("mpm_moving_heat")` | manifest rule: wired=True |
| `mpm_multimaterial` | a | in the step via `Options(grid_solve='mpm_multimaterial')`; reached: `neuron_sim.mpm.wiring.mpm_multimaterial:39 ops.reference("mpm_multimaterial")` | manifest rule: wired=True |
| `mpm_open_port` | a | term, after the step via `Options(terms=["mpm_open_port"])`; reached: `neuron_sim.mpm.wiring.mpm_recirculation:44 ops.reference("mpm_open_port")` | manifest rule: wired=True |
| `mpm_particle_domain` | a | in the step via `Options(transfer='mpm_particle_domain')`; reached: `neuron_sim.mpm.wiring.mpm_particle_domain:36 ops.reference("mpm_particle_domain")` | manifest rule: wired=True |
| `mpm_particle_refine` | a | sim.tool via `sim.tool("mpm_particle_refine", ...)`; reached: `neuron_sim.mpm.wiring.mpm_particle_refine:48 ops.reference("mpm_particle_refine")` | manifest rule: wired=True |
| `mpm_periodic_transfer` | a | in the step via `Options(transfer='mpm_periodic_transfer')`; reached: `neuron_sim.mpm.wiring.mpm_periodic_transfer:36 ops.reference("mpm_periodic_transfer")` | manifest rule: wired=True |
| `mpm_phase_enthalpy` | a | term, after the step via `Options(terms=["mpm_phase_enthalpy"])`; reached: `neuron_sim.mpm.wiring.mpm_phase_enthalpy:25 ops.reference("mpm_phase_enthalpy")` | manifest rule: wired=True |
| `mpm_phase_exchange` | a | in the step via `Options(grid_solve='mpm_phase_exchange')`; reached: `neuron_sim.mpm.wiring.mpm_phase_exchange:37 ops.reference("mpm_phase_exchange")` | manifest rule: wired=True |
| `mpm_phase_stress` | a | in the step via `Options(stress='mpm_phase_stress')`; reached: `neuron_sim.mpm.wiring.mpm_phase_stress:39 ops.reference("mpm_phase_stress")` | manifest rule: wired=True |
| `mpm_plastic_heat` | a | in the step via `Options(force_terms=('mpm_plastic_heat',))`; reached: `neuron_sim.mpm.wiring.mpm_plastic_heat:32 ops.reference("mpm_plastic_heat")` | manifest rule: wired=True |
| `mpm_porosity_evolution` | a | in the step via `Options(grid_solve='mpm_porosity_evolution')`; reached: `neuron_sim.mpm.wiring.mpm_porosity_evolution:40 ops.reference("mpm_porosity_evolution")` | manifest rule: wired=True |
| `mpm_porous_region` | a | in the step via `Options(velocity_terms=('mpm_porous_region',))`; reached: `neuron_sim.mpm.wiring.mpm_porous_region:45 ops.reference("mpm_porous_region")` | manifest rule: wired=True |
| `mpm_pressure_work` | a | in the step via `Options(force_terms=('mpm_pressure_work',))`; reached: `neuron_sim.mpm.wiring.mpm_pressure_work:28 ops.reference("mpm_pressure_work")` | manifest rule: wired=True |
| `mpm_radiative_boundary` | a | term, after the step via `Options(terms=["mpm_radiative_boundary"])`; reached: `neuron_sim.mpm.wiring.mpm_radiative_boundary:23 ops.reference("mpm_radiative_boundary")` | manifest rule: wired=True |
| `mpm_recirculation` | a | term, after the step via `Options(terms=["mpm_recirculation"])`; reached: `neuron_sim.mpm.wiring.mpm_recirculation:48 ops.reference("mpm_recirculation")` | manifest rule: wired=True |
| `mpm_return_energy_limit` | a | in the step via `Options(particle_terms=('mpm_return_energy_limit',))`; reached: `neuron_sim.mpm.wiring.mpm_return_energy_limit:30 ops.reference("mpm_return_energy_limit")` | manifest rule: wired=True |
| `mpm_solutal_strain` | a | in the step via `Options(stress='mpm_solutal_strain')`; reached: `neuron_sim.mpm.wiring.mpm_solutal_strain:28 ops.reference("mpm_solutal_strain")` | manifest rule: wired=True |
| `mpm_source_boundary_path` | a | term, after the step via `Options(terms=["mpm_source_boundary_path"])`; reached: `neuron_sim.mpm.wiring.mpm_source_boundary_path:47 ops.reference("mpm_source_boundary_path")` | manifest rule: wired=True |
| `mpm_spatial_load` | a | in the step via `Options(force_terms=('mpm_spatial_load',))`; reached: `neuron_sim.mpm.wiring.mpm_spatial_load:38 ops.reference("mpm_spatial_load")` | manifest rule: wired=True |
| `mpm_species_partition` | a | term, after the step via `Options(terms=["mpm_species_partition"])`; reached: `neuron_sim.mpm.wiring.mpm_species_partition:24 ops.reference("mpm_species_partition")` | manifest rule: wired=True |
| `mpm_species_transport` | a | term, after the step via `Options(terms=["mpm_species_transport"])`; reached: `neuron_sim.mpm.wiring.mpm_species_transport:24 ops.reference("mpm_species_transport")` | manifest rule: wired=True |
| `mpm_surface_traction` | a | in the step via `Options(force_terms=('mpm_surface_traction',))`; reached: `neuron_sim.mpm.wiring.mpm_surface_traction:34 ops.reference("mpm_surface_traction")` | manifest rule: wired=True |
| `mpm_thermal_boundary` | a | term, after the step via `Options(terms=["mpm_thermal_boundary"])`; reached: `neuron_sim.mpm.wiring.mpm_thermal_boundary:28 ops.reference("mpm_thermal_boundary")` | manifest rule: wired=True |
| `mpm_thermal_inlet` | a | term, after the step via `Options(terms=["mpm_thermal_inlet"])`; reached: `neuron_sim.mpm.wiring.mpm_thermal_inlet:49 ops.reference("mpm_thermal_inlet")` | manifest rule: wired=True |
| `mpm_thermal_remesh` | a | building block of `neuron_sim.mpm.wiring.mpm_thermal_remesh`; reached: `neuron_sim.mpm.wiring.mpm_thermal_remesh:70 ops.reference("mpm_thermal_remesh")`; table row is standalone (called by the tools mpm_cell_resample, mpm_joint_resample and mpm_particle_refine when temperature is attached) for the operator itself | manifest rule: wired=True |
| `mpm_thermal_subcycle` | a | term, after the step via `Options(terms=["mpm_thermal_subcycle"])`; reached: `neuron_sim.mpm.wiring.mpm_thermal_subcycle:31 ops.reference("mpm_thermal_subcycle")` | manifest rule: wired=True |
| `mpm_thermo_relaxation` | a | in the step via `Options(stress='mpm_thermo_relaxation')`; reached: `neuron_sim.mpm.wiring.mpm_thermo_relaxation:36 ops.reference("mpm_thermo_relaxation")` | manifest rule: wired=True |
| `mpm_thermo_visco` | a | in the step via `Options(stress='mpm_thermo_visco')`; reached: `neuron_sim.mpm.wiring.mpm_thermo_visco:39 ops.reference("mpm_thermo_visco")` | manifest rule: wired=True |
| `mpm_thermoelastic` | a | in the step via `Options(stress='mpm_thermoelastic')`; reached: `neuron_sim.mpm.wiring.mpm_thermoelastic:23 ops.reference("mpm_thermoelastic")` | manifest rule: wired=True |
| `mpm_velocity_constraints` | a | in the step via `Options(velocity_terms=('mpm_velocity_constraints',))`; reached: `neuron_sim.mpm.wiring.mpm_velocity_constraints:29 ops.reference("mpm_velocity_constraints")` | manifest rule: wired=True |
| `mpm_viscoelastic_history` | a | in the step via `Options(stress='mpm_viscoelastic_history')`; reached: `neuron_sim.mpm.wiring.mpm_viscoelastic_history:32 ops.reference("mpm_viscoelastic_history")` | manifest rule: wired=True |
| `mpm_viscous_stress` | a | in the step via `Options(velocity_terms=('mpm_viscous_stress',))`; reached: `neuron_sim.mpm.wiring.mpm_viscous_stress:26 ops.reference("mpm_viscous_stress")` | manifest rule: wired=True |
| `mpm_volume_plastic` | a | in the step via `Options(force_terms=('mpm_volume_plastic',))`; reached: `neuron_sim.mpm.wiring.mpm_volume_plastic:24 ops.reference("mpm_volume_plastic")` | manifest rule: wired=True |
| `mpm_volume_projection` | a | term, after the step via `Options(terms=["mpm_volume_projection"])`; reached: `neuron_sim.mpm.wiring.mpm_volume_projection:31 ops.reference("mpm_volume_projection")` | manifest rule: wired=True |
| `mpm_yield_fluid` | a | in the step via `Options(stress='mpm_yield_fluid')`; reached: `neuron_sim.mpm.wiring.mpm_yield_fluid:30 ops.reference("mpm_yield_fluid")` | manifest rule: wired=True |

### solver

| Operator | Class | Evidence | Action |
|---|---|---|---|
| `cg_active_workspace` | b | table row standalone: host table of the stage ownership of a resident CG solve; no step builds a resident CG workspace (the step runs solve_cg). Host planning table for a resident program that no step builds; no consumer in the package, only its own test. | leave as by-name |
| `cg_iteration_bindings` | b | table row standalone: host dataflow plan of the ports of the CG kernels; no step builds it (the step runs solve_cg). Host planning table for a resident program that no step builds; no consumer in the package, only its own test. | leave as by-name |
| `cholesky_resident` | b | table row standalone: packed island factor plan of a resident Newton solve: build(nv=...) returns a child plan whose matrix, grad and ndof ports only a parent Newton solve supplies, and emit_factor and emit_solve emit inside a kernel; no step runs that plan (newton_islands factors in place). Building block of a resident island Newton solve that does not exist yet (newton_islands factors in place). Becomes reachable only together with a resident island Newton path; nothing to wire on its own. | leave as by-name |
| `island_impulse_wake` | a | term, before the step via `Options(terms=["island_impulse_wake"])`; reached: `neuron_sim.solver.wiring.island_impulse_wake:17 ops.reference("island_impulse_wake")` | manifest rule: wired=True |
| `linesearch_resident` | b | table row standalone: its by-name kernel (build) is the solver_linesearch leaf alone, without the row refresh; the resident plan of one line search followed by its row refresh is linesearch_resident.plan(model), a child of a solver iteration whose ports only the parent solve supplies; no step builds either (the line search of the step is solver_linesearch). Building block of a resident solver iteration; the step line search is solver_linesearch. Reachable only once a resident solve composes linesearch_resident.plan(model). | leave as by-name |
| `loop_sleep_transition` | a | in the step via `Options(sleep='Sleep(..., joints=SleepJoints(...))')`; reached: `neuron_sim.solver.wiring.loop_sleep_transition:27 ops.reference("loop_sleep_transition")` | manifest rule: wired=True |
| `newton_iteration_bindings` | b | table row standalone: host def-use graph of one Newton solve; no step builds that table (the step runs solve_newton or newton_islands). Host planning table for a resident program that no step builds; no consumer in the package, only its own test. | leave as by-name |
| `newton_resident_plan` | c | Resident plan of the whole Newton solve; no Sim path reached it (table row was standalone). Now wired: on device "trainium" the option declares a solve-phase step extension (segment newton_resident_plan, the ports of solve_newton) whose build_resident is newton_resident_plan.build, in place of solve_newton; refused on reference and simulator, on models with islands on or another solver, and next to method pgs/tgs, noslip_iterations or cone_groups. Tests: tests/solver/newton/test_newton_resident_option.py (host), tests/chip/solver/test_newton_resident_option.py (three steps match the reference step and the default trainium step, nenv 7 and 129; the record shows the plan, not solve_newton) and tests/chip/solver/test_newton_resident_plan.py (the by-name call; status simulator -> chip). All pass on NeuronCores 120-123. | wired: `ns.solver.Options(newton_resident=True)` |
| `noslip_anchor_history` | a | in the step via `Options(noslip='anchor_history')`; reached: `neuron_sim.solver.wiring.noslip_anchor_history:30 ops.reference("noslip_anchor_history")` | manifest rule: wired=True |
| `noslip_conveyor` | a | in the step via `Options(conveyor=...)`; reached: `neuron_sim.solver.wiring.noslip_conveyor:26 ops.reference("noslip_conveyor")` | manifest rule: wired=True |
| `noslip_patch_motion` | a | in the step via `Options(noslip='patch_motion')`; reached: `neuron_sim.solver.wiring.noslip_patch_motion:34 ops.reference("noslip_patch_motion")` | manifest rule: wired=True |
| `noslip_sleep` | a | in the step via `Options(noslip='sleep')`; reached: `neuron_sim.solver.wiring.noslip_sleep:100 ops.reference("noslip_sleep")` | manifest rule: wired=True |
| `noslip_spin_budget` | a | in the step via `Options(noslip='spin_budget')`; reached: `neuron_sim.solver.wiring.noslip_spin_budget:25 ops.reference("noslip_spin_budget")` | manifest rule: wired=True |
| `noslip_sweep` | a | in the step via `Options(noslip='sweep')`; reached: `neuron_sim.solver.wiring.noslip_sweep:29 ops.reference("noslip_sweep")` | manifest rule: wired=True |
| `pgs_anisotropic` | a | in the step via `Options(pgs_contact='anisotropic')`; reached: `neuron_sim.solver.wiring.pgs_anisotropic:21 ops.reference("pgs_anisotropic")` | manifest rule: wired=True |
| `pgs_clutch` | a | in the step via `Options(clutches='Clutches(...)')`; reached: `neuron_sim.solver.wiring.pgs_clutch:43 ops.reference("pgs_clutch")` | manifest rule: wired=True |
| `pgs_color_sweep` | a | in the step via `Options(pgs_contact='color_sweep')`; reached: `neuron_sim.solver.wiring.pgs_color_sweep:16 ops.reference("pgs_color_sweep")` | manifest rule: wired=True |
| `pgs_compliant_joint` | a | in the step via `Options(pgs_rows=('compliant_joint',))`; reached: `neuron_sim.solver.wiring.pgs_compliant_joint:36 ops.reference("pgs_compliant_joint")` | manifest rule: wired=True |
| `pgs_coupled_sweep` | a | in the step via `Options(pgs_rows=('coupled_sweep',))`; reached: `neuron_sim.solver.wiring.pgs_coupled_sweep:30 ops.reference("pgs_coupled_sweep")` | manifest rule: wired=True |
| `pgs_island_step` | a | in the step via `Options(pgs_solve='island_step')`; reached: `neuron_sim.solver.wiring.pgs_island_step:36 ops.reference("pgs_island_step")` | manifest rule: wired=True |
| `pgs_island_transfer` | a | in the step via `Options(pgs_solve='island_transfer')`; reached: `neuron_sim.solver.wiring.pgs_island_transfer:47 ops.reference("pgs_island_transfer")` | manifest rule: wired=True |
| `pgs_joint_block` | a | in the step via `Options(pgs_rows=('joint_block',))`; reached: `neuron_sim.solver.wiring.pgs_joint_block:56 ops.reference("pgs_joint_block")` | manifest rule: wired=True |
| `pgs_joint_contact` | a | in the step via `Options(pgs_solve='joint_contact')`; reached: `neuron_sim.solver.wiring.pgs_joint_contact:36 ops.reference("pgs_joint_contact")` | manifest rule: wired=True |
| `pgs_joint_dry_friction` | a | in the step via `Options(pgs_rows=('dry_friction',))`; reached: `neuron_sim.solver.wiring.pgs_joint_dry_friction:25 ops.reference("pgs_joint_dry_friction")` | manifest rule: wired=True |
| `pgs_joint_rows` | a | in the step via `Options(pgs_rows=('joint_rows',))`; reached: `neuron_sim.solver.wiring.pgs_joint_rows:33 ops.reference("pgs_joint_rows")` | manifest rule: wired=True |
| `pgs_loop_drift` | a | building block of `step_maximal_joint`; reached: `neuron_sim.constraint.maximal.step_maximal_joint:341 ops.reference("pgs_loop_drift")` | manifest rule: wired=True |
| `pgs_motor_limit` | a | in the step via `Options(motors='Motors(...)')`; reached: `neuron_sim.solver.wiring.pgs_motor_limit:55 ops.reference("pgs_motor_limit")` | manifest rule: wired=True |
| `pgs_normal_patch` | a | in the step via `Options(pgs_contact='normal_patch')`; reached: `neuron_sim.solver.wiring.pgs_normal_patch:17 ops.reference("pgs_normal_patch")` | manifest rule: wired=True |
| `pgs_patch` | a | in the step via `Options(pgs_contact='patch')`; reached: `neuron_sim.solver.wiring.pgs_patch:24 ops.reference("pgs_patch")` | manifest rule: wired=True |
| `pgs_patch_transfer` | a | in the step via `Options(pgs_warmstart='patch_transfer')`; reached: `neuron_sim.solver.wiring.pgs_patch_transfer:43 ops.reference("pgs_patch_transfer")` | manifest rule: wired=True |
| `pgs_polynomial_joint` | a | in the step via `Options(pgs_rows=('polynomial_joint',))`; reached: `neuron_sim.solver.wiring.pgs_polynomial_joint:44 ops.reference("pgs_polynomial_joint")` | manifest rule: wired=True |
| `pgs_split_impulse` | a | term, after the step via `Options(terms=["pgs_split_impulse"])`; reached: `neuron_sim.solver.wiring.pgs_split_impulse:34 ops.reference("pgs_split_impulse")` | manifest rule: wired=True |
| `pgs_tendon_coupling` | a | in the step via `Options(pgs_rows=('tendon_coupling',))`; reached: `neuron_sim.solver.wiring.pgs_tendon_coupling:24 ops.reference("pgs_tendon_coupling")` | manifest rule: wired=True |
| `pgs_tendon_rows` | a | in the step via `Options(pgs_rows=('tendon_rows',))`; reached: `neuron_sim.solver.wiring.pgs_tendon_rows:60 ops.reference("pgs_tendon_rows")` | manifest rule: wired=True |
| `postconstraint_load_ports` | b | table row standalone: host table of the loads rne_postconstraint reads; no step builds it (the step runs rne_postconstraint). Host planning table for a resident program that no step builds; no consumer in the package, only its own test. | leave as by-name |
| `postconstraint_tree` | b | table row standalone: host traversal tables of the post-constraint pass; no step builds them (the step runs rne_postconstraint). Host planning table for a resident program that no step builds; no consumer in the package, only its own test. | leave as by-name |
| `postconstraint_wrench_frames` | b | table row standalone: host wrench-frame bindings of the post-constraint loads; no step builds them (the step runs rne_postconstraint). Host planning table for a resident program that no step builds; no consumer in the package, only its own test. | leave as by-name |
| `sleep_constraint_target` | a | term, before the step via `Options(terms=["sleep_constraint_target"])`; reached: `neuron_sim.solver.wiring.sleep_constraint_target:17 ops.reference("sleep_constraint_target")` | manifest rule: wired=True |
| `sleep_excitation` | a | in the step via `Options(sleep="Sleep(..., wake='excitation', excitation=SleepExcitation(...))")`; reached: `neuron_sim.solver.wiring.sleep_excitation:30 ops.reference("sleep_excitation")` | manifest rule: wired=True |
| `sleep_gravity_change` | a | term, before the step via `Options(terms=["sleep_gravity_change"])`; reached: `neuron_sim.solver.wiring.sleep_gravity_change:22 ops.reference("sleep_gravity_change")` | manifest rule: wired=True |
| `sleep_hysteresis` | a | in the step via `Options(sleep="Sleep(..., decision='hysteresis', hysteresis=SleepHysteresis(...))")`; reached: `neuron_sim.solver.wiring.sleep_hysteresis:37 ops.reference("sleep_hysteresis")` | manifest rule: wired=True |
| `sleep_impulse_memory` | a | in the step via `Options(sleep="Sleep(..., decision='impulse_memory', memory=SleepImpulseMemory(...), contacts=...)")`; reached: `neuron_sim.solver.wiring.sleep_impulse_memory:39 ops.reference("sleep_impulse_memory")` | manifest rule: wired=True |
| `sleep_island_energy` | a | in the step via `Options(sleep="Sleep(..., decision='island_energy', energy=SleepEnergyLimits(...))")`; reached: `neuron_sim.solver.wiring.sleep_island_energy:26 ops.reference("sleep_island_energy")` | manifest rule: wired=True |
| `sleep_mass_change` | a | sim.tool via `sim.tool("sleep_mass_change", ...)`; reached: `neuron_sim.solver.wiring.sleep_mass_change:68 ops.reference("sleep_mass_change")` | manifest rule: wired=True |
| `sleep_moving_frame` | a | term, before the step via `Options(terms=["sleep_moving_frame"])`; reached: `neuron_sim.solver.wiring.sleep_moving_frame:69 ops.reference("sleep_moving_frame")` | manifest rule: wired=True |
| `sleep_reset_history` | a | sim.tool via `sim.tool("sleep_reset_history", ...)`; reached: `neuron_sim.solver.wiring.sleep_reset_history:33 ops.reference("sleep_reset_history")` | manifest rule: wired=True |
| `sleep_state_write` | a | sim.tool via `sim.tool("sleep_state_write", ...)`; reached: `neuron_sim.solver.wiring.sleep_state_write:31 ops.reference("sleep_state_write")` | manifest rule: wired=True |
| `sleep_support_loss` | a | term, before the step via `Options(terms=["sleep_support_loss"])`; reached: `neuron_sim.solver.wiring.sleep_support_loss:22 ops.reference("sleep_support_loss")` | manifest rule: wired=True |
| `solver_build_options` | b | table row standalone: build-time option record of a resident line search; no step builds that search. Host planning table for a resident program that no step builds; no consumer in the package, only its own test. | leave as by-name |
| `solver_island_binding` | b | table row standalone: index contract and checks of resident island snapshots; no step builds those snapshots. Host planning table for a resident program that no step builds; no consumer in the package, only its own test. | leave as by-name |
| `solver_workspace_shapes` | b | table row standalone: per-environment solver interface shapes; no step reads them. Host planning table for a resident program that no step builds; no consumer in the package, only its own test. | leave as by-name |
| `tgs_active_rows` | a | in the step via `Options(tgs_contact='active_rows')`; reached: `neuron_sim.solver.wiring.tgs_active_rows:28 ops.reference("tgs_active_rows")` | manifest rule: wired=True |
| `tgs_compliance` | a | in the step via `Options(tgs_contact='compliance')`; reached: `neuron_sim.solver.wiring.tgs_compliance:38 ops.reference("tgs_compliance")` | manifest rule: wired=True |
| `tgs_distance_range` | a | in the step via `Options(distance_pairs='DistancePairs(...)')`; reached: `neuron_sim.solver.wiring.tgs_distance_range:72 ops.reference("tgs_distance_range")` | manifest rule: wired=True |
| `tgs_dynamic_islands` | a | in the step via `Options(tgs_contact='dynamic_islands')`; reached: `neuron_sim.solver.wiring.tgs_dynamic_islands:22 ops.reference("tgs_dynamic_islands")` | manifest rule: wired=True |
| `tgs_frame_transport` | a | in the step via `Options(tgs_friction='frame_transport')`; reached: `neuron_sim.solver.wiring.tgs_frame_transport:22 ops.reference("tgs_frame_transport")` | manifest rule: wired=True |
| `tgs_frame_warmstart` | a | in the step via `Options(tgs_warmstart=True)`; reached: `neuron_sim.solver.wiring.tgs_frame_warmstart:24 ops.reference("tgs_frame_warmstart")` | manifest rule: wired=True |
| `tgs_history_timestep` | a | in the step via `Options(tgs_contact='history_timestep')`; reached: `neuron_sim.solver.wiring.tgs_history_timestep:27 ops.reference("tgs_history_timestep")` | manifest rule: wired=True |
| `tgs_joint_loss` | a | in the step via `Options(joint_loss=True)`; reached: `neuron_sim.solver.wiring.tgs_joint_loss:47 ops.reference("tgs_joint_loss")` | manifest rule: wired=True |
| `tgs_joint_motor_budget` | a | term, before the step via `Options(terms=["tgs_joint_motor_budget"])`; reached: `neuron_sim.solver.wiring.tgs_joint_motor_budget:31 ops.reference("tgs_joint_motor_budget")` | manifest rule: wired=True |
| `tgs_polynomial_joint` | a | term, before the step via `Options(terms=["tgs_polynomial_joint"])`; reached: `neuron_sim.solver.wiring.tgs_polynomial_joint:33 ops.reference("tgs_polynomial_joint")` | manifest rule: wired=True |
| `tgs_rotational_friction` | a | in the step via `Options(rotational_friction=True)`; reached: `neuron_sim.solver.wiring.tgs_rotational_friction:26 ops.reference("tgs_rotational_friction")` | manifest rule: wired=True |
| `tgs_stick` | a | in the step via `Options(tgs_friction='stick')`; reached: `neuron_sim.solver.wiring.tgs_stick:22 ops.reference("tgs_stick")` | manifest rule: wired=True |
| `tgs_transmission_limit` | a | term, before the step via `Options(terms=["tgs_transmission_limit"])`; reached: `neuron_sim.solver.wiring.tgs_transmission_limit:41 ops.reference("tgs_transmission_limit")` | manifest rule: wired=True |

### render

| Operator | Class | Evidence | Action |
|---|---|---|---|
| `area_lighting` | a | term, after the step via `Options(terms=["area_lighting"])`; reached: `neuron_sim.render.wiring.area_lighting:20 ops.run("area_lighting")` | manifest rule: wired=True |
| `auto_exposure` | a | term, after the step via `Options(terms=["auto_exposure"])`; reached: `neuron_sim.render.wiring.auto_exposure:15 ops.run("auto_exposure")` | manifest rule: wired=True |
| `camera_distortion` | a | term, after the step via `Options(terms=["camera_distortion"])`; reached: `neuron_sim.render.wiring.camera_distortion:19 ops.run("camera_distortion")` | manifest rule: wired=True |
| `cascade_shadow` | a | in the step via `Options(shadow_map='cascade')`; reached: `neuron_sim.render.wiring.shadow_maps:303 ops.locate("cascade_shadow")` | manifest rule: wired=True |
| `deformed_surface_export` | a | sim.tool via `sim.tool("deformed_surface_export", ...)`; reached: `neuron_sim.render.wiring.deformed_surface_export:22 ops.run("deformed_surface_export")` | manifest rule: wired=True |
| `depth_fog` | a | term, after the step via `Options(terms=["depth_fog"])`; reached: `neuron_sim.render.wiring.depth_fog:15 ops.run("depth_fog")` | manifest rule: wired=True |
| `display_transform` | a | term, after the step via `Options(terms=["display_transform"])`; reached: `neuron_sim.render.wiring.display_transform:13 ops.run("display_transform")` | manifest rule: wired=True |
| `environment_diffuse` | a | term, after the step via `Options(terms=["environment_diffuse"])`; reached: `neuron_sim.render.wiring.environment_diffuse:21 ops.run("environment_diffuse")` | manifest rule: wired=True |
| `environment_light` | a | term, after the step via `Options(terms=["environment_light"])`; reached: `neuron_sim.render.wiring.environment_light:24 ops.reference("environment_light")` | manifest rule: wired=True |
| `environment_lighting` | a | building block of `environment_diffuse`; reached: `neuron_sim.render.lighting.environment_diffuse.kernel imports neuron_sim.render.lighting.environment_lighting`; table row is standalone (the kernel form of the environment_light term, called by name on simulator: ns.ops.run("environment_lighting", normal, view, valid, base_rgb, mat_specular, roughness, env_xmat, levels, device="simulator") with float32 fields; it returns a dict with the keys diffuse, specular, rgb and hit (the environment_light reference returns them as a tuple); the term itself runs the environment_light reference on the host) for the operator itself | manifest rule: wired=True |
| `external_camera_packet` | a | sim.tool via `sim.tool("external_camera_packet", ...)`; reached: `neuron_sim.render.wiring.temporal_resolve:24 ops.run("external_camera_packet")` | manifest rule: wired=True |
| `instance_light_budget` | a | sim.tool via `sim.tool("instance_light_budget", ...)`; reached: `neuron_sim.render.wiring.instance_light_budget:22 ops.run("instance_light_budget")` | manifest rule: wired=True |
| `light_probe_grid` | a | term, after the step via `Options(terms=["light_probe_grid"])`; reached: `neuron_sim.render.wiring.light_probe_grid:22 ops.run("light_probe_grid")` | manifest rule: wired=True |
| `light_profile` | a | in the step via `Options(light_profiles=...)`; reached: `neuron_sim.render.wiring.light_profile:70 ops.reference("light_profile")` | manifest rule: wired=True |
| `material_atlas` | a | in the step via `Options(texture_lookup='atlas')`; reached: `neuron_sim.render.wiring.material_atlas:82 ops.reference("material_atlas")` | manifest rule: wired=True |
| `material_layer_blend` | a | in the step via `Options(layers=...)`; reached: `neuron_sim.render.wiring.material_layer_blend:90 ops.reference("material_layer_blend")` | manifest rule: wired=True |
| `mesh_tangent_frame` | a | building block of `deformed_surface_export`; reached: `neuron_sim.render.export.deformed_surface_export.reference imports neuron_sim.render.export.mesh_tangent_frame`; table row is standalone (per-corner tangent frames: deformed_surface_export (sim.tool, on a bind mesh skinned to the bodies) calls it; no step or call of its own) for the operator itself | manifest rule: wired=True |
| `normal_texture_frame` | a | building block of `surface_decal`; reached: `neuron_sim.render.texture.surface_decal.reference imports neuron_sim.render.texture.normal_texture_frame` | manifest rule: wired=True |
| `pathtrace` | a | sim.query via `sim.query("pathtrace", ...)`; reached: `neuron_sim.render.wiring.pathtrace:129 ops.run("pathtrace")` | manifest rule: wired=True |
| `point_shadow` | a | in the step via `Options(shadow_map='point')`; reached: `neuron_sim.render.wiring.shadow_maps:98 _call() -> ops("point_shadow")` | manifest rule: wired=True |
| `pose_publish_shard_layout` | a | sim.tool via `sim.tool("pose_publish_shard_layout", ...)`; reached: `neuron_sim.render.wiring.pose_publish_shard_layout:16 ops.locate("pose_publish_shard_layout")` | manifest rule: wired=True |
| `projector_light` | a | term, after the step via `Options(terms=["projector_light"])`; reached: `neuron_sim.render.wiring.projector_light:44 ops.reference("projector_light")` | manifest rule: wired=True |
| `raster_camera_bindings` | b | table row standalone: raster port and per-camera pixel-interval tables of a resident raster workspace; not composed into a step. build needs the nki package (the simulator toolchain): it builds the raster_setup and raster kernels and traces their ports with the NKI compiler frontend. Host raster port tables; its only in-package consumer is render_resident_batches, itself by-name only. | leave as by-name |
| `ray_batch_bindings` | b | table row standalone: routing of dense ray batches to launch ports; not composed into a step. Host ray routing; its only in-package consumer is render_resident_batches, itself by-name only. | leave as by-name |
| `ray_launch_extent` | b | table row standalone: environment and ray bounds of one resident ray launch; not composed into a step. Host planning table for a resident program that no step builds; no consumer in the package, only its own test. | leave as by-name |
| `reflection_probe` | a | term, after the step via `Options(terms=["reflection_probe"])`; reached: `neuron_sim.render.wiring.reflection_probe:22 ops.run("reflection_probe")` | manifest rule: wired=True |
| `render_basis_exchange` | a | sim.tool via `sim.tool("render_basis_exchange", ...)`; reached: `neuron_sim.render.wiring.render_basis_exchange:31 ops.run("render_basis_exchange")` | manifest rule: wired=True |
| `render_deformed_mesh` | a | sim.tool via `sim.tool("render_deformed_mesh", ...)`; reached: `neuron_sim.render.wiring.render_deformed_mesh:36 ops.run("render_deformed_mesh")` | manifest rule: wired=True |
| `render_draw_batches` | a | sim.tool via `sim.tool("render_draw_batches", ...)`; reached: `neuron_sim.render.wiring.render_draw_batches:12 ops.run("render_draw_batches")` | manifest rule: wired=True |
| `render_env_specular` | a | term, after the step via `Options(terms=["render_env_specular"])`; reached: `neuron_sim.render.wiring.render_env_specular:23 ops.run("render_env_specular")` | manifest rule: wired=True |
| `render_instance_delta` | a | sim.tool via `sim.tool("render_instance_delta", ...)`; reached: `neuron_sim.render.wiring.render_instance_delta:12 ops.run("render_instance_delta")` | manifest rule: wired=True |
| `render_instance_lod` | a | sim.tool via `sim.tool("render_instance_lod", ...)`; reached: `neuron_sim.render.wiring.render_instance_lod:27 ops.run("render_instance_lod")` | manifest rule: wired=True |
| `render_lens_distortion` | a | sim.tool via `sim.tool("render_lens_distortion", ...)`; reached: `neuron_sim.render.wiring.render_lens_distortion:21 ops.run("render_lens_distortion")` | manifest rule: wired=True |
| `render_light_links` | a | sim.tool via `sim.tool("render_light_links", ...)`; reached: `neuron_sim.render.wiring.render_light_links:21 ops.run("render_light_links")` | manifest rule: wired=True |
| `render_morph_targets` | a | building block of `neuron_sim.render.wiring.render_deformed_mesh`; reached: `neuron_sim.render.wiring.render_deformed_mesh:48 ops.run("render_morph_targets")`; table row is standalone (blend shapes of a bind mesh: render_deformed_mesh (sim.tool, morph=...) calls it for the vertices of each environment; no step or call of its own) for the operator itself | manifest rule: wired=True |
| `render_msaa_resolve` | a | in the step via `Options(samples=...)`; reached: `neuron_sim.render.wiring.render_msaa_resolve:82 ops.reference("render_msaa_resolve")` | manifest rule: wired=True |
| `render_occlusion_hierarchy` | a | sim.tool via `sim.tool("render_occlusion_hierarchy", ...)`; reached: `neuron_sim.render.wiring.render_occlusion_hierarchy:25 ops.run("render_occlusion_hierarchy")` | manifest rule: wired=True |
| `render_pick` | a | sim.query via `sim.query("render_pick", ...)`; reached: `neuron_sim.render.wiring.render_pick:27 ops.run("render_pick")` | manifest rule: wired=True |
| `render_resident_batches` | b | table row standalone: routes of ray and raster batches to resident launches; not composed into a step. Host routing of ray and raster batches to resident launches; no step composes it; uses raster_camera_bindings and ray_batch_bindings; only its own tests call it. | leave as by-name |
| `render_shutter_samples` | a | sim.tool via `sim.tool("render_shutter_samples", ...)`; reached: `neuron_sim.render.wiring.render_shutter_samples:17 ops.run("render_shutter_samples")` | manifest rule: wired=True |
| `render_skinning` | a | sim.tool via `sim.tool("render_skinning", ...)`; reached: `neuron_sim.render.wiring.render_skinning:20 ops.build("render_skinning")` | manifest rule: wired=True |
| `render_visibility` | a | sim.tool via `sim.tool("render_visibility", ...)`; reached: `neuron_sim.render.wiring.render_visibility:37 ops.run("render_visibility")` | manifest rule: wired=True |
| `render_world_pose` | a | sim.tool via `sim.tool("render_world_pose", ...)`; reached: `neuron_sim.render.wiring.render_world_pose:21 ops.build("render_world_pose")` | manifest rule: wired=True |
| `screen_occlusion` | a | term, after the step via `Options(terms=["screen_occlusion"])`; reached: `neuron_sim.render.wiring.screen_occlusion:8 ops.run("screen_occlusion")` | manifest rule: wired=True |
| `shadow_camera_union` | a | in the step via `Options(cascade=...)`; reached: `neuron_sim.render.wiring.shadow_maps:342 ops.reference("shadow_camera_union")` | manifest rule: wired=True |
| `shadow_depth_pass` | a | in the step via `Options(shadow_map=...)`; reached: `neuron_sim.render.wiring.shadow_maps:268 ops.build("shadow_depth_pass")` | manifest rule: wired=True |
| `shadow_filter` | a | in the step via `Options(shadow_map='filter')`; reached: `neuron_sim.render.wiring.shadow_maps:367 ops.reference("shadow_filter")` | manifest rule: wired=True |
| `shadow_receiver` | a | in the step via `Options(shadow_bias=...)`; reached: `neuron_sim.render.wiring.shadow_maps:111 _call() -> ops("shadow_receiver")` | manifest rule: wired=True |
| `shadow_stable_cascades` | a | in the step via `Options(cascade=...)`; reached: `neuron_sim.render.wiring.shadow_maps:338 ops.reference("shadow_stable_cascades")` | manifest rule: wired=True |
| `soft_shadow` | a | in the step via `Options(shadow_map='soft')`; reached: `neuron_sim.render.wiring.shadow_maps:108 _call() -> ops("soft_shadow")` | manifest rule: wired=True |
| `spotlight_shading` | a | building block of `projector_light`; reached: `neuron_sim.render.lighting.projector_light.reference imports neuron_sim.render.lighting.spotlight_shading` | manifest rule: wired=True |
| `surface_decal` | a | in the step via `Options(decals=...)`; reached: `neuron_sim.render.wiring.surface_decal:120 ops.reference("surface_decal")` | manifest rule: wired=True |
| `texture_anisotropic` | a | in the step via `Options(texture_lookup='anisotropic')`; reached: `neuron_sim.render.wiring.texture_anisotropic:58 ops.reference("texture_anisotropic")` | manifest rule: wired=True |
| `texture_page_requests` | a | sim.tool via `sim.tool("texture_page_requests", ...)`; reached: `neuron_sim.render.wiring.texture_page_requests:16 ops.run("texture_page_requests")` | manifest rule: wired=True |
| `texture_pyramid` | a | sim.tool via `sim.tool("texture_pyramid", ...)`; reached: `neuron_sim.render.wiring.texture_pyramid:44 ops.run("texture_pyramid")` | manifest rule: wired=True |
| `texture_sequence` | a | in the step via `Options(texture_lookup='sequence')`; reached: `neuron_sim.render.wiring.texture_sequence:125 ops.reference("texture_sequence")` | manifest rule: wired=True |
| `texture_tile_set` | a | in the step via `Options(texture_lookup='tile_set')`; reached: `neuron_sim.render.wiring.texture_tile_set:57 ops.reference("texture_tile_set")` | manifest rule: wired=True |
| `texture_triplanar` | a | in the step via `Options(texture_lookup='triplanar')`; reached: `neuron_sim.render.wiring.texture_triplanar:59 ops.reference("texture_triplanar")` | manifest rule: wired=True |
| `two_sided_material` | a | in the step via `Options(two_sided=...)`; reached: `neuron_sim.render.wiring.two_sided_material:93 ops.reference("two_sided_material")` | manifest rule: wired=True |

## Later changes

The table above records the call each operator was reached through when the audit ran; it is not updated.

- 2026-12-28: the `mpm_directional_heat` row cites `neuron_sim.mpm.wiring.mpm_directional_heat:28 ops.reference("mpm_directional_heat")`. That after term now runs `mpm_heat_transfer` and `mpm_directional_heat` with `ops.run(..., device=...)` on the Sim's device (`neuron_sim/mpm/wiring/mpm_directional_heat.py:26` and `:29`), not the host reference. Likewise the `mpm_heat_transfer` row's `sph_mpm_heat_exchange:48 ops.reference("mpm_heat_transfer")` is now `ops.run` (`neuron_sim/coupling/wiring/sph_mpm_heat_exchange.py:49`, `:56`), and its own after term calls `ops.run` too (`neuron_sim/mpm/wiring/mpm_heat_transfer.py:27`). The class of both rows (a) is unchanged.
- 2026-12-28 (later): the rows of `mpm_affine_transfer`, of 21 host-advance stages (`mpm_active_grid` with its `mpm_domain_transfer` call, `mpm_aniso_expansion`, `mpm_convected_domain`, `mpm_cyclic_material`, `mpm_damage`, `mpm_domain_transfer`, `mpm_gas_energy`, `mpm_grid_recenter`, `mpm_mixed_boundary`, `mpm_particle_domain`, `mpm_periodic_transfer`, `mpm_plastic_heat`, `mpm_porosity_evolution`, `mpm_pressure_work`, `mpm_return_energy_limit`, `mpm_solutal_strain`, `mpm_thermo_relaxation`, `mpm_thermo_visco`, `mpm_thermoelastic`, `mpm_velocity_constraints`, `mpm_viscoelastic_history`) and of 10 after terms (`mpm_gap_conductance`, `mpm_contact_heat_network`, `mpm_radiative_boundary`, `mpm_combined_heat_boundary`, `mpm_convective_heat`, `mpm_source_boundary_path`, `mpm_thermal_subcycle`, `mpm_thermal_boundary`, `mpm_species_transport`, `mpm_species_partition`) cite `ops.reference(...)` in their wiring module. Those now launch the operator on the Sim's device: `ops.build` / `ops.launch` for the affine transfer's ports, `ops.run(..., device=step.device)` in the host advance (`advance.Step.device`), `ops.run(..., device=device)` in the after terms (the `device` row source). The class of each row is unchanged.
