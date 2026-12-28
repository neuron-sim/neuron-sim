"""Actuation options and solver: the drive a simulation steps with, and its state by name.

``Options`` selects at most one drive: ``drive="general"`` replaces actuation with a general drive
that advances activation itself (``chambers`` adds its dual-chamber fluid drives), ``channels`` adds
explicit scalar drives with delay lines, and ``implicit_pd`` adds implicit PD feedback after ordinary
actuation. ``terms`` names operators that run
on every step, before or after it, or after a reset (``drive_wakeup``). ``Solver`` reads the
declared drive state, writes PD and drive-chain inputs and resets explicit delay lines and drive-chain
state. ``OPERATORS`` says which operators of the topic run inside the step (and the ``Options`` field
that switches each on), which are tools called with ``sim.tool(name, **kw)``, and which are only
called by name through ``ns.ops``.

Further drives and in-step operators (the drive chain, ``wiring/chain.py``; devices cpu and simulator).
Every drive law below has required constants, so it is selected only as ``drive=ops.Use(name, **constants)``;
``Options`` lists the constants of each law. ``"resident_act_derivative_pack"`` is a plain name.

drive: "drive_lag"                    first-order activation with rise and release time constants.
drive="resident_act_derivative_pack"  actuation with activation derivatives packed by address (every device).
drive: "actuator_second_order"        exact second-order activation with held control.
drive: "actuator_multirate_activation" sample-and-hold of the control on an integer tick clock, exact activation.
drive: "drive_relay"                  three-position relay on the length error, dwell, first-order activation.
drive: "drive_irregular_clock"        commands from a timestamped event schedule, exact activation.
drive: "drive_fractional_delay"       control read a fractional delay back from a timestamped ring, activation.
drive: "action_delay_batch"           control delayed by whole steps and calibrated per environment, then actuation.
drive: "drive_calibration_map"        force from a (speed, command) calibration map instead of gain and bias.
drive: "cam_profile_drive"            a periodic cam replaces the joint transmission of its actuators.
drive: "drive_slider_crank"           an offset slider-crank replaces the hinge transmission of its actuators.
inserts: "drive_slew"                 rate limit on the control (ctrl stage).
inserts: "drive_thermal"              temperature with force derating (force stage).
inserts: "drive_power"                group drive and regeneration power budgets (force stage).
inserts: "drive_power_efficiency"     directional transmission efficiency (force stage).
inserts: "drive_torque_ripple"        cogging and current ripple torque (force stage).
inserts: "drive_end_cushion"          unilateral end cushions in actuator length (force stage).
inserts: "actuator_antagonistic"      two tension-only drives on one joint, solved with M (force stage).
inserts: "actuator_bus_network"       DC drives fed by a resistive supply network (force stage).
inserts: "actuator_parallel_elastic"  drives in parallel with unilateral springs, solved with M (force stage).
inserts: "drive_loss_dispatch"        minimum-loss split of a shaft load among drives (force stage).
inserts: "drive_power_priority"       priority tiers share a group power budget (force stage).
inserts: "shared_current_limit"       motor currents within bounds and group budgets (force stage).
inserts: "drive_presliding"           presliding friction with a Stribeck limit (force stage).
inserts: "drive_backlash"             two-flank backlash between motor side and actuator (force stage).
inserts: "action_interpolation"       linear or smooth ramp of the control toward its target (ctrl stage).
inserts: "action_slew_profile"        acceleration, rate and amplitude limits on the control (ctrl stage).
inserts: "control_clock"              sample-and-hold of the control on a tick clock (ctrl stage).
inserts: "control_packet_state"       control packets with drops, staleness and timeout (ctrl stage).
inserts: "drive_inverse_map"          control that best produces a torque target on a drive map (ctrl stage).
inserts: "drive_path_timing"          path timing under velocity and force limits drives the control (ctrl stage).
inserts: "drive_notch_response"       notch-filtered motor request on a series-elastic drive (force stage).
inserts: "dual_encoder_elastic"       series-elastic drive with dual-encoder load feedback (force stage).
inserts: "motor_current"              DC motor winding driven by the law output as voltage (force stage).
inserts: "motor_power_off"            DC windings powered, shorted or left open when off (force stage).
inserts: "motor_switch_cycle"         DC windings switched by PWM within the step (force stage).
inserts: "actuator_current_loop"      PI current control of DC windings toward the law force (force stage).
inserts: "actuator_flux_feedback"     DC windings with temperature-dependent magnet flux (force stage).
inserts: "drive_current_slew"         DC windings with current slew limits (force stage).
inserts: "drive_mutual_inductance"    groups of magnetically coupled DC windings (force stage).
inserts: "drive_flux_curve"           DC windings with a saturating flux linkage table (force stage).
inserts: "current_feedback_range"     PI winding control on two-range quantized current sensing (force stage).
inserts: "current_gain_schedule"      PI winding control with gains scheduled on speed and temperature (force stage).
inserts: "drive_speed_loop"           sampled speed PI loop over a DC winding (force stage).
inserts: "drive_parameter_drift"      DC windings with drifting resistance, torque constant and drag (force stage).
inserts: "actuator_winding_heat"      coupled windings with resistance rise, heating and derating (force stage).
inserts: "drive_electrothermal"       DC windings with thermal derating on shared supply buses (force stage).
inserts: "winding_implicit_thermal"   backward-Euler DC winding with copper heating (force stage).
inserts: "drive_overload_budget"      I^2-t overload reserve limiting motor current (force stage).
inserts: "drive_thermal_cycles"       thermal excursion wear derating the current limit (force stage).
inserts: "drive_shared_cooling"       windings on shared heat sinks derating the force limit (force stage).
inserts: "friction_brake_drive"       friction brakes sharing a stopping impulse per shaft, with fade (force stage).
inserts: "drive_dc_bus"               DC supplies with resistance and storage rationing drive power (force stage).
inserts: "drive_dc_link"              DC link capacitors rationing motor current on a shortage (force stage).
inserts: "drive_source_polarization"  battery-like sources with RC polarization curtailing drive power (force stage).
inserts: "drive_energy_store"         shared elastic reservoirs charged by braking, spent by driving (force stage).
inserts: "drive_power_window"         drive energy over a sliding time window within a limit (force stage).
inserts: "power_group_batch"          DC supply groups with histories kept by group identity (force stage).
inserts: "regen_diversion"            shared regenerative braking into storage and a dump load (force stage).
inserts: "drive_brake_blend"          regenerative and friction braking on shared shafts, one store (force stage).
inserts: "drive_branch_fallback"      parallel drive branches with dropout and recovery (force stage).
inserts: "drive_joint_limits"         force slew limits and shared power budgets (force stage).
inserts: "drive_smooth_allocation"    rate-limited allocation of the law's joint loads (force stage).
inserts: "reversible_drive_energy"    geared rotors with a reversible gearbox, energy per step (force stage).
inserts: "drive_common_shaft"         geared rotors on shared shafts with implicit drag (force stage).
inserts: "drive_clutch_sync"          finite-rate friction clutch between a flywheel rotor and the load (force stage).
inserts: "drive_reversal"             backlash and presliding friction across reversals (force stage).
inserts: "drive_torsion_chain"        serial torsional drivetrain between motor and load (force stage).
inserts: "drive_visco_link"           generalized Maxwell viscoelastic link to a drive side (force stage).
inserts: "overrunning_drive"          one-way torque-limited coupling of a rotor to the load (force stage).
inserts: "series_elastic_drive"       motor rotor coupled to the load through a spring and damper (force stage).
inserts: "variable_ratio_drive"       variable-ratio transmission with a rate-limited ratio setter (force stage).
inserts: "pneumatic_drive"            single-chamber pneumatic cylinder with supply and exhaust valves (force stage).

Implicit PD laws in place of the implicit PD step, with ``implicit_pd`` (``wiring/pd_law.py``; devices
reference and simulator; ``implicit_pd_ball`` on every device). A law with required constants
(``pd_law: "<name>"`` below) is selected only as ``pd_law=ops.Use(name, **constants)``; ``Options`` lists the
constants of each law. The ten laws without required constants (``pd_law="<name>"`` below) may also be given
by bare name.

pd_law="implicit_pd"                  unsaturated implicit PD per degree of freedom; its own kernel on the simulator.
pd_law="implicit_pd_coupled"          coupled implicit joint PD, one clip, full inertia solve.
pd_law: "implicit_pd_soft_limits"     coupled implicit joint PD solved together with soft joint stops.
pd_law="implicit_pd_ball"             implicit PD on every ball joint in its tangent frame; its kernel on every device.
pd_law: "trajectory_implicit_pd"      tracking of a Hermite keyframe trajectory with coupled implicit PD.
pd_law="pd_actuator_allocation"       implicit joint PD command allocated to bounded actuators.
pd_law: "pose_implicit_pd"            world-frame six-axis implicit pose PD for one body.
pd_law: "pd_bimanual"                 implicit PD of two bodies on their common and relative pose.
pd_law: "implicit_pd_antiwindup"      coupled implicit joint PID with force limits and an anti-windup integral.
pd_law: "pd_coupled_antiwindup"       implicit joint PID allocated to actuators, integral in actuator space.
pd_law: "implicit_pd_energy_budget"   transmission implicit PD rationed by the stored energy of each group.
pd_law: "pd_energy_tank"              transmission implicit PD paid from rechargeable energy tanks.
pd_law: "implicit_pd_sample_hold"     multi-rate transmission PD on sampled targets and delayed measurements.
pd_law: "implicit_pd_transfer"        transmission PD with primary and standby drives and bumpless transfer.
pd_law: "pd_async_measurement"        coupled implicit joint PD on fused asynchronous sensor packets.
pd_law: "pd_measurement_delay"        coupled implicit joint PD on delayed, extrapolated joint measurements.
pd_law: "pd_elastic_force"            implicit load-force PID of series-elastic rotors on the load.
pd_law: "pd_encoder_unwrap"           coupled implicit joint PD on unwrapped modulo encoder counts.
pd_law="pd_gain_transition"           coupled implicit joint PD that blends without a jump when gains change.
pd_law: "pd_hybrid_force"             position and force control of body origins in task frames.
pd_law="pd_inverse_feedforward"       implicit joint PD with inverse-dynamics feedforward.
pd_law: "pd_payload"                  implicit joint PD accounting for a carried rigid tool.
pd_law: "pd_modal_gain"               implicit task PD with gains from modal frequency and damping ratio.
pd_law: "pd_momentum_observer"        coupled implicit joint PD compensating an observed disturbance.
pd_law: "pd_motion_envelope"          joint targets planned inside position, velocity and rate bounds, then coupled PD.
pd_law="pd_periodic_track"            coupled implicit joint PD toward wrapped targets, with counted turns.
pd_law: "pd_observation_gap"          coupled implicit joint PD bridging missing joint observations.
pd_law: "pd_moving_reference"         implicit pose PD of one body toward a target in a moving frame.
pd_law: "pd_multi_endpoint"           weighted implicit pose PD of several body origins at once.
pd_law: "pd_nullspace"                task PD of body origins, joint posture PD in the task null space.
pd_law: "pd_target_fusion"            implicit position PD toward several confidence-weighted target estimates.
pd_law: "pd_path_follow"              implicit lateral PD pulling a body origin onto an open polyline.
pd_law: "pd_rank_adaptation"          rank-adaptive task PD of body origins, near-singular directions damped or dropped.
pd_law: "pd_relative_frame"           implicit pose PD of one body relative to another moving body.
pd_law="pd_replan"                    quintic joint reference replanned on goal changes, tracked with feedforward PD.
pd_law="pd_rotation_curve"            cubic rotation segment per ball joint, tracked with implicit ball-joint PD.
pd_law: "pd_rotation_slew"            rate- and acceleration-limited ball-joint reference, then implicit ball-joint PD.
pd_law: "pd_stopping_envelope"        joint targets kept within braking reach of the travel ends, then coupled PD.
pd_law: "pd_sync_graph"               implicit PD on the phase and rate of joint pairs (gear-like coupling).
pd_law: "pd_target_region"            implicit PD pushing a body origin back into an ellipsoid when outside.
pd_law: "pd_target_shaping"           rate- and acceleration-limited actuator length references, then transmission PD.
pd_law: "pd_task_priority"            strict-priority stack of task PDs on body origins, with joint force stops.
pd_law: "pd_task_subspace"            implicit pose PD of one body on selected task-frame axes.
pd_law: "pd_trajectory_clock"         pausable, variable-speed playback of a keyframe trajectory, tracked by PD.
pd_law: "pd_voltage_envelope"         coupled implicit joint PD within DC motor voltage and current limits.
pd_law="pd_constraint_projection"     implicit joint PD restricted to motions the equality constraints allow.

Tools, ``sim.tool(name, **kw)`` (keyword arguments as the operator's; the simulation supplies the rest):

action_repeat_reduce      steps with the held controls, reduces discounted reward, ending and observations.
action_routing            policy actions routed onto control slots, clipped to control ranges; writes ctrl.
actuation_shard_layout    general drive field transfers across environment shards (groups).
drive_joint_init          entry drive state per environment (keep, cold, point, restore), then one frame.
drive_preload_balance     static series-elastic preload balancing a target at the current pose.
general_actuator_restart  save or restore act and ctrl by stable actuator ID (not on the trainium device).
implicit_pd_restart       save or restore implicit PD targets, gains and history (needs implicit_pd; not trainium).
parameter_drift           one mean-reverting drift update of model parameters per environment.
pd_shard_layout           per-shard implicit PD inputs and history by stable environment ID.
scene_drive_thermal       per-actuator thermal records packed into drive_thermal tables by actuator name.
view_action_chunks        a per-environment control timeline played into ctrl at the simulation time.
view_control_ownership    leased control groups resolved to their owners' controls in ctrl.

Terms, ``Options(terms=...)`` (every device):

drive_wakeup              before each step: a changed drive command wakes the sleeping islands it acts on
                          in the solver topic's sleep advance (needs solver.Options(sleep=...)).

Not switched on from ``Sim`` (``standalone`` rows give the reason): implicit_orientation_pd and implicit_pd_step,
whose helpers the implicit PD step reuses.
"""


from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

import numpy as np

from neuron_sim.actuation.core import step_explicit_actuator
from neuron_sim.actuation.core.explicit_actuator.static import BINDING as EXPLICIT
from neuron_sim.actuation.core.explicit_actuator.static import MLP, Channel, Motor
from neuron_sim.actuation.core.general_drive_step.static import BINDING as GENERAL
from neuron_sim.actuation.drives import step_general_drive
from neuron_sim.actuation.pd import step_implicit_pd
from neuron_sim.actuation.pd.implicit_pd_loaded_step.static import BINDING as IMPLICIT_PD
from neuron_sim.actuation.wiring import action_delay_batch as wire_action_delay_batch
from neuron_sim.actuation.wiring import action_interpolation as wire_action_interpolation
from neuron_sim.actuation.wiring import action_repeat_reduce as wire_action_repeat_reduce
from neuron_sim.actuation.wiring import action_routing as wire_action_routing
from neuron_sim.actuation.wiring import action_slew_profile as wire_action_slew_profile
from neuron_sim.actuation.wiring import actuation_shard_layout as wire_actuation_shard_layout
from neuron_sim.actuation.wiring import actuator_antagonistic as wire_actuator_antagonistic
from neuron_sim.actuation.wiring import actuator_bus_network as wire_actuator_bus_network
from neuron_sim.actuation.wiring import actuator_current_loop as wire_actuator_current_loop
from neuron_sim.actuation.wiring import actuator_flux_feedback as wire_actuator_flux_feedback
from neuron_sim.actuation.wiring import actuator_multirate_activation as wire_actuator_multirate_activation
from neuron_sim.actuation.wiring import actuator_parallel_elastic as wire_actuator_parallel_elastic
from neuron_sim.actuation.wiring import actuator_second_order as wire_actuator_second_order
from neuron_sim.actuation.wiring import actuator_winding_heat as wire_actuator_winding_heat
from neuron_sim.actuation.wiring import cam_profile_drive as wire_cam_profile_drive
from neuron_sim.actuation.wiring import chain as wire_chain
from neuron_sim.actuation.wiring import chambers as wire_chambers
from neuron_sim.actuation.wiring import control_clock as wire_control_clock
from neuron_sim.actuation.wiring import control_packet_state as wire_control_packet_state
from neuron_sim.actuation.wiring import current_feedback_range as wire_current_feedback_range
from neuron_sim.actuation.wiring import current_gain_schedule as wire_current_gain_schedule
from neuron_sim.actuation.wiring import drive_backlash as wire_drive_backlash
from neuron_sim.actuation.wiring import drive_brake_blend as wire_drive_brake_blend
from neuron_sim.actuation.wiring import drive_branch_fallback as wire_drive_branch_fallback
from neuron_sim.actuation.wiring import drive_calibration_map as wire_drive_calibration_map
from neuron_sim.actuation.wiring import drive_clutch_sync as wire_drive_clutch_sync
from neuron_sim.actuation.wiring import drive_common_shaft as wire_drive_common_shaft
from neuron_sim.actuation.wiring import drive_current_slew as wire_drive_current_slew
from neuron_sim.actuation.wiring import drive_dc_bus as wire_drive_dc_bus
from neuron_sim.actuation.wiring import drive_dc_link as wire_drive_dc_link
from neuron_sim.actuation.wiring import drive_electrothermal as wire_drive_electrothermal
from neuron_sim.actuation.wiring import drive_end_cushion as wire_drive_end_cushion
from neuron_sim.actuation.wiring import drive_energy_store as wire_drive_energy_store
from neuron_sim.actuation.wiring import drive_flux_curve as wire_drive_flux_curve
from neuron_sim.actuation.wiring import drive_fractional_delay as wire_drive_fractional_delay
from neuron_sim.actuation.wiring import drive_inverse_map as wire_drive_inverse_map
from neuron_sim.actuation.wiring import drive_irregular_clock as wire_drive_irregular_clock
from neuron_sim.actuation.wiring import drive_joint_init as wire_drive_joint_init
from neuron_sim.actuation.wiring import drive_joint_limits as wire_drive_joint_limits
from neuron_sim.actuation.wiring import drive_lag as wire_drive_lag
from neuron_sim.actuation.wiring import drive_loss_dispatch as wire_drive_loss_dispatch
from neuron_sim.actuation.wiring import drive_mutual_inductance as wire_drive_mutual_inductance
from neuron_sim.actuation.wiring import drive_notch_response as wire_drive_notch_response
from neuron_sim.actuation.wiring import drive_overload_budget as wire_drive_overload_budget
from neuron_sim.actuation.wiring import drive_parameter_drift as wire_drive_parameter_drift
from neuron_sim.actuation.wiring import drive_path_timing as wire_drive_path_timing
from neuron_sim.actuation.wiring import drive_power as wire_drive_power
from neuron_sim.actuation.wiring import drive_power_efficiency as wire_drive_power_efficiency
from neuron_sim.actuation.wiring import drive_power_priority as wire_drive_power_priority
from neuron_sim.actuation.wiring import drive_power_window as wire_drive_power_window
from neuron_sim.actuation.wiring import drive_preload_balance as wire_drive_preload_balance
from neuron_sim.actuation.wiring import drive_presliding as wire_drive_presliding
from neuron_sim.actuation.wiring import drive_relay as wire_drive_relay
from neuron_sim.actuation.wiring import drive_reversal as wire_drive_reversal
from neuron_sim.actuation.wiring import drive_shared_cooling as wire_drive_shared_cooling
from neuron_sim.actuation.wiring import drive_slew as wire_drive_slew
from neuron_sim.actuation.wiring import drive_slider_crank as wire_drive_slider_crank
from neuron_sim.actuation.wiring import drive_smooth_allocation as wire_drive_smooth_allocation
from neuron_sim.actuation.wiring import drive_source_polarization as wire_drive_source_polarization
from neuron_sim.actuation.wiring import drive_speed_loop as wire_drive_speed_loop
from neuron_sim.actuation.wiring import drive_thermal as wire_drive_thermal
from neuron_sim.actuation.wiring import drive_thermal_cycles as wire_drive_thermal_cycles
from neuron_sim.actuation.wiring import drive_torque_ripple as wire_drive_torque_ripple
from neuron_sim.actuation.wiring import drive_torsion_chain as wire_drive_torsion_chain
from neuron_sim.actuation.wiring import drive_visco_link as wire_drive_visco_link
from neuron_sim.actuation.wiring import drive_wakeup as wire_drive_wakeup
from neuron_sim.actuation.wiring import dual_encoder_elastic as wire_dual_encoder_elastic
from neuron_sim.actuation.wiring import friction_brake_drive as wire_friction_brake_drive
from neuron_sim.actuation.wiring import general_actuator_restart as wire_general_actuator_restart
from neuron_sim.actuation.wiring import implicit_pd as wire_implicit_pd
from neuron_sim.actuation.wiring import implicit_pd_antiwindup as wire_implicit_pd_antiwindup
from neuron_sim.actuation.wiring import implicit_pd_ball as wire_implicit_pd_ball
from neuron_sim.actuation.wiring import implicit_pd_coupled as wire_implicit_pd_coupled
from neuron_sim.actuation.wiring import implicit_pd_energy_budget as wire_implicit_pd_energy_budget
from neuron_sim.actuation.wiring import implicit_pd_restart as wire_implicit_pd_restart
from neuron_sim.actuation.wiring import implicit_pd_sample_hold as wire_implicit_pd_sample_hold
from neuron_sim.actuation.wiring import implicit_pd_soft_limits as wire_implicit_pd_soft_limits
from neuron_sim.actuation.wiring import implicit_pd_transfer as wire_implicit_pd_transfer
from neuron_sim.actuation.wiring import motor_current as wire_motor_current
from neuron_sim.actuation.wiring import motor_power_off as wire_motor_power_off
from neuron_sim.actuation.wiring import motor_switch_cycle as wire_motor_switch_cycle
from neuron_sim.actuation.wiring import overrunning_drive as wire_overrunning_drive
from neuron_sim.actuation.wiring import parameter_drift as wire_parameter_drift
from neuron_sim.actuation.wiring import pd_actuator_allocation as wire_pd_actuator_allocation
from neuron_sim.actuation.wiring import pd_async_measurement as wire_pd_async_measurement
from neuron_sim.actuation.wiring import pd_bimanual as wire_pd_bimanual
from neuron_sim.actuation.wiring import pd_constraint_projection as wire_pd_constraint_projection
from neuron_sim.actuation.wiring import pd_coupled_antiwindup as wire_pd_coupled_antiwindup
from neuron_sim.actuation.wiring import pd_elastic_force as wire_pd_elastic_force
from neuron_sim.actuation.wiring import pd_encoder_unwrap as wire_pd_encoder_unwrap
from neuron_sim.actuation.wiring import pd_energy_tank as wire_pd_energy_tank
from neuron_sim.actuation.wiring import pd_gain_transition as wire_pd_gain_transition
from neuron_sim.actuation.wiring import pd_hybrid_force as wire_pd_hybrid_force
from neuron_sim.actuation.wiring import pd_inverse_feedforward as wire_pd_inverse_feedforward
from neuron_sim.actuation.wiring import pd_law as wire_pd_law
from neuron_sim.actuation.wiring import pd_measurement_delay as wire_pd_measurement_delay
from neuron_sim.actuation.wiring import pd_modal_gain as wire_pd_modal_gain
from neuron_sim.actuation.wiring import pd_momentum_observer as wire_pd_momentum_observer
from neuron_sim.actuation.wiring import pd_motion_envelope as wire_pd_motion_envelope
from neuron_sim.actuation.wiring import pd_moving_reference as wire_pd_moving_reference
from neuron_sim.actuation.wiring import pd_multi_endpoint as wire_pd_multi_endpoint
from neuron_sim.actuation.wiring import pd_nullspace as wire_pd_nullspace
from neuron_sim.actuation.wiring import pd_observation_gap as wire_pd_observation_gap
from neuron_sim.actuation.wiring import pd_path_follow as wire_pd_path_follow
from neuron_sim.actuation.wiring import pd_payload as wire_pd_payload
from neuron_sim.actuation.wiring import pd_periodic_track as wire_pd_periodic_track
from neuron_sim.actuation.wiring import pd_rank_adaptation as wire_pd_rank_adaptation
from neuron_sim.actuation.wiring import pd_relative_frame as wire_pd_relative_frame
from neuron_sim.actuation.wiring import pd_replan as wire_pd_replan
from neuron_sim.actuation.wiring import pd_rotation_curve as wire_pd_rotation_curve
from neuron_sim.actuation.wiring import pd_rotation_slew as wire_pd_rotation_slew
from neuron_sim.actuation.wiring import pd_shard_layout as wire_pd_shard_layout
from neuron_sim.actuation.wiring import pd_stopping_envelope as wire_pd_stopping_envelope
from neuron_sim.actuation.wiring import pd_sync_graph as wire_pd_sync_graph
from neuron_sim.actuation.wiring import pd_target_fusion as wire_pd_target_fusion
from neuron_sim.actuation.wiring import pd_target_region as wire_pd_target_region
from neuron_sim.actuation.wiring import pd_target_shaping as wire_pd_target_shaping
from neuron_sim.actuation.wiring import pd_task_priority as wire_pd_task_priority
from neuron_sim.actuation.wiring import pd_task_subspace as wire_pd_task_subspace
from neuron_sim.actuation.wiring import pd_trajectory_clock as wire_pd_trajectory_clock
from neuron_sim.actuation.wiring import pd_voltage_envelope as wire_pd_voltage_envelope
from neuron_sim.actuation.wiring import pneumatic_drive as wire_pneumatic_drive
from neuron_sim.actuation.wiring import pose_implicit_pd as wire_pose_implicit_pd
from neuron_sim.actuation.wiring import power_group_batch as wire_power_group_batch
from neuron_sim.actuation.wiring import regen_diversion as wire_regen_diversion
from neuron_sim.actuation.wiring import resident_act_derivative_pack as wire_resident_act_derivative_pack
from neuron_sim.actuation.wiring import reversible_drive_energy as wire_reversible_drive_energy
from neuron_sim.actuation.wiring import scene_drive_thermal as wire_scene_drive_thermal
from neuron_sim.actuation.wiring import series_elastic_drive as wire_series_elastic_drive
from neuron_sim.actuation.wiring import shared_current_limit as wire_shared_current_limit
from neuron_sim.actuation.wiring import trajectory_implicit_pd as wire_trajectory_implicit_pd
from neuron_sim.actuation.wiring import variable_ratio_drive as wire_variable_ratio_drive
from neuron_sim.actuation.wiring import view_action_chunks as wire_view_action_chunks
from neuron_sim.actuation.wiring import view_control_ownership as wire_view_control_ownership
from neuron_sim.actuation.wiring import winding_implicit_thermal as wire_winding_implicit_thermal
from neuron_sim import ops
from neuron_sim.errors import InvalidTypeError, OptionsError
from neuron_sim.runtime import attach, launcher, layout, plan, step_extension
from neuron_sim.runtime.attach import Attachment, Stage

__all__ = ["MLP", "OPERATORS", "Chambers", "Channel", "ImplicitPD", "Motor", "Options", "Solver"]

OPERATORS = {
    "actuation": Stage("step"),
    "actuation_muscle": Stage("step"),
    "dual_chamber_drive": Stage(
        "step", option="chambers",
        value="Chambers(actuator_id=..., area=..., volume0=..., bulk_modulus=..., valve_coef=..., leak_coef=..., "
              "forcerange=..., supply_pressure=..., return_pressure=...)"),
    "explicit_actuator": Stage("step", option="channels"),
    "general_drive_step": Stage("step", option="drive", value="general"),
    "implicit_muscle_velocity": Stage(
        "step", reason="it runs only inside the step of the implicitfast integrator, for muscle actuators: a model "
                       "whose integrator is implicitfast, or ns.rigid.Options(integrator='implicitfast'); the "
                       "euler and rk4 steps and a model without muscles never run it, and no actuation option "
                       "selects it"),
    "implicit_pd_loaded_step": Stage("step", option="implicit_pd"),
    "motor_envelope": Stage("step", option="implicit_pd",
                            value="ImplicitPD(mass_response=..., pd_speed=..., pd_drive=..., pd_brake=...)"),
    "step_explicit_actuator": Stage("step", option="channels"),
    "step_general_drive": Stage("step", option="drive", value="general"),
    "step_implicit_pd": Stage("step", option="implicit_pd"),
    "task_position_pd": Stage("step", option="implicit_pd"),
    "transmission": Stage("step"),
    "action_delay_batch": Stage("step", option="drive", value="action_delay_batch"),
    "action_interpolation": Stage("step", option="inserts", value=("action_interpolation",)),
    "action_repeat_reduce": Stage(
        "tool",
        reads={"sim": "sim", "device": "device"},
        constants=("repeat", "fields", "reward", "terminated", "truncated", "discount"),
        entry=wire_action_repeat_reduce.run),
    "action_routing": Stage(
        "tool",
        reads={"baseline": "data.ctrl", "ctrladr": "model.actuator_ctrladr",
               "ctrllimited": "model.actuator_ctrllimited", "ctrlrange": "model.actuator_ctrlrange",
               "device": "device"},
        writes={"ctrl": "data.ctrl"},
        constants=("action", "routes", "slots", "disabled", "reset_ids"),
        entry=wire_action_routing.run),
    "action_slew_profile": Stage("step", option="inserts", value=("action_slew_profile",)),
    "actuation_shard_layout": Stage(
        "tool",
        reads={"sim": "sim"},
        constants=("groups", "G"),
        entry=wire_actuation_shard_layout.run),
    "actuator_antagonistic": Stage("step", option="inserts", value=("actuator_antagonistic",)),
    "actuator_bus_network": Stage("step", option="inserts", value=("actuator_bus_network",)),
    "actuator_current_loop": Stage("step", option="inserts", value=("actuator_current_loop",)),
    "actuator_flux_feedback": Stage("step", option="inserts", value=("actuator_flux_feedback",)),
    "actuator_multirate_activation": Stage("step", option="drive", value="actuator_multirate_activation"),
    "actuator_parallel_elastic": Stage("step", option="inserts", value=("actuator_parallel_elastic",)),
    "actuator_second_order": Stage("step", option="drive", value="actuator_second_order"),
    "actuator_winding_heat": Stage("step", option="inserts", value=("actuator_winding_heat",)),
    "cam_profile_drive": Stage("step", option="drive", value="cam_profile_drive"),
    "control_clock": Stage("step", option="inserts", value=("control_clock",)),
    "control_packet_state": Stage("step", option="inserts", value=("control_packet_state",)),
    "current_feedback_range": Stage("step", option="inserts", value=("current_feedback_range",)),
    "current_gain_schedule": Stage("step", option="inserts", value=("current_gain_schedule",)),
    "drive_backlash": Stage("step", option="inserts", value=("drive_backlash",)),
    "drive_brake_blend": Stage("step", option="inserts", value=("drive_brake_blend",)),
    "drive_branch_fallback": Stage("step", option="inserts", value=("drive_branch_fallback",)),
    "drive_calibration_map": Stage("step", option="drive", value="drive_calibration_map"),
    "drive_clutch_sync": Stage("step", option="inserts", value=("drive_clutch_sync",)),
    "drive_common_shaft": Stage("step", option="inserts", value=("drive_common_shaft",)),
    "drive_current_slew": Stage("step", option="inserts", value=("drive_current_slew",)),
    "drive_dc_bus": Stage("step", option="inserts", value=("drive_dc_bus",)),
    "drive_dc_link": Stage("step", option="inserts", value=("drive_dc_link",)),
    "drive_electrothermal": Stage("step", option="inserts", value=("drive_electrothermal",)),
    "drive_end_cushion": Stage("step", option="inserts", value=("drive_end_cushion",)),
    "drive_energy_store": Stage("step", option="inserts", value=("drive_energy_store",)),
    "drive_flux_curve": Stage("step", option="inserts", value=("drive_flux_curve",)),
    "drive_fractional_delay": Stage("step", option="drive", value="drive_fractional_delay"),
    "drive_inverse_map": Stage("step", option="inserts", value=("drive_inverse_map",)),
    "drive_irregular_clock": Stage("step", option="drive", value="drive_irregular_clock"),
    "drive_joint_init": Stage(
        "tool",
        reads={"actuator_moment": "data.actuator_moment", "qvel": "data.qvel", "opt": "model.opt", "device": "device"},
        constants=("previous", "episode", "mode", "voltage", "group", "resistance", "inductance", "torque_constant",
                   "current_limit", "ambient", "heat_capacity", "conductance", "onset", "cutoff", "capacity",
                   "voltage_limit", "drive_budget", "regen_budget", "point", "history"),
        entry=wire_drive_joint_init.run),
    "drive_joint_limits": Stage("step", option="inserts", value=("drive_joint_limits",)),
    "drive_lag": Stage("step", option="drive", value="drive_lag"),
    "drive_loss_dispatch": Stage("step", option="inserts", value=("drive_loss_dispatch",)),
    "drive_mutual_inductance": Stage("step", option="inserts", value=("drive_mutual_inductance",)),
    "drive_notch_response": Stage("step", option="inserts", value=("drive_notch_response",)),
    "drive_overload_budget": Stage("step", option="inserts", value=("drive_overload_budget",)),
    "drive_parameter_drift": Stage("step", option="inserts", value=("drive_parameter_drift",)),
    "drive_path_timing": Stage("step", option="inserts", value=("drive_path_timing",)),
    "drive_power": Stage("step", option="inserts", value=("drive_power",)),
    "drive_power_efficiency": Stage("step", option="inserts", value=("drive_power_efficiency",)),
    "drive_power_priority": Stage("step", option="inserts", value=("drive_power_priority",)),
    "drive_power_window": Stage("step", option="inserts", value=("drive_power_window",)),
    "drive_preload_balance": Stage(
        "tool",
        reads={"qpos": "data.qpos", "actuator_moment": "data.actuator_moment", "device": "device"},
        constants=("target", "stiffness", "state", "force_min", "force_max", "env_ids"),
        entry=wire_drive_preload_balance.run),
    "drive_presliding": Stage("step", option="inserts", value=("drive_presliding",)),
    "drive_relay": Stage("step", option="drive", value="drive_relay"),
    "drive_reversal": Stage("step", option="inserts", value=("drive_reversal",)),
    "drive_shared_cooling": Stage("step", option="inserts", value=("drive_shared_cooling",)),
    "drive_slew": Stage("step", option="inserts", value=("drive_slew",)),
    "drive_slider_crank": Stage("step", option="drive", value="drive_slider_crank"),
    "drive_smooth_allocation": Stage("step", option="inserts", value=("drive_smooth_allocation",)),
    "drive_source_polarization": Stage("step", option="inserts", value=("drive_source_polarization",)),
    "drive_speed_loop": Stage("step", option="inserts", value=("drive_speed_loop",)),
    "drive_thermal": Stage("step", option="inserts", value=("drive_thermal",)),
    "drive_thermal_cycles": Stage("step", option="inserts", value=("drive_thermal_cycles",)),
    "drive_torque_ripple": Stage("step", option="inserts", value=("drive_torque_ripple",)),
    "drive_torsion_chain": Stage("step", option="inserts", value=("drive_torsion_chain",)),
    "drive_visco_link": Stage("step", option="inserts", value=("drive_visco_link",)),
    "drive_wakeup": Stage(
        "before",
        reads={"sim": "sim", "device": "device", "ctrl": "data.ctrl", "reference": "state.drive_wakeup_reference",
               "primed": "state.drive_wakeup_primed", "transmission": "const.transmission",
               "enabled": "const.enabled"},
        writes={"reference": "state.drive_wakeup_reference", "primed": "state.drive_wakeup_primed"},
        constants=("transmission", "enabled"),
        entry=wire_drive_wakeup.entry),
    "dual_encoder_elastic": Stage("step", option="inserts", value=("dual_encoder_elastic",)),
    "friction_brake_drive": Stage("step", option="inserts", value=("friction_brake_drive",)),
    "general_actuator_restart": Stage(
        "tool",
        reads={"sim": "sim", "device": "device"},
        constants=("action", "actuator_id", "archive", "env_ids", "restore_ctrl"),
        entry=wire_general_actuator_restart.run),
    "implicit_orientation_pd": Stage(
        "standalone", reason="the implicit PD step reuses only its orientation error helper"),
    "implicit_pd": Stage("step", option="pd_law", value="implicit_pd"),
    "implicit_pd_antiwindup": Stage("step", option="pd_law", value="implicit_pd_antiwindup"),
    "implicit_pd_ball": Stage("step", option="pd_law", value="implicit_pd_ball"),
    "implicit_pd_coupled": Stage("step", option="pd_law", value="implicit_pd_coupled"),
    "implicit_pd_energy_budget": Stage("step", option="pd_law", value="implicit_pd_energy_budget"),
    "implicit_pd_restart": Stage(
        "tool",
        reads={"sim": "sim", "device": "device"},
        constants=("snapshot", "env_ids", "src_ids"),
        entry=wire_implicit_pd_restart.run),
    "implicit_pd_sample_hold": Stage("step", option="pd_law", value="implicit_pd_sample_hold"),
    "implicit_pd_scalar": Stage("step", option="pd_law", value="implicit_pd"),
    "implicit_pd_soft_limits": Stage("step", option="pd_law", value="implicit_pd_soft_limits"),
    "implicit_pd_step": Stage(
        "standalone", reason="the implicit PD step reuses its helpers, never the operator itself"),
    "implicit_pd_transfer": Stage("step", option="pd_law", value="implicit_pd_transfer"),
    "motor_current": Stage("step", option="inserts", value=("motor_current",)),
    "motor_power_off": Stage("step", option="inserts", value=("motor_power_off",)),
    "motor_switch_cycle": Stage("step", option="inserts", value=("motor_switch_cycle",)),
    "overrunning_drive": Stage("step", option="inserts", value=("overrunning_drive",)),
    "parameter_drift": Stage(
        "tool",
        reads={"sim": "sim", "device": "device"},
        constants=("baseline", "bias", "innovation", "tau", "sigma", "bounds", "dt", "group", "enabled", "frozen",
                   "reset", "restore"),
        entry=wire_parameter_drift.run),
    "pd_actuator_allocation": Stage("step", option="pd_law", value="pd_actuator_allocation"),
    "pd_async_measurement": Stage("step", option="pd_law", value="pd_async_measurement"),
    "pd_bimanual": Stage("step", option="pd_law", value="pd_bimanual"),
    "pd_constraint_projection": Stage("step", option="pd_law", value="pd_constraint_projection"),
    "pd_coupled_antiwindup": Stage("step", option="pd_law", value="pd_coupled_antiwindup"),
    "pd_elastic_force": Stage("step", option="pd_law", value="pd_elastic_force"),
    "pd_encoder_unwrap": Stage("step", option="pd_law", value="pd_encoder_unwrap"),
    "pd_energy_tank": Stage("step", option="pd_law", value="pd_energy_tank"),
    "pd_gain_transition": Stage("step", option="pd_law", value="pd_gain_transition"),
    "pd_hybrid_force": Stage("step", option="pd_law", value="pd_hybrid_force"),
    "pd_inverse_feedforward": Stage("step", option="pd_law", value="pd_inverse_feedforward"),
    "pd_measurement_delay": Stage("step", option="pd_law", value="pd_measurement_delay"),
    "pd_modal_gain": Stage("step", option="pd_law", value="pd_modal_gain"),
    "pd_momentum_observer": Stage("step", option="pd_law", value="pd_momentum_observer"),
    "pd_motion_envelope": Stage("step", option="pd_law", value="pd_motion_envelope"),
    "pd_moving_reference": Stage("step", option="pd_law", value="pd_moving_reference"),
    "pd_multi_endpoint": Stage("step", option="pd_law", value="pd_multi_endpoint"),
    "pd_nullspace": Stage("step", option="pd_law", value="pd_nullspace"),
    "pd_observation_gap": Stage("step", option="pd_law", value="pd_observation_gap"),
    "pd_path_follow": Stage("step", option="pd_law", value="pd_path_follow"),
    "pd_payload": Stage("step", option="pd_law", value="pd_payload"),
    "pd_periodic_track": Stage("step", option="pd_law", value="pd_periodic_track"),
    "pd_rank_adaptation": Stage("step", option="pd_law", value="pd_rank_adaptation"),
    "pd_relative_frame": Stage("step", option="pd_law", value="pd_relative_frame"),
    "pd_replan": Stage("step", option="pd_law", value="pd_replan"),
    "pd_rotation_curve": Stage("step", option="pd_law", value="pd_rotation_curve"),
    "pd_rotation_slew": Stage("step", option="pd_law", value="pd_rotation_slew"),
    "pd_shard_layout": Stage(
        "tool",
        reads={"sim": "sim"},
        constants=("shard_rows", "env_ids", "history", "model_version", "model_valid", "record"),
        entry=wire_pd_shard_layout.run),
    "pd_stopping_envelope": Stage("step", option="pd_law", value="pd_stopping_envelope"),
    "pd_sync_graph": Stage("step", option="pd_law", value="pd_sync_graph"),
    "pd_target_fusion": Stage("step", option="pd_law", value="pd_target_fusion"),
    "pd_target_region": Stage("step", option="pd_law", value="pd_target_region"),
    "pd_target_shaping": Stage("step", option="pd_law", value="pd_target_shaping"),
    "pd_task_priority": Stage("step", option="pd_law", value="pd_task_priority"),
    "pd_task_subspace": Stage("step", option="pd_law", value="pd_task_subspace"),
    "pd_trajectory_clock": Stage("step", option="pd_law", value="pd_trajectory_clock"),
    "pd_voltage_envelope": Stage("step", option="pd_law", value="pd_voltage_envelope"),
    "pneumatic_drive": Stage("step", option="inserts", value=("pneumatic_drive",)),
    "pose_implicit_pd": Stage("step", option="pd_law", value="pose_implicit_pd"),
    "power_group_batch": Stage("step", option="inserts", value=("power_group_batch",)),
    "regen_diversion": Stage("step", option="inserts", value=("regen_diversion",)),
    "resident_act_derivative_pack": Stage("step", option="drive", value="resident_act_derivative_pack"),
    "reversible_drive_energy": Stage("step", option="inserts", value=("reversible_drive_energy",)),
    "scene_drive_thermal": Stage(
        "tool",
        reads={"sim": "sim"},
        constants=("records",),
        entry=wire_scene_drive_thermal.run),
    "series_elastic_drive": Stage("step", option="inserts", value=("series_elastic_drive",)),
    "shared_current_limit": Stage("step", option="inserts", value=("shared_current_limit",)),
    "trajectory_implicit_pd": Stage("step", option="pd_law", value="trajectory_implicit_pd"),
    "transmission_pd": Stage("step", option="pd_law", value="implicit_pd_energy_budget"),
    "variable_ratio_drive": Stage("step", option="inserts", value=("variable_ratio_drive",)),
    "view_action_chunks": Stage(
        "tool",
        reads={"time": "data.time", "ctrl": "data.ctrl", "device": "device"},
        writes={"ctrl": "data.ctrl"},
        constants=("chunks",),
        entry=wire_view_action_chunks.run),
    "view_control_ownership": Stage(
        "tool",
        reads={"time": "data.time", "ctrl": "data.ctrl", "opt": "model.opt", "device": "device"},
        writes={"ctrl": "data.ctrl"},
        constants=("ownership", "commands", "reset_ids", "now", "columns"),
        entry=wire_view_control_ownership.run),
    "winding_implicit_thermal": Stage("step", option="inserts", value=("winding_implicit_thermal",)),
}

# Operator -> the Options fields its row needs besides its own selection: every pd_law replaces the implicit
# PD step, so it is given together with implicit_pd (Options refuses a pd_law without it).
TERM_STATE = {
    "implicit_pd": ("implicit_pd",),
    "implicit_pd_antiwindup": ("implicit_pd",),
    "implicit_pd_ball": ("implicit_pd",),
    "implicit_pd_coupled": ("implicit_pd",),
    "implicit_pd_energy_budget": ("implicit_pd",),
    "implicit_pd_sample_hold": ("implicit_pd",),
    "implicit_pd_scalar": ("implicit_pd",),
    "implicit_pd_soft_limits": ("implicit_pd",),
    "implicit_pd_transfer": ("implicit_pd",),
    "pd_actuator_allocation": ("implicit_pd",),
    "pd_async_measurement": ("implicit_pd",),
    "pd_bimanual": ("implicit_pd",),
    "pd_constraint_projection": ("implicit_pd",),
    "pd_coupled_antiwindup": ("implicit_pd",),
    "pd_elastic_force": ("implicit_pd",),
    "pd_encoder_unwrap": ("implicit_pd",),
    "pd_energy_tank": ("implicit_pd",),
    "pd_gain_transition": ("implicit_pd",),
    "pd_hybrid_force": ("implicit_pd",),
    "pd_inverse_feedforward": ("implicit_pd",),
    "pd_measurement_delay": ("implicit_pd",),
    "pd_modal_gain": ("implicit_pd",),
    "pd_momentum_observer": ("implicit_pd",),
    "pd_motion_envelope": ("implicit_pd",),
    "pd_moving_reference": ("implicit_pd",),
    "pd_multi_endpoint": ("implicit_pd",),
    "pd_nullspace": ("implicit_pd",),
    "pd_observation_gap": ("implicit_pd",),
    "pd_path_follow": ("implicit_pd",),
    "pd_payload": ("implicit_pd",),
    "pd_periodic_track": ("implicit_pd",),
    "pd_rank_adaptation": ("implicit_pd",),
    "pd_relative_frame": ("implicit_pd",),
    "pd_replan": ("implicit_pd",),
    "pd_rotation_curve": ("implicit_pd",),
    "pd_rotation_slew": ("implicit_pd",),
    "pd_stopping_envelope": ("implicit_pd",),
    "pd_sync_graph": ("implicit_pd",),
    "pd_target_fusion": ("implicit_pd",),
    "pd_target_region": ("implicit_pd",),
    "pd_target_shaping": ("implicit_pd",),
    "pd_task_priority": ("implicit_pd",),
    "pd_task_subspace": ("implicit_pd",),
    "pd_trajectory_clock": ("implicit_pd",),
    "pd_voltage_envelope": ("implicit_pd",),
    "pose_implicit_pd": ("implicit_pd",),
    "trajectory_implicit_pd": ("implicit_pd",),
    "transmission_pd": ("implicit_pd",),
}


_SEGMENTS = frozenset((*(binding.segment for binding in (EXPLICIT, GENERAL, IMPLICIT_PD)), wire_chain.SEGMENT,
                       wire_pd_law.SEGMENT, wire_drive_wakeup.SEGMENT))
_PACK = "resident_act_derivative_pack"
_LAWS = {
    "action_delay_batch": wire_action_delay_batch,
    "actuator_multirate_activation": wire_actuator_multirate_activation,
    "actuator_second_order": wire_actuator_second_order,
    "cam_profile_drive": wire_cam_profile_drive,
    "drive_calibration_map": wire_drive_calibration_map,
    "drive_fractional_delay": wire_drive_fractional_delay,
    "drive_irregular_clock": wire_drive_irregular_clock,
    "drive_lag": wire_drive_lag,
    "drive_relay": wire_drive_relay,
    "drive_slider_crank": wire_drive_slider_crank,
}
_INSERTS = {
    "action_interpolation": wire_action_interpolation,
    "action_slew_profile": wire_action_slew_profile,
    "actuator_antagonistic": wire_actuator_antagonistic,
    "actuator_bus_network": wire_actuator_bus_network,
    "actuator_current_loop": wire_actuator_current_loop,
    "actuator_flux_feedback": wire_actuator_flux_feedback,
    "actuator_parallel_elastic": wire_actuator_parallel_elastic,
    "actuator_winding_heat": wire_actuator_winding_heat,
    "control_clock": wire_control_clock,
    "control_packet_state": wire_control_packet_state,
    "current_feedback_range": wire_current_feedback_range,
    "current_gain_schedule": wire_current_gain_schedule,
    "drive_backlash": wire_drive_backlash,
    "drive_brake_blend": wire_drive_brake_blend,
    "drive_branch_fallback": wire_drive_branch_fallback,
    "drive_clutch_sync": wire_drive_clutch_sync,
    "drive_common_shaft": wire_drive_common_shaft,
    "drive_current_slew": wire_drive_current_slew,
    "drive_dc_bus": wire_drive_dc_bus,
    "drive_dc_link": wire_drive_dc_link,
    "drive_electrothermal": wire_drive_electrothermal,
    "drive_end_cushion": wire_drive_end_cushion,
    "drive_energy_store": wire_drive_energy_store,
    "drive_flux_curve": wire_drive_flux_curve,
    "drive_inverse_map": wire_drive_inverse_map,
    "drive_joint_limits": wire_drive_joint_limits,
    "drive_loss_dispatch": wire_drive_loss_dispatch,
    "drive_mutual_inductance": wire_drive_mutual_inductance,
    "drive_notch_response": wire_drive_notch_response,
    "drive_overload_budget": wire_drive_overload_budget,
    "drive_parameter_drift": wire_drive_parameter_drift,
    "drive_path_timing": wire_drive_path_timing,
    "drive_power": wire_drive_power,
    "drive_power_efficiency": wire_drive_power_efficiency,
    "drive_power_priority": wire_drive_power_priority,
    "drive_power_window": wire_drive_power_window,
    "drive_presliding": wire_drive_presliding,
    "drive_reversal": wire_drive_reversal,
    "drive_shared_cooling": wire_drive_shared_cooling,
    "drive_slew": wire_drive_slew,
    "drive_smooth_allocation": wire_drive_smooth_allocation,
    "drive_source_polarization": wire_drive_source_polarization,
    "drive_speed_loop": wire_drive_speed_loop,
    "drive_thermal": wire_drive_thermal,
    "drive_thermal_cycles": wire_drive_thermal_cycles,
    "drive_torque_ripple": wire_drive_torque_ripple,
    "drive_torsion_chain": wire_drive_torsion_chain,
    "drive_visco_link": wire_drive_visco_link,
    "dual_encoder_elastic": wire_dual_encoder_elastic,
    "friction_brake_drive": wire_friction_brake_drive,
    "motor_current": wire_motor_current,
    "motor_power_off": wire_motor_power_off,
    "motor_switch_cycle": wire_motor_switch_cycle,
    "overrunning_drive": wire_overrunning_drive,
    "pneumatic_drive": wire_pneumatic_drive,
    "power_group_batch": wire_power_group_batch,
    "regen_diversion": wire_regen_diversion,
    "reversible_drive_energy": wire_reversible_drive_energy,
    "series_elastic_drive": wire_series_elastic_drive,
    "shared_current_limit": wire_shared_current_limit,
    "variable_ratio_drive": wire_variable_ratio_drive,
    "winding_implicit_thermal": wire_winding_implicit_thermal,
}
_DRIVES = (None, "general", _PACK, *_LAWS)
_PD_LAWS = {
    "implicit_pd": wire_implicit_pd,
    "implicit_pd_antiwindup": wire_implicit_pd_antiwindup,
    "implicit_pd_ball": wire_implicit_pd_ball,
    "implicit_pd_coupled": wire_implicit_pd_coupled,
    "implicit_pd_energy_budget": wire_implicit_pd_energy_budget,
    "implicit_pd_sample_hold": wire_implicit_pd_sample_hold,
    "implicit_pd_soft_limits": wire_implicit_pd_soft_limits,
    "implicit_pd_transfer": wire_implicit_pd_transfer,
    "pd_actuator_allocation": wire_pd_actuator_allocation,
    "pd_async_measurement": wire_pd_async_measurement,
    "pd_bimanual": wire_pd_bimanual,
    "pd_constraint_projection": wire_pd_constraint_projection,
    "pd_coupled_antiwindup": wire_pd_coupled_antiwindup,
    "pd_elastic_force": wire_pd_elastic_force,
    "pd_encoder_unwrap": wire_pd_encoder_unwrap,
    "pd_energy_tank": wire_pd_energy_tank,
    "pd_gain_transition": wire_pd_gain_transition,
    "pd_hybrid_force": wire_pd_hybrid_force,
    "pd_inverse_feedforward": wire_pd_inverse_feedforward,
    "pd_measurement_delay": wire_pd_measurement_delay,
    "pd_modal_gain": wire_pd_modal_gain,
    "pd_momentum_observer": wire_pd_momentum_observer,
    "pd_motion_envelope": wire_pd_motion_envelope,
    "pd_moving_reference": wire_pd_moving_reference,
    "pd_multi_endpoint": wire_pd_multi_endpoint,
    "pd_nullspace": wire_pd_nullspace,
    "pd_observation_gap": wire_pd_observation_gap,
    "pd_path_follow": wire_pd_path_follow,
    "pd_payload": wire_pd_payload,
    "pd_periodic_track": wire_pd_periodic_track,
    "pd_rank_adaptation": wire_pd_rank_adaptation,
    "pd_relative_frame": wire_pd_relative_frame,
    "pd_replan": wire_pd_replan,
    "pd_rotation_curve": wire_pd_rotation_curve,
    "pd_rotation_slew": wire_pd_rotation_slew,
    "pd_stopping_envelope": wire_pd_stopping_envelope,
    "pd_sync_graph": wire_pd_sync_graph,
    "pd_target_fusion": wire_pd_target_fusion,
    "pd_target_region": wire_pd_target_region,
    "pd_target_shaping": wire_pd_target_shaping,
    "pd_task_priority": wire_pd_task_priority,
    "pd_task_subspace": wire_pd_task_subspace,
    "pd_trajectory_clock": wire_pd_trajectory_clock,
    "pd_voltage_envelope": wire_pd_voltage_envelope,
    "pose_implicit_pd": wire_pose_implicit_pd,
    "trajectory_implicit_pd": wire_trajectory_implicit_pd,
}

# Step options that select glue by name: a glue with constants is selected with ns.ops.Use(name, **constants).
_OPTION_GLUE = MappingProxyType({"drive": _LAWS, "inserts": _INSERTS, "pd_law": _PD_LAWS})


def _member(table, field, item):
    """``(name, module, constants)`` of one drive-chain selection, constants checked."""
    if isinstance(item, ops.Use):
        name, constants = item.name, item.options()
    elif isinstance(item, str):
        name, constants = item, {}
    else:
        raise InvalidTypeError(f"actuation Options.{field}: {field} takes a name or ops.Use, not {type(item).__name__}")
    if name not in table:
        raise OptionsError(f"actuation Options.{field}: {field} {name!r}; expected one of {', '.join(sorted(table))}")
    module = table[name]
    missing = sorted(set(module.CONSTANTS) - set(constants))
    unknown = sorted(set(constants) - set(module.CONSTANTS) - set(getattr(module, "OPTIONAL", ())))
    if missing or unknown:
        raise OptionsError(f"actuation Options.{field}: {name!r} constants: missing {missing}, unknown {unknown}")
    return name, module, constants


@dataclass(frozen=True)
class ImplicitPD:
    """Arguments of implicit PD feedback: inverse inertia, optional envelope tables, initial inputs.

    Parameters
    ----------
    mass_response : ndarray
        ``(nenv, nv, nv)`` inverse inertia the feedback is computed with.
    pd_speed, pd_drive, pd_brake : array_like, optional
        ``(nout, nk)`` envelope tables in actuator output order; give all three or none (default).
        They belong to the implicit PD step and are refused with ``Options.pd_law``.
    initial : mapping, optional
        Initial arrays of the other PD inputs by field name (targets, gains, ``pd_selected``,
        ``pd_enabled``, or the ``<law>_<field>`` inputs of a ``pd_law``); masks start False.
    """

    mass_response: np.ndarray
    pd_speed: np.ndarray | None = None
    pd_drive: np.ndarray | None = None
    pd_brake: np.ndarray | None = None
    initial: Mapping = field(default_factory=dict)


@dataclass(frozen=True)
class Chambers:
    """Dual-chamber fluid drives of the general drive, one per listed actuator.

    Each listed actuator must be a stateless unit motor (gain 1, no dynamics, no bias). It gets two
    activation slots, the A and B chamber pressures, after the model's own slots; its ``ctrl`` is the valve
    command (positive supplies A and drains B). The general drive step advances the pressures with
    ``dual_chamber_drive`` and the actuator force is the pressure force, bounded by ``forcerange`` before the
    tendon, actuator and joint force limits. The pressures start at zero; ``sim.write(act=...)`` sets them.

    Parameters
    ----------
    actuator_id : sequence of int
        ``(k,)`` unique actuator IDs.
    area, volume0, forcerange : array_like
        ``(k, 2)``: A/B piston areas, A/B volumes at zero actuator length, lower/upper force bounds.
    bulk_modulus, valve_coef, leak_coef : array_like
        ``(k,)`` fluid bulk modulus, valve flow coefficient and A-to-B leak coefficient.
    supply_pressure, return_pressure : float or array_like
        Supply and return pressures, each a scalar or ``(k,)``.
    substeps : int, optional
        Pressure integration substeps per step (default 1).
    """

    actuator_id: object
    area: object
    volume0: object
    bulk_modulus: object
    valve_coef: object
    leak_coef: object
    forcerange: object
    supply_pressure: object
    return_pressure: object
    substeps: int = 1


def _pd_tables(pd):
    curves = dict(pd_speed=pd.pd_speed, pd_drive=pd.pd_drive, pd_brake=pd.pd_brake)
    if not any(value is not None for value in curves.values()):
        return None
    if any(value is None for value in curves.values()):
        raise OptionsError("actuation Options.implicit_pd: ImplicitPD takes pd_speed, pd_drive and pd_brake together")

    def prepare(model):
        tables = {name: np.array(value, dtype=model.dtype) for name, value in curves.items()}
        return replace(model, arrays={**model.arrays, **tables})

    return prepare


def _explicit(channels):
    def prepare(model):
        # Earlier topics' prepares may have declared their extensions (solver noslip, sensors schedule);
        # configure refuses a second drive and the step's validation refuses conflicting ones.
        return step_explicit_actuator.configure(model, *channels)

    return prepare


def _bind(sim):
    plan.build_plan(sim._model)
    if sim._device == "trn":
        launcher.set_recorder(sim._recorder)
    sim._data = launcher.bind_batch(sim._model, sim._data)


@dataclass(frozen=True)
class Options:
    """Actuation of a simulation: at most one of ``drive``, ``channels`` and ``implicit_pd``.

    drive        ``"general"``: a general drive replaces actuation and advances activation itself
                 (``chambers`` adds its dual-chamber fluid drives).
                 ``"resident_act_derivative_pack"``: actuation with activation derivatives packed by
                 address (same forces; its own kernel on the simulator and the device).
                 ``ops.Use("drive_lag", tau_rise=, tau_release=, gain=, bias=)``: a drive law of the
                 drive chain replaces actuation (devices cpu and simulator). Every drive law has
                 required constants, so a bare name such as ``"drive_lag"`` raises ``ValueError``.
                 Further drive laws, a name with its constants in ``ops.Use``: activation laws that
                 write ``act`` (one activation slot per actuator) ``"actuator_second_order"`` (omega,
                 damping, gain, bias; optional enabled), ``"actuator_multirate_activation"`` (period,
                 phase, step_ticks, gain, bias and tau_rise, tau_release or omega, damping),
                 ``"drive_relay"`` (engage, release, min_dwell, tau, gain; optional enabled; error is
                 ctrl minus actuator length), ``"drive_irregular_clock"`` (capacity and tau or omega,
                 damping; inputs event_time, event_ctrl, event_count) and ``"drive_fractional_delay"``
                 (capacity, delay, second_order, gain, bias; tau_rise, tau_release and/or omega,
                 damping; optional linear, enabled); laws around the model's force law
                 ``"action_delay_batch"`` (capacity, delay; optional gain, bias, disabled),
                 ``"drive_calibration_map"`` (map_id, speed_axis, command_axis, torque, loss; optional
                 valid), ``"cam_profile_drive"`` (angle, lift, slope; optional drive_efficiency,
                 regen_efficiency, actuators) and ``"drive_slider_crank"`` (crank, rod, offset, branch,
                 stroke; optional forcerange, actuators; hinge-joint actuators).
    channels     ``Channel`` items: explicit scalar drives with their delay lines.
    implicit_pd  an ``ImplicitPD``: implicit feedback after ordinary actuation, before acceleration.
    pd_law       with ``implicit_pd``: another law in place of the implicit PD step,
                 ``ops.Use(name, **constants)``; a bare name only for a law without required constants
                 (else ``ValueError``) (devices cpu and simulator, and trainium for ``"implicit_pd_ball"``;
                 no envelope tables). Its inputs
                 are state fields ``<law>_<field>``, set in ``ImplicitPD(initial=...)`` and with
                 ``Solver.write``. Joint-space laws (hinge and slide joints only) see ordinary actuation
                 and ``qfrc_applied`` as a held load and add their force to ``qfrc_actuator``:
                 ``"implicit_pd"`` (inputs target_qpos, target_qvel, kp, kd; diagonal inertia),
                 ``"implicit_pd_coupled"`` (optional force_min, force_max; inputs as implicit_pd and
                 enabled), ``"implicit_pd_soft_limits"`` (lower, upper, limit_kp, limit_kd; optional
                 force_min, force_max, limited, iterations; inputs as implicit_pd_coupled; adds the stop
                 force too) and ``"trajectory_implicit_pd"`` (key_time, key_qpos, key_qvel, kp, kd;
                 optional force_min, force_max, enabled; sampled at the simulation time).
                 ``"implicit_pd_ball"`` (optional force_min, force_max; inputs per ball joint
                 target_qpos, target_qvel, kp, kd, enabled) drives every ball joint.
                 ``"pd_actuator_allocation"`` (optional weight, force_min, force_max; inputs as
                 implicit_pd and available per actuator) replaces the force of the available actuators.
                 Task-space laws use ``mass_response`` and body Jacobians: ``"pose_implicit_pd"`` (body;
                 optional force_min, force_max; inputs target_xpos, target_xquat, target_vel, kp, kd,
                 enabled) and ``"pd_bimanual"`` (bodies; optional force_min, force_max, weight, offset,
                 endpoint_enabled; the same inputs per body, gains per common and relative task).
                 Further joint-space laws: ``"implicit_pd_antiwindup"`` (integral_min, integral_max;
                 optional backcalc, conditional, force_min, force_max; inputs as implicit_pd_coupled and
                 ki; state integral), ``"pd_coupled_antiwindup"`` (backcalc; optional weight, force_min,
                 force_max; inputs as implicit_pd, ki and available per actuator; replaces the force of
                 the available actuators; state integral per actuator), ``"pd_async_measurement"``
                 (sources, packets; optional velocity_sources, velocity_packets, position_max_age,
                 velocity_max_age, position_available, velocity_available, force_min, force_max; inputs
                 position_ and velocity_ value, time, confidence, valid per packet and as implicit_pd and
                 enabled) and ``"pd_measurement_delay"`` (capacity, delay; optional max_age, force_min,
                 force_max; inputs as implicit_pd and enabled; state ring, cursor, length).
                 Transmission laws replace the force of the actuators they drive, with targets in
                 actuator length: ``"implicit_pd_energy_budget"`` (group_slots, capacity; optional
                 regen_limit; inputs target_length, target_velocity, kp, kd, enabled; state energy per
                 group), ``"pd_energy_tank"`` (group_slots, capacity, recovery_ratio; the same inputs;
                 state energy per group), ``"implicit_pd_sample_hold"`` (capacity, period, phase, delay,
                 substep_ticks; optional force_min, force_max; inputs target_ and measured_ time,
                 length, velocity records, kp, kd, enabled) and ``"implicit_pd_transfer"`` (gain, tau;
                 optional act_min, act_max, rate_down, rate_up; inputs target_length, target_velocity,
                 kp, kd, enabled, available and derating per drive; state act, active, force).
                 More joint-space laws: ``"pd_encoder_unwrap"`` (modulus, direction, zero, speed_min,
                 speed_max; optional force_min, force_max; inputs count, missing, rezero per degree of
                 freedom and time per environment, and as implicit_pd_coupled; drives on the unwrapped
                 encoder reading), ``"pd_gain_transition"`` (optional force_min, force_max; inputs as
                 implicit_pd_coupled and duration), ``"pd_inverse_feedforward"`` (optional force_min,
                 force_max, passive, feedforward; inputs as implicit_pd_coupled and target_qacc),
                 ``"pd_payload"`` (body, body_mass, body_ipos, body_inertia; optional feedforward,
                 force_min, force_max, passive; inputs as pd_inverse_feedforward and tool_id per
                 environment, -1: no tool) and ``"pd_momentum_observer"`` (time_constant; optional
                 compensation_limit, force_min, force_max, observing; inputs as implicit_pd_coupled;
                 state prediction, elapsed, estimate, observed). ``"pd_elastic_force"`` (axis, gear,
                 rotor_inertia, stiffness, damping; optional torque_min, torque_max, ki, backcalc,
                 integral_min, integral_max; inputs target_force, kp, kd per rotor; state
                 rotor_velocity, deflection, integral) adds the joint force of series-elastic rotors.
                 Task-space laws on body origins: ``"pd_hybrid_force"`` (bodies; optional force_min,
                 force_max; inputs per body frame, target_xpos, target_vel, target_force,
                 position_mask, force_mask, kp, kd and enabled) and ``"pd_modal_gain"`` (bodies, basis;
                 optional force_min, force_max; inputs target_xpos, target_vel per task coordinate,
                 frequency_hz, damping_ratio, enabled per mode).
                 Joint-space laws with their own history: ``"pd_motion_envelope"`` (lower, upper,
                 velocity_min, velocity_max, acceleration_min, acceleration_max, position_rate,
                 velocity_rate; optional position_weight, velocity_weight, force_min, force_max; inputs
                 desired_qpos, desired_qvel, kp, kd; state previous_qpos, previous_qvel),
                 ``"pd_periodic_track"`` (optional period, force_min, force_max; inputs as
                 implicit_pd_coupled, shortest and turns; state the lifted phase streams) and
                 ``"pd_observation_gap"`` (max_age, recovery_frames; optional force_min, force_max;
                 inputs missing and as implicit_pd; state the last readings and the estimate).
                 ``"pd_nullspace"`` (bodies; optional force_min, force_max, fixed; inputs target_xpos,
                 target_vel, kp, kd per task coordinate, ref_qpos, posture_kp, posture_kd per degree of
                 freedom) uses ``M`` with body Jacobians. Further task-space laws on body origins:
                 ``"pd_moving_reference"`` (body; optional force_min, force_max; inputs ref_xpos,
                 ref_xquat, ref_vel of the reference frame and target_xpos, target_xquat, target_vel,
                 kp, kd, enabled relative to it), ``"pd_multi_endpoint"`` (bodies; optional weight,
                 force_min, force_max; inputs per body as pose_implicit_pd), ``"pd_target_fusion"``
                 (body, sources; optional force_min, force_max; inputs per source target_xpos,
                 target_vel, confidence, kp, kd, enabled) and ``"pd_path_follow"`` (body, points;
                 optional force_min, force_max; inputs path, kp, kd, enabled; state segment, arc).
                 ``"pd_rank_adaptation"`` (bodies, cutoff, damping_start, extra_damping; optional
                 force_min, force_max; inputs target_xpos, target_vel per task coordinate, kp, kd per
                 environment) uses ``M`` with body Jacobians and drops task directions whose response is
                 below cutoff. ``"pd_relative_frame"`` (body, reference; optional force_min, force_max;
                 inputs target_xpos, target_xquat, target_vel, kp, kd, enabled relative to the reference
                 body) and ``"pd_target_region"`` (body; optional force_min, force_max; inputs center,
                 rotation, semiaxes of an ellipsoid, kp, kd per environment; force only outside it) use
                 ``mass_response``. Joint-space laws: ``"pd_replan"`` (optional force_min, force_max;
                 inputs goal_qpos, goal_qvel, goal_qacc, duration, kp, kd, enabled; state the committed
                 quintic reference), ``"pd_stopping_envelope"`` (lower, upper, brake_lower, brake_upper;
                 optional velocity_min, velocity_max, force_min, force_max, no_response; inputs as
                 implicit_pd_coupled) and ``"pd_sync_graph"`` (edges, ratio; optional force_min,
                 force_max, torque_limit; inputs target_phase, target_velocity, kp, kd, enabled per edge).
                 Ball-joint laws, per ball joint: ``"pd_rotation_curve"`` (optional force_min, force_max;
                 inputs start_time, end_time, start_qpos, end_qpos, start_qvel, end_qvel, kp, kd,
                 enabled; sampled at the simulation time) and ``"pd_rotation_slew"`` (velocity_max,
                 acceleration_max; optional force_min, force_max; inputs command, kp, kd, enabled; state
                 previous_qpos, previous_qvel).
                 Further laws: ``"pd_target_shaping"`` (velocity_min, velocity_max, acceleration_min,
                 acceleration_max; optional force_min, force_max; inputs command, kp, kd, enabled per
                 actuator; state previous_length, previous_velocity) shapes actuator length references
                 and replaces the force of the enabled actuators; ``"pd_task_priority"`` (bodies,
                 priority; optional force_min, force_max, weight; inputs target_xpos, target_vel, kp, kd,
                 enabled per task coordinate) and ``"pd_task_subspace"`` (body; optional force_min,
                 force_max; inputs target_xpos, target_xquat, target_vel, task_xquat, active, kp, kd) use
                 ``mass_response`` with body Jacobians; joint-space ``"pd_trajectory_clock"`` (key_time,
                 key_qpos, key_qvel, kp, kd; optional slew, force_min, force_max, enabled; inputs speed,
                 pause per environment; state the playback clock), ``"pd_voltage_envelope"`` (resistance,
                 inductance, torque_constant, voltage_limit, current_limit; optional rounds; inputs as
                 implicit_pd; state the winding current) and ``"pd_constraint_projection"`` (inputs as
                 implicit_pd; uses ``mass_response`` and the active equality rows of ``efc_J``; the
                 constraint solver still enforces them).
    inserts      a tuple of in-step operators of the drive chain, each ``ops.Use(name, **constants)``,
                 for example ``inserts=(ops.Use("drive_slew", rise=..., fall=..., lower=..., upper=...),)``;
                 one insert given alone is taken as a 1-tuple. They run in
                 the order given within their stage (devices cpu and simulator). Every insert except
                 ``"action_interpolation"`` has required constants, so a bare name raises ``ValueError``:
                 ``"drive_slew"`` (rise, fall, lower, upper) conditions ctrl before the law;
                 ``"drive_thermal"`` (lower, upper, ambient, capacity, conductance, loss_coeff, onset,
                 cutoff; optional enabled), ``"drive_power"`` (group_slots, drive_budget, regen_budget),
                 ``"drive_power_efficiency"`` (drive_efficiency, regen_efficiency),
                 ``"drive_torque_ripple"`` (pole_pairs, initial_phase, orders, cogging_amplitude,
                 cogging_phase, current_amplitude, current_phase) and ``"drive_end_cushion"`` (onset,
                 stiffness, cubic, compression, rebound), ``"actuator_antagonistic"`` (pair,
                 rest_length, kp, kd; optional preload, force_max; input differential),
                 ``"actuator_bus_network"`` (nnode, source_node, source_voltage, line_nodes,
                 line_resistance, actuator_node, actuator_resistance, current_limit, torque_constant;
                 optional actuators, iterations, line_enabled), ``"actuator_parallel_elastic"``
                 (stiffness; optional rest_length, preload, force_min, force_max, enabled),
                 ``"drive_loss_dispatch"`` (actuator, torque_knots, loss_knots, drive_efficiency,
                 regen_efficiency, lower, upper; optional enabled), ``"drive_power_priority"``
                 (group_slots, drive_budget, minimum_power, priority; optional weight, power_limit,
                 drive_efficiency, enabled), ``"shared_current_limit"`` (lower, upper, torque_constant,
                 group_slots, budget; optional weight, enabled), ``"drive_presliding"`` (stiffness,
                 static_friction, dynamic_friction, stribeck_velocity, viscous; optional enabled) and
                 ``"drive_backlash"`` (gap, stiffness, damping, forcerange; inputs input_pos, input_vel),
                 ``"drive_notch_response"`` (gear, rotor_inertia, stiffness, damping, motor_range,
                 center_hz, bandwidth_hz; optional enabled) and ``"dual_encoder_elastic"`` (zero, gain,
                 gear, rotor_inertia, stiffness, damping, motor_range; inputs angle, stamp, fresh,
                 target_load) change the actuator force after the law. DC winding members take the law
                 force as the terminal voltage and replace it with the winding torque:
                 ``"motor_current"`` (resistance, inductance, torque_constant, voltage_limit,
                 current_limit), ``"motor_power_off"`` (resistance, inductance, torque_constant,
                 bus_voltage, terminal_mode; input off), ``"motor_switch_cycle"`` (resistance, inductance,
                 torque_constant, period, duty), ``"actuator_flux_feedback"`` (resistance, inductance,
                 voltage_limit, current_limit, nominal_flux, flux_range, reference_temperature,
                 temperature_coeff, demag_onset, demag_coeff; input temperature),
                 ``"drive_current_slew"`` (resistance, inductance, torque_constant, voltage_limit,
                 current_limit, rise, fall; optional enabled), ``"drive_mutual_inductance"`` (windings,
                 resistance, inductance, emf_constant, torque_constant; optional current_limit, enabled)
                 and ``"drive_flux_curve"`` (resistance, current_table, flux_table, emf_constant,
                 torque_constant); ``"actuator_current_loop"`` (resistance, inductance, torque_constant,
                 voltage_limit, current_limit, bus_voltage, kp, ki, backcalc; optional enabled) takes
                 the law force over torque_constant as the target current, and so do
                 ``"current_feedback_range"`` (thresholds, zero, gain, max_code, kp, ki, voltage_limit,
                 resistance, inductance, torque_constant), ``"current_gain_schedule"`` (speed_grid,
                 temperature_grid, kp_table, ki_table, resistance, inductance, torque_constant,
                 voltage_limit; optional enabled; input temperature) and ``"drive_overload_budget"``
                 (rated_current, peak_current, capacity, recovery, torque_constant; optional enabled).
                 ``"drive_speed_loop"`` (period, kp, ki, backcalc, integral_limit, speed_limit,
                 resistance, inductance, torque_constant, voltage_limit, current_limit; optional enabled)
                 takes the law force as the target speed. Further DC winding members take the law force
                 as the terminal voltage: ``"drive_parameter_drift"`` (baseline, bounds, tau, sigma,
                 inductance, voltage_limit, current_limit; optional mixing, frozen; input innovation),
                 ``"actuator_winding_heat"`` (windings, resistance, inductance, emf_constant,
                 torque_constant, current_limit, reference_temperature, temperature_coeff, capacity,
                 ambient, conductance, coupling, onset, cutoff; optional enabled),
                 ``"drive_electrothermal"`` (group, resistance, inductance, torque_constant, current_limit,
                 ambient, capacity, conductance, onset, cutoff, source_voltage, bus_resistance; optional
                 enabled) and ``"winding_implicit_thermal"`` (resistance, reference_temperature,
                 temperature_coefficient, inductance, torque_constant, ambient, capacity, conductance).
                 Limits and supplies: ``"drive_thermal_cycles"`` (damage_curve, current_curve,
                 current_limit, torque_constant; optional enabled; input temperature) and
                 ``"drive_shared_cooling"`` (group, torque_constant, resistance, winding_capacity,
                 contact_resistance, sink_capacity, conductance, ambient, force_limit, winding_onset,
                 winding_cutoff, sink_onset, sink_cutoff) clip the force to a derated limit;
                 ``"friction_brake_drive"`` (shaft_id, inertia, max_torque, ambient, capacity, conductance,
                 onset, cutoff; optional enabled) turns the law force of brake actuators into brake
                 torque; ``"drive_dc_bus"`` (group_slots, capacity, open_voltage, resistance,
                 drive_budget, regen_budget; optional drive_efficiency, regen_efficiency, enabled),
                 ``"drive_dc_link"`` (group_id, capacitance, voltage_limit, torque_constant; optional
                 connected; input supply_current), ``"drive_source_polarization"`` (group_slots,
                 open_voltage, resistance, polarization_resistance, time_constant, voltage_min,
                 voltage_max, discharge_limit, charge_limit), ``"drive_energy_store"`` (group_slots,
                 capacity, charge_limit, discharge_limit; optional charge_efficiency,
                 discharge_efficiency, bypass) and ``"drive_power_window"`` (group_slots, capacity,
                 window, energy_limit; optional regen_budget, enabled) ration the force of the
                 actuators they list by supply, storage or windowed energy, and so do
                 ``"power_group_batch"`` (group_id, actuator_group, initial_energy, capacity,
                 open_voltage, resistance, drive_budget, regen_budget; optional drive_efficiency,
                 regen_efficiency, enabled) and ``"regen_diversion"`` (group_slots, capacity,
                 charge_limit, dump_limit, ambient, heat_capacity, conductance, onset, cutoff).
                 ``"drive_brake_blend"`` (shaft_id, inertia, speed, brake, friction_limit, capacity,
                 charge_limit; optional cutoff, efficiency, enabled) blends regenerative and friction
                 braking of law forces that oppose their shaft's speed; ``"drive_branch_fallback"``
                 (branches, positive_capacity, negative_capacity, weight; optional actuators,
                 recovery_step; input failed) shares the law force among parallel branches;
                 ``"drive_joint_limits"`` (rise, fall, group_slots, drive_budget, regen_budget) projects
                 it onto slew limits and group power budgets; ``"drive_smooth_allocation"`` (lower,
                 upper, rise, fall; optional derate, available, weight, change_weight, tracking_weight,
                 rounds) reallocates the law's joint loads with rate limits. ``"reversible_drive_energy"``
                 (inertia, gear, drive_efficiency, backdrive_efficiency; optional recovery_limit; input
                 external_torque) and ``"drive_common_shaft"`` (shaft_id, gear, rotor_inertia,
                 load_inertia; optional rotor_damping, load_damping, enabled, fixed; input load_torque)
                 drive rotors of their own with the law force and keep it unchanged.
                 Drivetrains between motor and load replace the law force with the force they transmit:
                 ``"series_elastic_drive"`` (gear, rotor_inertia, stiffness, damping, motor_range) and
                 ``"overrunning_drive"`` (gear, rotor_inertia, direction, torque_limit; optional enabled)
                 take it as the motor torque on a rotor; ``"drive_torsion_chain"`` (inertia, stiffness,
                 damping; optional connected) as the torque on the first node of a torsion chain whose last
                 node is the load; ``"drive_clutch_sync"`` (rotor_inertia, torque_limit, rise, fall) as the
                 command of a clutch between a flywheel rotor and the load; ``"drive_reversal"`` (gap,
                 stiffness, static_friction, dynamic_friction, stribeck_velocity, viscous; input input_vel)
                 as the command through backlash and presliding friction; ``"variable_ratio_drive"`` (rise,
                 fall, lower, upper, speed, drive, brake, drive_efficiency, regen_efficiency; input target)
                 as the motor command of a variable ratio; ``"pneumatic_drive"`` (dead_volume, piston_area,
                 inlet_area, exhaust_area, supply_pressure, supply_temperature, exhaust_pressure,
                 back_pressure; optional ambient, conductance) as the valve command of a cylinder.
                 ``"drive_visco_link"`` (stiffness, branch_stiffness, relaxation_time; optional enabled;
                 inputs drive_position, drive_velocity) links a drive side to the actuator.
                 ``"action_interpolation"`` (optional mode; inputs start, end),
                 ``"action_slew_profile"`` (max_rate, max_accel), ``"control_clock"`` (period; inputs
                 paused, terminated), ``"control_packet_state"`` (timeout, safe_ctrl; inputs seq,
                 arrival, dropped), ``"drive_inverse_map"`` (speed, command, torque; optional valid,
                 rise, fall) and ``"drive_path_timing"`` (velocity_min, velocity_max, force_min,
                 force_max, dofs, actuators; optional command, enabled; inputs path_qpos, tangent,
                 curvature, endpoint) condition ctrl before the law, like ``"drive_slew"``.
                 Work with ``drive=None`` or a drive law. With ``drive=None`` and with every drive law the
                 force a force-stage insert returns goes through the transmission again (with the cam or
                 the slider-crank for those laws), so the model's tendon and joint force limits and
                 gravity compensation hold for it, except the shaft or crank torque of
                 ``cam_profile_drive`` and ``drive_slider_crank``, which is added after the joint force
                 limits. Every drive law's own force goes through the actuators' ``forcerange``, the tendon
                 and joint force limits and gravity compensation, as ordinary actuation's does, with the
                 same exception (the slider-crank also clips the slider force to its own ``forcerange``
                 constant).
    initial      initial arrays of drive-chain state by field name (``<operator>_<field>``); a field
                 not given starts at zero. ``Solver.reset`` restores them.
    chambers     a ``Chambers``: the listed unit motors become dual-chamber fluid drives of the general
                 drive (``dual_chamber_drive``), two activation slots each for the A and B pressures. It
                 selects the general drive: ``drive`` is ``None`` or ``"general"``; not with ``channels``,
                 ``implicit_pd``, ``inserts`` or ``initial`` (every device).
    terms        operators that run on every step (before or after it) or after a reset: names or
                 ``ops.Use(name, **constants)`` of the ``before``, ``after`` and ``reset`` rows of
                 ``OPERATORS``. ``ops.Use("drive_wakeup", transmission=T)`` (optional enabled), before each
                 step: a changed ``ctrl`` wakes the sleeping islands its drive acts on in the solver topic's
                 sleep advance (attach ``solver.Options(sleep=...)`` too; ``T`` is (nu, nbody) over its
                 sleep bodies); state ``drive_wakeup_reference`` and ``drive_wakeup_primed``. The other
                 per-step operators run inside the step through ``drive``, ``inserts`` and ``pd_law``.

    Tools need no field: ``sim.tool(name, **kw)`` with ``action_repeat_reduce``, ``action_routing``,
    ``actuation_shard_layout``, ``drive_joint_init``, ``drive_preload_balance``,
    ``general_actuator_restart``, ``implicit_pd_restart`` (with ``implicit_pd``), ``parameter_drift``,
    ``pd_shard_layout``, ``scene_drive_thermal``, ``view_action_chunks`` and ``view_control_ownership``
    (see the module docstring). Any other operator outside the step is called by name through ``ns.ops``.
    """

    drive: object = None
    channels: tuple = ()
    implicit_pd: ImplicitPD | None = None
    pd_law: object = None
    inserts: tuple = ()
    initial: Mapping = field(default_factory=dict)
    terms: tuple = ()
    chambers: Chambers | None = None

    topic = "actuation"

    def _law(self):
        if isinstance(self.drive, ops.Use) or self.drive in _LAWS:
            return _member(_LAWS, "drive", self.drive)
        return None

    def _inserts(self):
        return tuple(_member(_INSERTS, "inserts", item) for item in self.inserts)

    def _pd_law(self):
        return None if self.pd_law is None else _member(_PD_LAWS, "pd_law", self.pd_law)

    def __post_init__(self):
        if isinstance(self.inserts, (str, ops.Use)):    # one insert given alone: the same as a 1-tuple
            object.__setattr__(self, "inserts", (self.inserts,))
        if not isinstance(self.drive, ops.Use) and self.drive not in _DRIVES:
            raise OptionsError(f"actuation Options.drive: drive {self.drive!r}; expected one of "
                               f"{', '.join(repr(value) for value in _DRIVES)}")
        if self.implicit_pd is not None and not isinstance(self.implicit_pd, ImplicitPD):
            raise InvalidTypeError("actuation Options.implicit_pd: implicit_pd is an ImplicitPD, not "
                                   f"{type(self.implicit_pd).__name__}")
        selected = [name for name in ("drive", "channels", "implicit_pd") if getattr(self, name)]
        if len(selected) > 1:
            raise OptionsError(f"actuation Options.drive: one drive per step; got {', '.join(selected)}")
        if self._pd_law() is not None and self.implicit_pd is None:
            raise OptionsError("actuation Options.pd_law: pd_law replaces the implicit PD step; give implicit_pd too")
        law = self._law()
        inserts = self._inserts()
        names = [name for name, _, _ in inserts]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise OptionsError(f"actuation Options.inserts: inserts name an operator twice: {', '.join(repeated)}")
        if inserts and law is None and selected:
            raise OptionsError(f"actuation Options.inserts: inserts run with the drive chain; not with {selected[0]}"
                               + (f"={self.drive!r}" if selected[0] == "drive" else ""))
        if self.initial and law is None and not inserts:
            raise OptionsError("actuation Options.initial: initial is the state of the drive chain; "
                               "select a drive law or inserts")
        if self.chambers is not None:
            if not isinstance(self.chambers, Chambers):
                raise InvalidTypeError("actuation Options.chambers: chambers is a Chambers, not "
                                       f"{type(self.chambers).__name__}")
            if self.drive not in (None, "general") or self.channels or self.implicit_pd is not None:
                given = next(name for name in ("drive", "channels", "implicit_pd") if getattr(self, name))
                raise OptionsError(f"actuation Options.chambers: chambers belong to the general drive; not with {given}"
                                   + (f"={self.drive!r}" if given == "drive" else ""))
            if inserts or self.initial:
                raise OptionsError("actuation Options.chambers: chambers belong to the general drive; inserts and "
                                   "initial "
                                   "belong to the drive chain")
            wire_chambers.check(self.chambers)

    def attach(self, sim):
        """Build the actuation part of ``sim``; ``Sim.attach`` calls this.

        Parameters
        ----------
        sim : Sim
            The simulation being attached.

        Returns
        -------
        Attachment
            The actuation :class:`Solver` handle with the step extension of the chosen ``drive``,
            ``channels`` or ``implicit_pd`` (and of the drive wakeup term), its initial arrays and the
            model edit it needs.

        Raises
        ------
        NotImplementedError
            A drive law, insert chain or ``pd_law`` on device ``"trainium"`` that runs on the host only
            (devices ``"cpu"`` and ``"simulator"``). ``chambers`` and ``pd_law="implicit_pd_ball"`` (a law
            with a device build) run on every device.
        TypeError
            ``implicit_pd.initial`` also gives ``mass_response``.
        ValueError
            Only some of ``pd_speed``, ``pd_drive`` and ``pd_brake`` are given, or they are given with
            a ``pd_law``.
        """
        part = self._attach(sim)
        if not wire_drive_wakeup.selected(self.terms):
            return part
        return replace(part, extensions=(*part.extensions, wire_drive_wakeup.carried()))

    def _attach(self, sim):
        solver = Solver(sim, self)
        law = self._law()
        inserts = self._inserts()
        if law is not None or inserts:
            if sim._device == "trn":
                names = ", ".join(name for name, _, _ in ((law,) if law else ()) + inserts)
                raise NotImplementedError(f"actuation: {names} run on the host (devices cpu and simulator); "
                                          "the trainium step program does not include them")
            return Attachment(solver, extensions=(wire_chain.extension(sim._model, law, inserts, nenv=sim.nenv,
                                                                         dtype=sim.dtype, device=sim._device),),
                              initial=dict(self.initial))
        if self.chambers is not None:
            # on trainium, finish places the widened act and act_dot of the resident batch again
            return Attachment(solver, extensions=(step_general_drive.EXTENSION,),
                              prepare=wire_chambers.prepare(self.chambers), finish=wire_chambers.finish)
        if self.drive == _PACK:
            return Attachment(solver, extensions=(wire_resident_act_derivative_pack.EXTENSION,))
        if self.drive is not None:
            return Attachment(solver, extensions=(step_general_drive.EXTENSION,))
        if self.channels:
            return Attachment(solver, prepare=_explicit(tuple(self.channels)), finish=_bind)
        if self.implicit_pd is not None:
            pd = self.implicit_pd
            if "mass_response" in pd.initial:
                raise InvalidTypeError("actuation Options.implicit_pd: mass_response is given twice; "
                                       "pass it as ImplicitPD.mass_response only")
            prepare = _pd_tables(pd)
            pd_law = self._pd_law()
            if pd_law is not None:
                if prepare is not None:
                    raise OptionsError("actuation Options.implicit_pd: pd_speed, pd_drive and pd_brake belong to the "
                                       f"implicit PD step; pd_law {pd_law[0]!r} does not use them")
                if sim._device == "trn" and not wire_pd_law.has_device_build(pd_law[1]):
                    raise NotImplementedError(f"actuation Options.pd_law: pd_law {pd_law[0]} runs on the host "
                                              "(devices cpu "
                                              "and simulator); the trainium step program does not include it")
                return Attachment(solver, extensions=(wire_pd_law.extension(sim._model, pd_law, sim._device,
                                                                                   nenv=sim.nenv, dtype=sim.dtype),),
                                  initial={"mass_response": pd.mass_response, **pd.initial})
            model = sim._model if prepare is None else prepare(sim._model)
            return Attachment(solver, extensions=(step_implicit_pd.extension(model),),
                              initial={"mass_response": pd.mass_response, **pd.initial}, prepare=prepare)
        return Attachment(solver)


class Solver(attach.Solver):
    """Handle of the attached actuation: declared drive state by name, PD and drive-chain inputs, resets.

    ``Options.attach`` builds the handle; reach it with ``sim.solver('actuation')``.

    Parameters
    ----------
    sim : Sim
        The simulation the topic is attached to.
    options : Options
        The actuation options that were attached.
    """

    topic = "actuation"
    OPERATORS = OPERATORS
    OPTION_GLUE = _OPTION_GLUE

    @property
    def fields(self):
        """``{name: (shape, dtype)}`` of the state the attached actuation steps declare."""
        model = self._sim._model
        dtypes = {"real": np.dtype(self._sim._data.dtype), "bool": np.dtype(np.bool_), "int": np.dtype(np.int32),
                  "uint32": np.dtype(np.uint32), "uint64": np.dtype(np.uint64)}
        return MappingProxyType({spec.name: (layout.field_shapes(spec, model)[0], dtypes[spec.kind])
                                 for item in plan.declarations(model)
                                 if isinstance(item, plan.StepExtension) and item.binding.segment in _SEGMENTS
                                 for spec in item.state})

    def read(self, *fields, env_ids=None):
        """Return a copy of declared actuation state.

        Parameters
        ----------
        *fields : str
            Field names out of ``self.fields``; none reads them all.
        env_ids : sequence of int, optional
            Environments to read; None (default) reads all.

        Returns
        -------
        dict of str to ndarray
            Each field, environment axis first.

        Raises
        ------
        ValueError
            A name is not a declared field.
        """
        declared = self.fields
        names = tuple(dict.fromkeys(fields)) or tuple(declared)
        unknown = sorted(set(names) - set(declared))
        if unknown:
            raise ValueError(f"actuation solver: no declared field: {', '.join(unknown)}")
        state = step_extension.read_state(self._sim)
        ids = self._sim._env_ids(env_ids)
        return {name: state[name][ids] for name in names}

    def write(self, env_ids=None, *, persist=False, **fields):
        """Write inputs of the drive chain, the ``pd_law`` or the implicit PD step for the following steps.

        Committed history is kept. Use ``Sim.write`` for ``ctrl`` and ``qfrc_applied``.

        By default the written values last until the next ``Sim.reset`` of those environments, which
        restores the inputs given when the Options were attached. Every reset counts, including the
        resets and autoresets of ``GymBatch`` and ``GymStep``. With ``persist=True`` the written values
        also become the reset values of those environments, so per-environment gains (``pd_kp``,
        ``pd_kd``) survive later resets.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to write; None (default) writes all.
        persist : bool, optional
            Also make the written values the reset values of the written environments (default False).
        **fields : ndarray
            New input values by field name, each of shape ``(len(env_ids), ...)`` (``(nenv, ...)``
            without ``env_ids``) and the field's dtype.

        Raises
        ------
        ValueError
            No drive chain, PD law or implicit PD step is attached, a name is not one of its inputs, or
            an array has the wrong shape or dtype.
        """
        if wire_chain.declared(self._sim._model) is not None:
            wire_chain.set_inputs(self._sim, env_ids, **fields)
        elif wire_pd_law.declared(self._sim._model) is not None:
            wire_pd_law.set_inputs(self._sim, env_ids, **fields)
        else:
            step_implicit_pd.set_inputs(self._sim, env_ids, **fields)
        if persist:
            # The inputs are declared step extension state, so each one has a reset value per row.
            ids = self._sim._env_ids(env_ids)
            for name, value in fields.items():
                self._sim._set_initial(name, ids, value)

    def reset(self, env_ids=None):
        """Restore environments to their initial state, declared actuation state included.

        Every attached drive is restored: a drive chain, ``drive="general"`` (with ``chambers``),
        ``"resident_act_derivative_pack"``, ``implicit_pd`` with or without a ``pd_law``, and the terms.
        The inputs come back as given at attach time (or by the last ``write(..., persist=True)``).
        With ``channels`` this also clears the delay lines of the selected environments.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to reset; None (default) resets all.

        Raises
        ------
        ValueError
            ``Options()`` selected nothing (no drive, channels, implicit PD, inserts, terms or chambers);
            use ``sim.reset`` then.
        """
        options = self.options
        if options.channels:
            step_explicit_actuator.reset(self._sim, env_ids)
            return
        model = self._sim._model
        if (wire_chain.declared(model) is not None or wire_pd_law.declared(model) is not None
                or options.drive is not None or options.implicit_pd is not None or options.pd_law is not None
                or options.chambers is not None or options.inserts or options.terms):
            step_extension.reset(self._sim, env_ids)
            return
        raise ValueError('actuation: Options() selected no drive, channels, implicit PD, inserts, terms or '
                         'chambers, so there is no actuation state to restore; call sim.reset(env_ids)')
