"""The PD laws (``Options(pd_law=...)``) on a simulator Sim run their operators' kernels, never the NumPy references.

Each law below is an ``entry`` operator whose ``apply`` takes the Sim's device and calls ``ops.run(name, ...,
device=device)``, so on the simulator the step launches the law's own kernel between the simulator's kernels.
``tests/actuation/wiring/device_routing.py`` replays each law's cpu wiring test with every Sim on the simulator: the
law's ``reference.py`` is never entered during ``Sim.step``, a kernel of its segment launches, and every Sim field and
actuation solver field after each step matches the cpu run within the bound of the actuation step. ``pd_nullspace``
is in ``test_on_simulator_chain.py``.
"""

import pytest

from tests.actuation.wiring import device_routing

# operator: its cpu wiring test, or (test, keyword arguments of the test)
CASES = {
    'implicit_pd_coupled': 'tests.actuation.wiring.test_implicit_pd_coupled::test_implicit_pd_coupled_adds_clipped_joint_force_in_step',
    'implicit_pd_energy_budget': 'tests.actuation.wiring.test_implicit_pd_energy_budget::test_implicit_pd_energy_budget_rations_group_work_in_step',
    'implicit_pd_sample_hold': 'tests.actuation.wiring.test_implicit_pd_sample_hold::test_implicit_pd_sample_hold_drives_from_held_samples_in_step',
    'implicit_pd_soft_limits': 'tests.actuation.wiring.test_implicit_pd_soft_limits::test_implicit_pd_soft_limits_adds_drive_and_stop_force_in_step',
    'implicit_pd_transfer': 'tests.actuation.wiring.test_implicit_pd_transfer::test_implicit_pd_transfer_switches_drives_bumplessly_in_step',
    'pd_actuator_allocation': 'tests.actuation.wiring.test_pd_actuator_allocation::test_pd_actuator_allocation_replaces_available_actuator_forces_in_step',
    'pd_async_measurement': 'tests.actuation.wiring.test_pd_async_measurement::test_pd_async_measurement_fuses_packets_and_adds_force_in_step',
    'pd_bimanual': 'tests.actuation.wiring.test_pd_bimanual::test_pd_bimanual_adds_common_and_relative_task_force_in_step',
    # the contact case: active contact rows beside the equality row, which the law leaves out
    'pd_constraint_projection': ('tests.actuation.wiring.test_pd_constraint_projection::test_pd_constraint_projection_drives_free_directions_in_step',
                              {'contact': True}),
    'pd_coupled_antiwindup': 'tests.actuation.wiring.test_pd_coupled_antiwindup::test_pd_coupled_antiwindup_replaces_available_forces_and_carries_integral_in_step',
    'pd_elastic_force': 'tests.actuation.wiring.test_pd_elastic_force::test_pd_elastic_force_adds_spring_force_and_carries_rotors_in_step',
    'pd_encoder_unwrap': 'tests.actuation.wiring.test_pd_encoder_unwrap::test_pd_encoder_unwrap_drives_on_unwrapped_counts_in_step',
    'pd_energy_tank': 'tests.actuation.wiring.test_pd_energy_tank::test_pd_energy_tank_debits_and_recharges_tanks_in_step',
    'pd_gain_transition': 'tests.actuation.wiring.test_pd_gain_transition::test_pd_gain_transition_blends_changed_gains_in_step',
    'pd_hybrid_force': 'tests.actuation.wiring.test_pd_hybrid_force::test_pd_hybrid_force_tracks_and_prescribes_task_axes_in_step',
    'pd_inverse_feedforward': 'tests.actuation.wiring.test_pd_inverse_feedforward::test_pd_inverse_feedforward_adds_feedforward_and_feedback_in_step',
    'pd_measurement_delay': 'tests.actuation.wiring.test_pd_measurement_delay::test_pd_measurement_delay_records_and_drives_from_delayed_frame_in_step',
    'pd_modal_gain': 'tests.actuation.wiring.test_pd_modal_gain::test_pd_modal_gain_tunes_modes_and_adds_task_force_in_step',
    'pd_momentum_observer': 'tests.actuation.wiring.test_pd_momentum_observer::test_pd_momentum_observer_compensates_the_estimate_in_step',
    'pd_motion_envelope': 'tests.actuation.wiring.test_pd_motion_envelope::test_pd_motion_envelope_plans_targets_and_adds_force_in_step',
    'pd_moving_reference': 'tests.actuation.wiring.test_pd_moving_reference::test_pd_moving_reference_tracks_target_in_moving_frame_in_step',
    'pd_multi_endpoint': 'tests.actuation.wiring.test_pd_multi_endpoint::test_pd_multi_endpoint_drives_both_hands_in_step',
    'pd_observation_gap': 'tests.actuation.wiring.test_pd_observation_gap::test_pd_observation_gap_extrapolates_missing_readings_in_step',
    'pd_path_follow': 'tests.actuation.wiring.test_pd_path_follow::test_pd_path_follow_pulls_body_onto_path_in_step',
    'pd_payload': 'tests.actuation.wiring.test_pd_payload::test_pd_payload_accounts_for_the_selected_tool_in_step',
    'pd_periodic_track': 'tests.actuation.wiring.test_pd_periodic_track::test_pd_periodic_track_drives_on_lifted_phases_in_step',
    'pd_rank_adaptation': 'tests.actuation.wiring.test_pd_rank_adaptation::test_pd_rank_adaptation_adds_rank_adaptive_task_force_in_step',
    'pd_relative_frame': 'tests.actuation.wiring.test_pd_relative_frame::test_pd_relative_frame_tracks_pose_relative_to_other_body_in_step',
    'pd_replan': 'tests.actuation.wiring.test_pd_replan::test_pd_replan_starts_quintic_reference_at_measured_state_in_step',
    'pd_rotation_curve': 'tests.actuation.wiring.test_pd_rotation_curve::test_pd_rotation_curve_tracks_rotation_segment_at_simulation_time_in_step',
    'pd_rotation_slew': 'tests.actuation.wiring.test_pd_rotation_slew::test_pd_rotation_slew_advances_limited_reference_in_step',
    'pd_stopping_envelope': 'tests.actuation.wiring.test_pd_stopping_envelope::test_pd_stopping_envelope_shapes_targets_and_adds_force_in_step',
    'pd_sync_graph': 'tests.actuation.wiring.test_pd_sync_graph::test_pd_sync_graph_couples_joint_pairs_in_step',
    'pd_target_fusion': 'tests.actuation.wiring.test_pd_target_fusion::test_pd_target_fusion_drives_toward_fused_targets_in_step',
    'pd_target_region': 'tests.actuation.wiring.test_pd_target_region::test_pd_target_region_pushes_body_back_into_ellipsoid_in_step',
    'pd_target_shaping': 'tests.actuation.wiring.test_pd_target_shaping::test_pd_target_shaping_shapes_references_and_drives_in_step',
    'pd_task_priority': 'tests.actuation.wiring.test_pd_task_priority::test_pd_task_priority_adds_prioritized_task_force_in_step',
    'pd_task_subspace': 'tests.actuation.wiring.test_pd_task_subspace::test_pd_task_subspace_drives_selected_task_axes_in_step',
    'pd_trajectory_clock': 'tests.actuation.wiring.test_pd_trajectory_clock::test_pd_trajectory_clock_plays_keys_on_its_clock_in_step',
    'pd_voltage_envelope': 'tests.actuation.wiring.test_pd_voltage_envelope::test_pd_voltage_envelope_limits_force_by_winding_in_step',
    'pose_implicit_pd': 'tests.actuation.wiring.test_pose_implicit_pd::test_pose_implicit_pd_adds_task_force_in_step',
    'trajectory_implicit_pd': 'tests.actuation.wiring.test_trajectory_implicit_pd::test_trajectory_implicit_pd_tracks_keys_at_simulation_time_in_step',
}


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(CASES))
def test_runs_its_kernel_on_the_simulator(name):
    test, arguments = CASES[name] if isinstance(CASES[name], tuple) else (CASES[name], {})
    device_routing.check(name, test, **arguments)
