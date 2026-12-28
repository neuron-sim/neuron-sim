"""The drive chain's own operators on a simulator Sim: the ctrl-stage inserts, the drive laws and the force-stage
inserts of ``Options(drive=...)`` / ``Options(inserts=...)`` (action_delay_batch to winding_implicit_thermal below),
with the standard ``actuation`` segment the laws and inserts call themselves. On a Sim on the simulator each runs its
own kernel in the step and never its NumPy reference, and the step matches the cpu step
(tests/actuation/wiring/device_routing.py). The members that run the standard ``actuation`` operator themselves
(``ACTUATION``) run its segment kernel there as well, never its NumPy ``run``."""

from unittest import mock

import pytest

from neuron_sim import ops

from tests.actuation.wiring import device_routing

CASES = {
    'action_delay_batch': 'test_action_delay_batch::test_action_delay_batch_delays_ctrl_in_step',
    'action_interpolation': 'test_action_interpolation::test_action_interpolation_ramps_ctrl_in_step',
    'actuator_antagonistic': 'test_actuator_antagonistic::test_actuator_antagonistic_solves_pair_tension_in_step',
    'actuator_current_loop': 'test_actuator_current_loop::test_actuator_current_loop_tracks_law_current_in_step',
    'actuator_flux_feedback':
        'test_actuator_flux_feedback::test_actuator_flux_feedback_derates_flux_with_temperature_in_step',
    'actuator_multirate_activation':
        'test_actuator_multirate_activation::test_actuator_multirate_activation_samples_ctrl_across_steps',
    'actuator_parallel_elastic':
        'test_actuator_parallel_elastic::test_actuator_parallel_elastic_adds_spring_force_in_step',
    'actuator_winding_heat':
        'test_actuator_winding_heat::test_actuator_winding_heat_couples_winding_current_and_heat_in_step',
    'cam_profile_drive': 'test_cam_profile_drive::test_cam_profile_drive_replaces_transmission',
    'control_clock': 'test_control_clock::test_control_clock_holds_ctrl_in_step',
    'control_packet_state': 'test_control_packet_state::test_control_packet_state_selects_ctrl_in_step',
    'current_feedback_range':
        'test_current_feedback_range::test_current_feedback_range_samples_and_drives_windings_in_step',
    'current_gain_schedule': 'test_current_gain_schedule::test_current_gain_schedule_controls_winding_current_in_step',
    'drive_brake_blend': 'test_drive_brake_blend::test_drive_brake_blend_brakes_shared_shafts_in_step',
    'drive_branch_fallback': 'test_drive_branch_fallback::test_drive_branch_fallback_shares_torque_among_branches_in_step',
    'drive_calibration_map': 'test_drive_calibration_map::test_drive_calibration_map_replaces_force_law',
    'drive_clutch_sync': 'test_drive_clutch_sync::test_drive_clutch_sync_couples_flywheel_to_load_in_step',
    'drive_common_shaft': 'test_drive_common_shaft::test_drive_common_shaft_advances_shared_shafts_in_step',
    'drive_dc_bus': 'test_drive_dc_bus::test_drive_dc_bus_rations_supply_power_in_step',
    'drive_dc_link': 'test_drive_dc_link::test_drive_dc_link_shares_link_charge_in_step',
    'drive_end_cushion': 'test_drive_end_cushion::test_drive_end_cushion_in_step',
    'drive_flux_curve': 'test_drive_flux_curve::test_drive_flux_curve_advances_saturating_flux_in_step',
    'drive_irregular_clock': 'test_drive_irregular_clock::test_drive_irregular_clock_holds_events_in_step',
    'drive_lag': 'test_drive_lag::test_drive_lag_replaces_actuation',
    'drive_power_window': 'test_drive_power_window::test_drive_power_window_limits_window_energy_in_step',
    'drive_presliding': 'test_drive_presliding::test_drive_presliding_subtracts_friction_in_step',
    'drive_relay': 'test_drive_relay::test_drive_relay_replaces_actuation',
    'drive_slider_crank': 'test_drive_slider_crank::test_drive_slider_crank_replaces_transmission',
    'drive_torque_ripple': 'test_drive_torque_ripple::test_drive_torque_ripple_in_step',
    'drive_torsion_chain': 'test_drive_torsion_chain::test_drive_torsion_chain_transmits_last_segment_torque_in_step',
    'drive_visco_link': 'test_drive_visco_link::test_drive_visco_link_transmits_maxwell_force_in_step',
    'motor_current': 'test_motor_current::test_motor_current_drives_winding_from_law_voltage_in_step',
    'pneumatic_drive': 'test_pneumatic_drive::test_pneumatic_drive_gives_piston_force_in_step',
    'power_group_batch': 'test_power_group_batch::test_power_group_batch_settles_supply_groups_in_step',
    'reversible_drive_energy': 'test_reversible_drive_energy::test_reversible_drive_energy_advances_rotors_in_step',
    'series_elastic_drive': 'test_series_elastic_drive::test_series_elastic_drive_transmits_spring_force_in_step',
    'variable_ratio_drive': 'test_variable_ratio_drive::test_variable_ratio_drive_limits_motor_through_ratio_in_step',
    'winding_implicit_thermal':
        'test_winding_implicit_thermal::test_winding_implicit_thermal_solves_current_and_temperature_in_step',
}


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(CASES))
def test_runs_its_kernel_on_the_simulator(name):
    device_routing.check(name, f'tests.actuation.wiring.{CASES[name]}')


ACTUATION = ('action_delay_batch', 'cam_profile_drive', 'drive_calibration_map', 'drive_irregular_clock',
             'drive_slider_crank')


@pytest.mark.simulator
@pytest.mark.parametrize('name', ACTUATION)
def test_its_actuation_call_runs_the_segment_kernel(name):
    reference = ops.locate('actuation', 'reference')
    calls = {}
    for device in ('reference', 'sim'):
        with mock.patch.object(reference, 'run', wraps=reference.run) as run:
            recorder = device_routing.replay(name, f'tests.actuation.wiring.{CASES[name]}', device)
        calls[device] = run.call_count
        assert recorder.records, (name, device)
    assert calls['reference'] > 0 and calls['sim'] == 0, calls
    assert 'actuation' in recorder.launches


# A force-stage insert after a law sends the new force through the law's own transmit, which runs the law's operator
# again (the cam and slider-crank geometry with the loaded force): on the simulator its kernel, as in apply.
TRANSMIT = {
    'cam_profile_drive': 'test_chain::test_force_insert_goes_through_the_cam',
    'drive_slider_crank': 'test_chain::test_force_insert_goes_through_the_slider_crank',
}


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(TRANSMIT))
def test_its_transmit_runs_its_kernel_on_the_simulator(name):
    device_routing.check(name, f'tests.actuation.wiring.{TRANSMIT[name]}')
