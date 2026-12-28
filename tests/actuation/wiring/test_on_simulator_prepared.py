"""The drive-chain members whose operator's kernel is a ``prepared`` unit (``bind``, ``build``, ``Kernel.simulate``):
the laws actuator_second_order and drive_fractional_delay, the ctrl-stage drive_inverse_map and the force-stage
drive_electrothermal, drive_joint_limits, drive_overload_budget, drive_power_efficiency, drive_power_priority,
drive_thermal, dual_encoder_elastic, overrunning_drive and regen_diversion. On a simulator Sim each step runs the
operator's kernel through ``chain.run`` and never its NumPy reference, and every Sim field and actuation solver field
matches the cpu run within the bound of ``tests/actuation/wiring/device_routing.py``.
"""

import pytest

from tests.actuation.wiring import device_routing

CASES = {
    'actuator_second_order': 'tests.actuation.wiring.test_actuator_second_order::'
                             'test_actuator_second_order_replaces_actuation',
    'drive_electrothermal': 'tests.actuation.wiring.test_drive_electrothermal::'
                            'test_drive_electrothermal_derates_windings_on_shared_buses_in_step',
    'drive_fractional_delay': 'tests.actuation.wiring.test_drive_fractional_delay::'
                              'test_drive_fractional_delay_replaces_actuation',
    'drive_inverse_map': 'tests.actuation.wiring.test_drive_inverse_map::test_drive_inverse_map_picks_ctrl_in_step',
    'drive_joint_limits': 'tests.actuation.wiring.test_drive_joint_limits::'
                          'test_drive_joint_limits_projects_force_requests_in_step',
    'drive_overload_budget': 'tests.actuation.wiring.test_drive_overload_budget::'
                             'test_drive_overload_budget_limits_current_above_rating_in_step',
    'drive_power_efficiency': 'tests.actuation.wiring.test_drive_power_efficiency::test_drive_power_efficiency_in_step',
    'drive_power_priority': 'tests.actuation.wiring.test_drive_power_priority::'
                            'test_drive_power_priority_allocates_group_power_in_step',
    'drive_thermal': 'tests.actuation.wiring.test_drive_thermal::test_drive_thermal_derates_force_in_step',
    'dual_encoder_elastic': 'tests.actuation.wiring.test_dual_encoder_elastic::'
                            'test_dual_encoder_elastic_feeds_back_load_in_step',
    'overrunning_drive': 'tests.actuation.wiring.test_overrunning_drive::'
                         'test_overrunning_drive_couples_rotor_one_way_in_step',
    'regen_diversion': 'tests.actuation.wiring.test_regen_diversion::test_regen_diversion_routes_braking_power_in_step',
}


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(CASES))
def test_runs_its_kernel_on_the_simulator(name):
    device_routing.check(name, CASES[name])
