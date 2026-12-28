"""Port-only drive-chain members and the ``implicit_pd_antiwindup`` PD law on a simulator Sim run their kernels.

``drive_backlash``, ``drive_energy_store``, ``drive_mutual_inductance``, ``drive_parameter_drift``, ``drive_power``,
``drive_shared_cooling``, ``drive_source_polarization``, ``drive_thermal_cycles`` and ``motor_switch_cycle`` (force
inserts, ``Options(inserts=...)``) and ``implicit_pd_antiwindup`` (``Options(pd_law=...)``) have no array-level device
entry: their wiring builds the operator's kernel and launches it on the Sim's device (``ops.launch``). Each case replays
the operator's own cpu wiring test with every Sim on the simulator: the kernel launches, the NumPy reference is never
entered, and every Sim field and actuation solver field after each step matches the cpu run
(``tests/actuation/wiring/device_routing.py``).
"""

import pytest

from tests.actuation.wiring import device_routing

CASES = {
    'drive_backlash': 'tests.actuation.wiring.test_drive_backlash::test_drive_backlash_transmits_flank_force_in_step',
    'drive_energy_store':
        'tests.actuation.wiring.test_drive_energy_store::test_drive_energy_store_exchanges_reservoir_energy_in_step',
    'drive_mutual_inductance': 'tests.actuation.wiring.test_drive_mutual_inductance::'
                               'test_drive_mutual_inductance_couples_winding_currents_in_step',
    'drive_parameter_drift':
        'tests.actuation.wiring.test_drive_parameter_drift::test_drive_parameter_drift_drifts_motor_parameters_in_step',
    'drive_power': 'tests.actuation.wiring.test_drive_power::test_drive_power_limits_group_power_in_step',
    'drive_shared_cooling':
        'tests.actuation.wiring.test_drive_shared_cooling::test_drive_shared_cooling_derates_force_limit_in_step',
    'drive_source_polarization': 'tests.actuation.wiring.test_drive_source_polarization::'
                                 'test_drive_source_polarization_curtails_drive_power_in_step',
    'drive_thermal_cycles':
        'tests.actuation.wiring.test_drive_thermal_cycles::test_drive_thermal_cycles_derates_current_limit_in_step',
    'implicit_pd_antiwindup': 'tests.actuation.wiring.test_implicit_pd_antiwindup::'
                              'test_implicit_pd_antiwindup_adds_force_and_carries_integral_in_step',
    'motor_switch_cycle':
        'tests.actuation.wiring.test_motor_switch_cycle::test_motor_switch_cycle_averages_pwm_torque_in_step',
}


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(CASES))
def test_runs_its_kernel_on_the_simulator(name):
    device_routing.check(name, CASES[name])
