"""Eleven drive-chain inserts whose kernels have only ports, on a simulator Sim: their kernels run, never their
NumPy references.

``actuator_bus_network``, ``drive_current_slew``, ``drive_loss_dispatch``, ``drive_notch_response``,
``drive_path_timing``, ``drive_reversal``, ``drive_smooth_allocation``, ``drive_speed_loop``,
``friction_brake_drive``, ``motor_power_off`` and ``shared_current_limit`` have no array-level device entry; their
wiring builds the kernel and launches it port by port (``ops.launch``) with the Sim's device. Each case replays the
operator's own cpu wiring test with every Sim on the simulator (``tests/actuation/wiring/device_routing.py``): the
operator's kernel launches, its ``reference.py`` is never entered during ``Sim.step``, and every Sim field and
actuation solver field matches the cpu run within the bound of the actuation step.
"""

import importlib

import pytest

from neuron_sim.actuation.wiring import chain
from tests.actuation.wiring import device_routing

CASES = {
    'actuator_bus_network':
        'tests.actuation.wiring.test_actuator_bus_network::test_actuator_bus_network_drives_from_supply_in_step',
    'drive_current_slew':
        'tests.actuation.wiring.test_drive_current_slew::test_drive_current_slew_limits_winding_current_rate_in_step',
    'drive_loss_dispatch':
        'tests.actuation.wiring.test_drive_loss_dispatch::test_drive_loss_dispatch_delivers_shaft_load_in_step',
    'drive_notch_response':
        'tests.actuation.wiring.test_drive_notch_response::'
        'test_drive_notch_response_drives_series_elastic_force_in_step',
    'drive_path_timing': 'tests.actuation.wiring.test_drive_path_timing::test_drive_path_timing_commands_ctrl_in_step',
    'drive_reversal':
        'tests.actuation.wiring.test_drive_reversal::test_drive_reversal_applies_backlash_and_presliding_in_step',
    'drive_smooth_allocation':
        'tests.actuation.wiring.test_drive_smooth_allocation::'
        'test_drive_smooth_allocation_reallocates_joint_loads_in_step',
    'drive_speed_loop':
        'tests.actuation.wiring.test_drive_speed_loop::'
        'test_drive_speed_loop_samples_speed_error_and_drives_winding_in_step',
    'friction_brake_drive':
        'tests.actuation.wiring.test_friction_brake_drive::test_friction_brake_drive_brakes_shafts_in_step',
    'motor_power_off':
        'tests.actuation.wiring.test_motor_power_off::'
        'test_motor_power_off_brakes_or_opens_switched_off_windings_in_step',
    'shared_current_limit':
        'tests.actuation.wiring.test_shared_current_limit::test_shared_current_limit_projects_currents_in_step',
}


@pytest.mark.parametrize('name', sorted(CASES))
def test_receives_the_device(name):
    assert chain.takes_device(importlib.import_module(f'neuron_sim.actuation.wiring.{name}'))


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(CASES))
def test_runs_its_kernel_on_the_simulator(name):
    device_routing.check(name, CASES[name])
