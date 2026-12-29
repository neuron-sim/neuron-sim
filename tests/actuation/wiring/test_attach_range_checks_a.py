"""Attach-time range checks of drive laws and chain inserts whose kernels also refuse their constants.

Each member below refused a constant out of range only at the first step: its NumPy reference on cpu, and on the
simulator and on trainium its kernel's bind, with another message (or, for a shape, the broadcast in its ``apply``).
Its ``check`` now refuses the same constants when the step is declared, on every device, with
``ns.errors.OptionsError`` naming the member and the constant. Each case checks that the member accepts the
constants its own step test runs with and refuses one changed constant; ``ALSO_GOOD`` holds changed constants the
reference accepts, which ``check`` must accept too. Members whose kernels do not check their constants are in
``test_attach_range_checks.py``.
"""

import importlib

import numpy as np
import pytest

from neuron_sim.actuation.wiring import chain
from neuron_sim.errors import OptionsError
from tests.actuation.wiring.test_attach_range_checks import GOOD as BASE
from tests.actuation.wiring.test_attach_range_checks import model
from tests.actuation.wiring.test_drive_lag import NENV
from tests.actuation.wiring.test_motor_current import MOTOR as WINDING

F = np.float32

# the constants each member's step test runs with (tests/actuation/wiring/test_<member>.py), all on the joint model
GOOD = {
    'action_delay_batch': ('joint', dict(capacity=3, delay=np.array([0, 1, 2], np.int32),
                                         gain=np.full((3, 3), 1.1, F), bias=np.array([.1, 0, -.1], F))),
    'actuator_antagonistic': ('joint', dict(pair=np.array([0, 2]), rest_length=F(-.1), kp=F(20), kd=F(2),
                                            preload=F(.5), force_max=F(4))),
    'actuator_bus_network': BASE['actuator_bus_network'],
    'actuator_current_loop': ('joint', dict(
        **WINDING, voltage_limit=np.array([2, 3, 2], F), current_limit=np.array([1.5, 1, 2], F), bus_voltage=F(2.5),
        kp=F(4), ki=F(50), backcalc=F(10))),
    'actuator_multirate_activation': ('joint', dict(
        period=np.array([1, 2, 3], np.int64), phase=np.array([0, 1, 2], np.int64), step_ticks=np.int64(2),
        gain=np.array([4, 2, 3], F), bias=np.array([0, 0, .5], F), tau_rise=np.full(3, .05, F),
        tau_release=np.full(3, .2, F))),
    'actuator_parallel_elastic': ('joint', dict(stiffness=np.array([5, 0, 8], F), rest_length=F(-.05), preload=F(.1),
                                                force_min=F(-2), force_max=F(2))),
    'actuator_second_order': ('joint', dict(omega=np.array([30, 20, 50], F), damping=np.array([.5, 1, 2], F),
                                            gain=np.array([4, 2, 3], F), bias=np.array([0, 0, .5], F))),
    'actuator_winding_heat': ('joint', dict(
        windings=np.array([[0, 2]]), resistance=F(1.5), inductance=np.array([[.02, .005], [.005, .03]], F),
        emf_constant=F(.4), torque_constant=F(.4), current_limit=F(1.5), reference_temperature=F(20),
        temperature_coeff=F(.004), capacity=np.array([5, 8], F), ambient=F(25), conductance=F(.5),
        coupling=np.array([[0, .2], [.2, 0]], F), onset=F(80), cutoff=F(120))),
    'cam_profile_drive': ('joint', dict(angle=np.array([0, .25, .5], F), lift=np.array([0, .05, 0], F),
                                        slope=np.array([.2, -.1, .2], F), actuators=np.array([0, 2]),
                                        drive_efficiency=F(.9), regen_efficiency=F(.8))),
    'control_clock': ('joint', dict(period=np.array([1, 2, 3], np.int32))),
    'current_gain_schedule': ('joint', dict(
        WINDING, speed_grid=np.array([0, 1, 4], F), temperature_grid=np.array([20, 120], F),
        kp_table=np.array([[4, 3], [3, 2], [2, 1]], F), ki_table=np.array([[40, 30], [30, 20], [20, 10]], F),
        voltage_limit=np.array([3, 2, 3], F))),
    'drive_brake_blend': BASE['drive_brake_blend'],
    'drive_branch_fallback': ('joint', dict(
        actuators=np.array([0, 2]), branches=2, positive_capacity=np.array([.6, .4], F),
        negative_capacity=np.array([.5, .5], F), weight=np.array([2, 1], F), recovery_step=F(.25))),
    'drive_calibration_map': ('joint', dict(
        map_id=np.int32(0), speed_axis=np.array([[-5, 0, 5]], F), command_axis=np.array([[-2, 2]], F),
        torque=np.array([[[-3, 3], [-2, 2], [-1, 1]]], F), loss=np.array([[[.5, .5], [0, 0], [.4, .6]]], F))),
    'drive_common_shaft': ('joint', dict(
        shaft_id=np.array([0, -1, 0]), gear=np.array([8, 1, -5], F), rotor_inertia=F(.001), load_inertia=F(.3),
        rotor_damping=F(.002), load_damping=F(.05))),
    'drive_current_slew': ('joint', dict(
        WINDING, voltage_limit=np.array([2, 3, 2], F), current_limit=np.array([1.5, 1, 2], F), rise=F(20), fall=F(40),
        enabled=np.array([True, True, False]))),
    'drive_dc_bus': ('joint', dict(
        group_slots=np.array([[0, 2]]), capacity=np.array([.05], F), open_voltage=F(12), resistance=F(.5),
        drive_budget=F(.3), regen_budget=F(.1), drive_efficiency=F(.9), regen_efficiency=F(.8))),
    'drive_dc_link': BASE['drive_dc_link'],
    'drive_electrothermal': ('joint', dict(
        WINDING, group=np.array([0, 1, 0]), source_voltage=np.array([2, 3], F),
        current_limit=np.array([1.5, 1, 2], F), ambient=F(25), capacity=F(5), conductance=F(.5), onset=F(80),
        cutoff=F(120), bus_resistance=np.array([.1, .2], F))),
    'drive_energy_store': ('joint', dict(
        group_slots=np.array([[0, 1], [2, -1]]), capacity=np.array([.02, .01], F), charge_limit=F(.5),
        discharge_limit=F(.8), charge_efficiency=F(.9), discharge_efficiency=F(.85))),
    'drive_fractional_delay': BASE['drive_fractional_delay'],
    'drive_irregular_clock': ('joint', dict(capacity=4, omega=np.array([30, 20, 50], F),
                                            damping=np.array([.5, 1, 2], F))),
    'drive_joint_limits': ('joint', dict(group_slots=np.array([[0, 2], [1, -1]]), rise=F(40), fall=F(60),
                                         drive_budget=np.array([.4, 2], F), regen_budget=np.array([.2, 2], F))),
    'drive_lag': ('joint', dict(tau_rise=F(.05), tau_release=F(.2), gain=np.array([4, 2, 3], F),
                                bias=np.array([0, 0, .5], F))),
    'drive_loss_dispatch': ('joint', dict(
        actuator=0, torque_knots=np.array([[-2, 0, 2], [-1, 0, 1]], F),
        loss_knots=np.array([[.4, 0, .4], [.1, 0, .1]], F),
        drive_efficiency=F(.9), regen_efficiency=F(.8), lower=np.array([-2, -1], F), upper=np.array([2, 1], F))),
    'drive_mutual_inductance': BASE['drive_mutual_inductance'],
    'drive_notch_response': BASE['drive_notch_response'],
    'drive_overload_budget': ('joint', dict(
        capacity=np.array([1, .5, 2], F), torque_constant=WINDING['torque_constant'],
        rated_current=np.array([.5, 1, .8], F), peak_current=np.array([2, 3, 2.5], F), recovery=F(.5))),
    'drive_parameter_drift': ('joint', dict(
        baseline=np.array([[1.5, .5, .01], [2, .3, .02], [1, .4, 0]], F),
        bounds=np.stack([np.array([[1.5, .5, .01], [2, .3, .02], [1, .4, 0]], F) * .5,
                         np.array([[1.5, .5, .01], [2, .3, .02], [1, .4, 0]], F) * 2], axis=-1),
        tau=np.full((3, 3), .5, F), sigma=np.full((3, 3), .05, F), inductance=np.array([.02, 0, .005], F),
        voltage_limit=np.array([2, 3, 2], F), current_limit=np.array([1.5, 1, 2], F))),
}

# changed constants the reference accepts, so check must accept them too (as (member, changes))
ALSO_GOOD = [
    ('drive_calibration_map', dict(  # a missing (NaN) sample in a map no channel uses
        speed_axis=np.array([[-5, 0, 5], [-5, 0, 5]], F), command_axis=np.array([[-2, 2], [-2, 2]], F),
        torque=np.array([[[-3, 3], [-2, 2], [-1, 1]], [[-3, np.nan], [-2, 2], [-1, 1]]], F),
        loss=np.array([[[.5, .5], [0, 0], [.4, .6]], [[.5, .5], [0, 0], [.4, np.nan]]], F))),
    ('drive_calibration_map', dict(map_id=np.array([0, 5, 0], np.int32), valid=np.array([True, False, True]))),
    ('drive_common_shaft', dict(gear=np.array([8, np.nan, -5], F), rotor_inertia=np.array([.001, -1, .001], F))),
    ('drive_common_shaft', dict(gear=np.array([8, 1, -5], F), enabled=np.array([True, True, False]),
                                rotor_damping=np.array([.002, .002, np.nan], F))),
    ('drive_common_shaft', dict(load_inertia=F(0), rotor_inertia=F(0), fixed=True)),
    ('drive_dc_link', dict(capacitance=np.full((3, 1), .002, F), connected=np.array([[True, False, True]]))),
    ('drive_branch_fallback', dict(recovery_step=F(1), weight=np.zeros((3, 2, 2), F))),
]

# one constant out of range per new rule, as (member, changes, the words the refusal must name)
BAD = [
    ('action_delay_batch', dict(delay=np.array([0, 1, 3], np.int32)), 'delay must be at most 2'),
    ('action_delay_batch', dict(delay=np.array([0, -1, 2], np.int32)), 'delay must be at least 0'),
    ('action_delay_batch', dict(delay=np.array([0., 1, 2], F)), 'delay must be an integer'),
    ('action_delay_batch', dict(delay=np.array([0, 1], np.int32)), 'delay has a leading environment axis'),
    ('action_delay_batch', dict(gain=np.ones(2, F)), 'gain must be a scalar or broadcast'),
    ('action_delay_batch', dict(bias=np.zeros((2, 3), F)), 'bias must be a scalar or broadcast'),
    ('action_delay_batch', dict(disabled=np.array([1, 0, 0])), 'disabled must be a boolean mask'),
    ('action_delay_batch', dict(disabled=np.zeros((1, 3), bool)), 'disabled must be a (3,) or (nenv, 3) mask'),
    ('actuator_antagonistic', dict(kp=F(-1)), 'kp'),
    ('actuator_antagonistic', dict(kd=np.array([2, np.nan], F)), 'kd'),
    ('actuator_antagonistic', dict(rest_length=F(np.inf)), 'rest_length'),
    ('actuator_antagonistic', dict(rest_length=np.zeros(3, F)), 'rest_length must be a scalar or broadcast'),
    ('actuator_antagonistic', dict(force_max=F(-1)), 'force_max'),
    ('actuator_antagonistic', dict(force_max=F(np.nan)), 'force_max'),
    ('actuator_antagonistic', dict(preload=F(np.nan)), 'preload'),
    ('actuator_antagonistic', dict(preload=np.zeros((3, 2), F)), 'preload must be a scalar or one value per'),
    ('actuator_antagonistic', dict(preload=np.zeros(2, F)), 'preload must be a scalar or one value per environment'),
    ('actuator_bus_network', dict(line_resistance=np.array([.1, .2, .3], F)), 'line_resistance must be a scalar'),
    ('actuator_bus_network', dict(current_limit=np.ones(2, F)), 'current_limit must be a scalar or broadcast'),
    ('actuator_bus_network', dict(source_voltage=np.full(2, 12, F)), 'source_voltage must be a scalar or broadcast'),
    ('actuator_bus_network', dict(torque_constant=np.full((2, 3), .05, F)), 'torque_constant has a leading'),
    ('actuator_bus_network', dict(line_enabled=np.ones(3, bool)), 'line_enabled must be a scalar or broadcast'),
    ('actuator_current_loop', dict(enabled=np.ones(2, bool)), 'enabled must be a scalar or broadcast'),
    ('actuator_multirate_activation', dict(phase=np.array([0, 2, 2], np.int64)), 'phase must be below period'),
    ('actuator_multirate_activation', dict(period=np.array([1, -2, 3], np.int64)), 'period must be at least 0'),
    ('actuator_multirate_activation', dict(phase=np.array([0., 1, 2])), 'phase must be an integer'),
    ('actuator_multirate_activation', dict(period=np.ones((2, 3), np.int64) * 4), 'period has a leading environment'),
    ('actuator_multirate_activation', dict(tau_rise=np.array([.05, -1, .05], F)), 'tau_rise'),
    ('actuator_multirate_activation', dict(tau_release=np.array([.2, np.inf, .2], F)), 'tau_release'),
    ('actuator_multirate_activation', dict(gain=np.array([4, np.nan, 3], F)), 'gain'),
    ('actuator_multirate_activation', dict(bias=np.zeros((3, 3), F)), 'bias must be a scalar or broadcast to (3,)'),
    ('actuator_parallel_elastic', dict(enabled=np.array([1, 0, 1])), 'enabled must be a boolean mask'),
    ('actuator_parallel_elastic', dict(enabled=np.ones(2, bool)), 'enabled'),
    ('actuator_second_order', dict(omega=np.array([0, 20, 50], F)), 'omega'),
    ('actuator_second_order', dict(damping=np.array([-.5, 1, 2], F)), 'damping'),
    ('actuator_second_order', dict(gain=np.array([4, np.inf, 3], F)), 'gain'),
    ('actuator_second_order', dict(bias=np.zeros(2, F)), 'bias'),
    ('actuator_second_order', dict(enabled=np.ones((2, 3), bool)), 'enabled'),
    ('actuator_winding_heat', dict(capacity=np.array([5, 0], F)), 'capacity'),
    ('actuator_winding_heat', dict(capacity=np.array([5, 8, 6], F)), 'capacity'),
    ('actuator_winding_heat', dict(conductance=F(-1)), 'conductance'),
    ('actuator_winding_heat', dict(resistance=F(-1)), 'resistance'),
    ('actuator_winding_heat', dict(current_limit=F(np.inf)), 'current_limit'),
    ('actuator_winding_heat', dict(ambient=F(np.nan)), 'ambient'),
    ('actuator_winding_heat', dict(onset=F(120)), 'onset must be below cutoff'),
    ('actuator_winding_heat', dict(coupling=np.array([[0, .2], [.3, 0]], F)), 'coupling must be symmetric'),
    ('actuator_winding_heat', dict(coupling=np.array([[.1, .2], [.2, 0]], F)), 'coupling must be symmetric'),
    ('actuator_winding_heat', dict(coupling=np.array([[0, -.2], [-.2, 0]], F)), 'coupling must be symmetric'),
    ('actuator_winding_heat', dict(coupling=np.zeros((3, 3), F)), 'coupling must end in square'),
    ('actuator_winding_heat', dict(inductance=F(.02)), 'inductance must end in square'),
    ('cam_profile_drive', dict(angle=np.array([.1, .25, .5], F)), 'start at zero angle'),
    ('cam_profile_drive', dict(lift=np.array([0, .05, .01], F)), 'close in lift'),
    ('cam_profile_drive', dict(angle=np.array([0, .5, .25], F)), 'angle must increase'),
    ('cam_profile_drive', dict(lift=np.array([0, 0], F)), 'angle, lift and slope'),
    ('cam_profile_drive', dict(slope=np.array([.2, np.nan, .2], F)), 'slope'),
    ('cam_profile_drive', dict(lift=np.array([False, True, False])), 'lift must be real'),
    ('cam_profile_drive', dict(drive_efficiency=F(1.5)), 'drive_efficiency'),
    ('cam_profile_drive', dict(regen_efficiency=F(0)), 'regen_efficiency'),
    ('cam_profile_drive', dict(regen_efficiency=True), 'regen_efficiency must be real'),
    ('cam_profile_drive', dict(drive_efficiency=np.full(3, .9, F)), 'drive_efficiency'),
    ('control_clock', dict(period=np.array([1, 2], np.int32)), 'environment axis'),
    ('control_clock', dict(period=np.uint64(2 ** 63)), 'period must be at most'),
    ('current_gain_schedule', dict(enabled=np.ones(2, bool)), 'enabled'),
    ('drive_brake_blend', dict(inertia=np.array([.05, .02, .01], F)), 'inertia'),
    ('drive_brake_blend', dict(capacity=np.array([.5, .5], F)), 'capacity'),
    ('drive_brake_blend', dict(efficiency=np.array([.9, .9], F)), 'efficiency'),
    ('drive_brake_blend', dict(friction_limit=np.array([2, 2], F)), 'friction_limit'),
    ('drive_brake_blend', dict(cutoff=np.zeros((2, 3), F)), 'cutoff'),
    ('drive_brake_blend', dict(enabled=np.array([True, False])), 'enabled'),
    ('drive_branch_fallback', dict(weight=np.array([2, -1], F)), 'weight'),
    ('drive_branch_fallback', dict(positive_capacity=np.array([.6, np.inf], F)), 'positive_capacity'),
    ('drive_branch_fallback', dict(negative_capacity=np.array([.5, .5, .5], F)), 'negative_capacity'),
    ('drive_branch_fallback', dict(weight=np.ones((2, 2, 2), F)), 'leading environment axis'),
    ('drive_branch_fallback', dict(recovery_step=F(1.5)), 'recovery_step must lie in [0, 1]'),
    ('drive_calibration_map', dict(speed_axis=np.array([[-5, 0, 0]], F)), 'speed_axis'),
    ('drive_calibration_map', dict(command_axis=np.array([[-2, np.nan]], F)), 'command_axis'),
    ('drive_calibration_map', dict(torque=np.array([[[-3, np.inf], [-2, 2], [-1, 1]]], F)), 'torque'),
    ('drive_calibration_map', dict(loss=np.array([[[.5, .5], [0, -1], [.4, .6]]], F)), 'loss must be nonnegative'),
    ('drive_calibration_map', dict(torque=np.zeros((1, 3, 3), F)), 'needs torque and loss'),
    ('drive_calibration_map', dict(map_id=np.int32(1)), 'map_id must name a map'),
    ('drive_calibration_map', dict(map_id=F(0)), 'map_id must be an integer'),
    ('drive_calibration_map', dict(valid=np.array([True, False])), 'valid'),
    ('drive_common_shaft', dict(load_inertia=F(-1)), 'load_inertia'),
    ('drive_common_shaft', dict(load_damping=F(np.nan)), 'load_damping'),
    ('drive_common_shaft', dict(gear=np.array([8, 1, np.nan], F)), 'gear must be finite'),
    ('drive_common_shaft', dict(rotor_inertia=np.array([.001, .001, -1], F)), 'rotor_inertia'),
    ('drive_common_shaft', dict(rotor_damping=F(-1)), 'rotor_damping'),
    ('drive_common_shaft', dict(load_inertia=F(0), rotor_inertia=F(0)), 'positive inertia'),
    ('drive_common_shaft', dict(enabled=np.array([True, False])), 'enabled'),
    ('drive_common_shaft', dict(fixed=np.array([False, True])), 'fixed'),
    ('drive_current_slew', dict(enabled=np.array([True, False])), 'enabled'),
    ('drive_dc_bus', dict(enabled=np.array([True, False])), 'enabled'),
    ('drive_dc_link', dict(capacitance=np.array([.002, .002], F)), 'capacitance'),
    ('drive_dc_link', dict(voltage_limit=np.full((3, 1), 48, F)), 'voltage_limit'),
    ('drive_dc_link', dict(torque_constant=np.array([.5, .3], F)), 'torque_constant'),
    ('drive_dc_link', dict(connected=np.array([True, False])), 'connected'),
    ('drive_electrothermal', dict(resistance=np.array([1.5, 0, 1], F)), 'resistance'),
    ('drive_electrothermal', dict(inductance=F(-1)), 'inductance'),
    ('drive_electrothermal', dict(torque_constant=np.array([.5, -.3, .4], F)), 'torque_constant'),
    ('drive_electrothermal', dict(current_limit=F(np.nan)), 'current_limit'),
    ('drive_electrothermal', dict(ambient=F(np.inf)), 'ambient'),
    ('drive_electrothermal', dict(capacity=F(0)), 'capacity'),
    ('drive_electrothermal', dict(conductance=F(-.5)), 'conductance'),
    ('drive_electrothermal', dict(onset=F(120)), 'onset must be below cutoff'),
    ('drive_electrothermal', dict(source_voltage=np.array([2, 0], F)), 'source_voltage'),
    ('drive_electrothermal', dict(source_voltage=np.array([2, 3, 4], F)), 'source_voltage'),
    ('drive_electrothermal', dict(bus_resistance=np.array([.1, -.2], F)), 'bus_resistance'),
    ('drive_electrothermal', dict(resistance=np.ones((3, 3), F)), 'no environment axis'),
    ('drive_electrothermal', dict(enabled=np.array([True, False])), 'enabled'),
    ('drive_energy_store', dict(bypass=np.zeros((2, 3), bool)), 'bypass'),
    ('drive_fractional_delay', dict(delay=np.full((3, 2), .005, F)), 'delay'),
    ('drive_fractional_delay', dict(delay=np.full((2, 3), .005, F)), 'delay'),
    ('drive_fractional_delay', dict(linear=np.array([True, False])), 'linear'),
    ('drive_fractional_delay', dict(enabled=np.ones((2, 3), bool)), 'enabled'),
    ('drive_fractional_delay', dict(second_order=np.array([True, False])), 'second_order'),
    ('drive_irregular_clock', dict(omega=np.array([30, 0, 50], F)), 'omega'),
    ('drive_irregular_clock', dict(omega=np.array([30, 20], F)), 'omega'),
    ('drive_irregular_clock', dict(damping=np.array([.5, -1, 2], F)), 'damping'),
    ('drive_irregular_clock', dict(damping=np.array([.5, np.nan, 2], F)), 'damping'),
    ('drive_joint_limits', dict(rise=F(-1)), 'rise'),
    ('drive_joint_limits', dict(rise=np.full((2, 3), 40, F)), 'rise'),
    ('drive_joint_limits', dict(fall=F(np.nan)), 'fall'),
    ('drive_joint_limits', dict(drive_budget=np.array([.4, 2, 1], F)), 'drive_budget'),
    ('drive_joint_limits', dict(regen_budget=np.array([.2, -2], F)), 'regen_budget'),
    ('drive_lag', dict(tau_rise=F(-.05)), 'tau_rise'),
    ('drive_lag', dict(tau_release=np.full((3, 3), .2, F)), 'tau_release'),
    ('drive_lag', dict(gain=np.array([4, 2], F)), 'gain'),
    ('drive_lag', dict(bias=np.array([0, np.inf, .5], F)), 'bias'),
    ('drive_loss_dispatch', dict(torque_knots=np.array([[-2, 0, 2], [-1, .5, 1]], F)), 'torque_knots'),
    ('drive_loss_dispatch', dict(torque_knots=np.array([[-2, 0, 0], [-1, 0, 1]], F)), 'torque_knots'),
    ('drive_loss_dispatch', dict(torque_knots=np.array([[-2, 0, np.nan], [-1, 0, 1]], F)), 'torque_knots'),
    ('drive_loss_dispatch', dict(torque_knots=np.array([[-2, 0, 2], [-1, 0, 1]], bool)), 'torque_knots'),
    ('drive_loss_dispatch', dict(loss_knots=np.array([[.4, 0], [.1, 0]], F)), 'torque_knots and loss_knots'),
    ('drive_loss_dispatch', dict(loss_knots=np.array([[.4, 0, .4], [.1, -.1, .1]], F)), 'loss_knots'),
    ('drive_loss_dispatch', dict(loss_knots=np.array([[.4, 0, .4], [0, .1, 0]], F)), 'convex'),
    ('drive_loss_dispatch', dict(lower=np.array([.5, -1], F)), 'lower <= 0 <= upper'),
    ('drive_loss_dispatch', dict(lower=np.array([-3, -1], F)), 'torque_knots[:, 0]'),
    ('drive_loss_dispatch', dict(upper=np.array([2, 1.5], F)), 'torque_knots[:, -1]'),
    ('drive_loss_dispatch', dict(lower=np.array([-2, -1, -1], F)), 'lower'),
    ('drive_loss_dispatch', dict(drive_efficiency=F(1.2)), 'drive_efficiency'),
    ('drive_loss_dispatch', dict(regen_efficiency=F(0)), 'regen_efficiency'),
    ('drive_loss_dispatch', dict(drive_efficiency=True), 'drive_efficiency'),
    ('drive_loss_dispatch', dict(enabled=np.array([True, False, True])), 'enabled'),
    ('drive_mutual_inductance', dict(emf_constant=np.array([.4, .4, .4], F)), 'emf_constant'),
    ('drive_mutual_inductance', dict(torque_constant=np.full((2, 1, 2), .4, F)), 'torque_constant'),
    ('drive_mutual_inductance', dict(enabled=np.array([True, False, True])), 'enabled'),
    ('drive_mutual_inductance', dict(inductance=np.full((2, 2, 2), .01, F)), 'inductance'),
    ('drive_notch_response', dict(enabled=np.ones((2, 3), bool)), 'enabled'),
    ('drive_notch_response', dict(enabled=np.ones(1, bool)), 'enabled'),
    ('drive_overload_budget', dict(enabled=np.array([True, False])), 'enabled'),
    ('drive_parameter_drift', dict(frozen=np.array([False, True, False, True])), 'frozen'),
    ('drive_parameter_drift', dict(frozen=np.zeros((3, 1), bool)), 'frozen'),
]


def check(name, constants):
    member = importlib.import_module(f'neuron_sim.actuation.wiring.{name}')
    member.check(model('joint'), constants, **chain.check_arguments(member.check, NENV, np.float32))


@pytest.mark.parametrize('name', sorted(GOOD))
def test_accepts_the_constants_its_step_test_runs_with(name):
    check(name, GOOD[name][1])


def ids(cases):
    return [f'{case[0]}-{"-".join(case[1])}' for case in cases]


@pytest.mark.parametrize(('name', 'change'), ALSO_GOOD, ids=ids(ALSO_GOOD))
def test_accepts_a_constant_the_reference_accepts(name, change):
    check(name, {**GOOD[name][1], **change})


@pytest.mark.parametrize(('name', 'change', 'words'), BAD, ids=ids(BAD))
def test_refuses_a_constant_out_of_range_at_attach(name, change, words):
    with pytest.raises(OptionsError, match=name) as error:
        check(name, {**GOOD[name][1], **change})
    assert words in str(error.value)


@pytest.mark.parametrize(('pair', 'words'), [
    (dict(omega=np.array([30, 0, 30], F), damping=np.ones(3, F)), 'omega'),
    (dict(omega=np.full(3, 30, F), damping=np.array([1, -1, 1], F)), 'damping')])
def test_refuses_a_second_order_pair_out_of_range_at_attach(pair, words):
    constants = {key: value for key, value in GOOD['actuator_multirate_activation'][1].items() if 'tau' not in key}
    check('actuator_multirate_activation', {**constants, 'omega': np.full(3, 30, F), 'damping': np.ones(3, F)})
    with pytest.raises(OptionsError, match='actuator_multirate_activation') as error:
        check('actuator_multirate_activation', {**constants, **pair})
    assert words in str(error.value)
