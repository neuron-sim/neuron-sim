"""Attach-time range checks of chain inserts and PD laws whose kernels do not check their constants.

Each member below used to refuse a constant out of range only in its NumPy reference, at the first step, so on
the simulator and on trainium the kernel ran with it. Its ``check`` now refuses the same constants when the step
is declared, on every device, with ``ns.errors.OptionsError`` naming the member and the constant. Each case
checks that the member accepts the constants its own step test runs with and refuses one changed constant.
"""

import functools
import importlib

import numpy as np
import pytest

from neuron_sim import actuation, ops
from neuron_sim.errors import OptionsError
from tests.actuation.wiring.test_drive_lag import case
from tests.actuation.wiring.test_drive_notch_response import DAMPING, GEAR, MOTOR, ROTOR, STIFFNESS
from tests.actuation.wiring.test_implicit_pd_ball import ball_case
from tests.actuation.wiring.test_motor_current import MOTOR as WINDING
from tests.actuation.wiring.test_pose_implicit_pd import HANDS, arm_case

F = np.float32

# the constants each member's step test runs with (tests/actuation/wiring/test_<member>.py)
GOOD = {
    'actuator_bus_network': ('joint', dict(
        nnode=3, source_node=np.array([0]), source_voltage=F(12), line_nodes=np.array([[0, 1], [1, 2]]),
        line_resistance=np.array([.1, .2], F), actuator_node=np.array([1, 2, 2]),
        actuator_resistance=np.array([1, 1.5, 2], F), current_limit=F(2), torque_constant=np.array([.05, .08, .05], F))),
    'drive_brake_blend': ('joint', dict(
        shaft_id=np.array([0, 1, 0]), inertia=np.array([.05, .02], F),
        speed=np.array([[0, .5, 2], [0, 1, 3], [0, .5, 2]], F), brake=np.array([[0, 1, 1.5], [0, .8, 1], [0, 1, 1.5]], F),
        friction_limit=F(2), capacity=F(.5), charge_limit=F(3), cutoff=F(.05), efficiency=F(.9))),
    'drive_dc_link': ('joint', dict(group_id=np.array([0, 0, -1]), capacitance=F(.002), voltage_limit=F(48),
                                    torque_constant=WINDING['torque_constant'])),
    'drive_fractional_delay': ('joint', dict(
        capacity=4, delay=F(.005), second_order=np.array([True, False, True]), gain=np.array([4, 2, 3], F),
        bias=np.array([0, 0, .5], F), tau_rise=np.full(3, .05, F), tau_release=np.full(3, .2, F),
        omega=np.array([30, 20, 50], F), damping=np.array([.5, 1, 2], F))),
    'drive_mutual_inductance': ('joint', dict(
        windings=np.array([[0, 2]]), resistance=F(1.5), inductance=np.array([[.02, .005], [.005, .03]], F),
        emf_constant=F(.4), torque_constant=F(.4), current_limit=F(1.5))),
    'drive_notch_response': ('joint', dict(gear=GEAR, rotor_inertia=ROTOR, stiffness=STIFFNESS, damping=DAMPING,
                                           motor_range=MOTOR, center_hz=F(8), bandwidth_hz=F(3))),
    'drive_path_timing': ('joint', dict(velocity_min=F(-1), velocity_max=F(1), force_min=F(-50), force_max=F(50),
                                        dofs=np.array([0, 1]), actuators=np.array([0, 1]))),
    'drive_shared_cooling': ('joint', dict(
        group=np.array([0, 1, 0]), torque_constant=WINDING['torque_constant'], resistance=WINDING['resistance'],
        winding_capacity=F(2), contact_resistance=F(.5), sink_capacity=np.array([20, 10], F), conductance=F(1),
        ambient=F(25), force_limit=np.array([3, 2, 2.5], F), winding_onset=F(80), winding_cutoff=F(130),
        sink_onset=F(60), sink_cutoff=F(100))),
    'friction_brake_drive': ('joint', dict(
        shaft_id=np.array([0, -1, 1]), inertia=np.array([.05, .02], F), max_torque=np.array([2, 3], F), ambient=F(25),
        capacity=F(4), conductance=F(.3), onset=F(150), cutoff=F(300))),
    'implicit_pd_antiwindup': ('joint', dict(integral_min=F(-1), integral_max=F(1), backcalc=F(2), force_min=F(-3),
                                             force_max=F(3))),
    'pd_bimanual': ('arm', dict(bodies=HANDS, force_min=np.full((2, 6), -10, F), force_max=np.full((2, 6), 10, F),
                                weight=np.array([1, .5], F))),
    'pd_coupled_antiwindup': ('joint', dict(backcalc=F(1.5), weight=np.array([1, 2, .5], F), force_min=F(-2),
                                            force_max=F(2))),
    'pd_elastic_force': ('joint', dict(
        axis=np.array([0, 1, 0]), gear=np.array([2, -1, 1.5], F), rotor_inertia=np.array([.1, .05, .2], F),
        stiffness=np.array([50, 30, 40], F), damping=np.array([1, .5, 2], F), torque_min=F(-3), torque_max=F(3),
        ki=F(.5), integral_min=F(-1), integral_max=F(1))),
    'pd_rank_adaptation': ('arm', dict(bodies=HANDS, cutoff=F(.05), damping_start=F(.5), extra_damping=F(2),
                                       force_min=F(-8), force_max=F(8))),
    'pd_rotation_slew': ('ball', dict(velocity_max=F(2), acceleration_max=F(30), force_min=F(-6), force_max=F(6))),
    'pd_voltage_envelope': ('joint', dict(resistance=F(2), inductance=np.array([.001, 0], F), torque_constant=F(.8),
                                          voltage_limit=F(6), current_limit=F(1.5))),
}

# one constant out of range per case, as (member, changes, the words the refusal must name)
BAD = [
    ('actuator_bus_network', dict(line_resistance=np.array([.1, 0], F)), 'line_resistance'),
    ('actuator_bus_network', dict(actuator_resistance=np.array([1, -1, 2], F)), 'actuator_resistance'),
    ('actuator_bus_network', dict(current_limit=F(-1)), 'current_limit'),
    ('actuator_bus_network', dict(source_voltage=F(0)), 'source_voltage'),
    ('actuator_bus_network', dict(torque_constant=np.array([.05, np.nan, .05], F)), 'torque_constant'),
    ('actuator_bus_network', dict(actuator_node=np.array([1, 2, 3])), 'actuator_node'),
    ('actuator_bus_network', dict(source_node=np.array([0, 0])), 'source_node'),
    ('actuator_bus_network', dict(iterations=0), 'iterations'),
    ('actuator_bus_network', dict(line_enabled=np.array([1, 1])), 'line_enabled'),
    ('drive_brake_blend', dict(inertia=np.array([.05, 0], F)), 'inertia'),
    ('drive_brake_blend', dict(capacity=F(-1)), 'capacity'),
    ('drive_brake_blend', dict(efficiency=F(1.5)), 'efficiency'),
    ('drive_brake_blend', dict(cutoff=F(np.inf)), 'cutoff'),
    ('drive_brake_blend', dict(speed=np.array([[0, .5, .5], [0, 1, 3], [0, .5, 2]], F)), 'speed'),
    ('drive_brake_blend', dict(speed=np.array([[.1, .5, 2], [0, 1, 3], [0, .5, 2]], F)), 'speed'),
    ('drive_brake_blend', dict(brake=np.array([[0, -1, 1.5], [0, .8, 1], [0, 1, 1.5]], F)), 'brake'),
    ('drive_brake_blend', dict(speed=np.array([[0, .5, 2], [0, 1, 3]], F)), 'speed and brake'),
    ('drive_dc_link', dict(capacitance=F(0)), 'capacitance'),
    ('drive_dc_link', dict(voltage_limit=F(-1)), 'voltage_limit'),
    ('drive_dc_link', dict(torque_constant=np.array([.5, np.nan, .4], F)), 'torque_constant'),
    ('drive_fractional_delay', dict(delay=F(-.001)), 'delay'),
    ('drive_fractional_delay', dict(tau_rise=np.array([.05, -1, .05], F)), 'tau_rise'),
    ('drive_fractional_delay', dict(omega=np.array([0, 20, 50], F)), 'omega'),
    ('drive_fractional_delay', dict(damping=np.array([-.5, 1, 2], F)), 'damping'),
    ('drive_fractional_delay', dict(gain=np.array([4, np.inf, 3], F)), 'gain'),
    ('drive_mutual_inductance', dict(resistance=F(-1)), 'resistance'),
    ('drive_mutual_inductance', dict(current_limit=F(-1)), 'current_limit'),
    ('drive_mutual_inductance', dict(resistance=F(np.nan)), 'resistance'),
    ('drive_mutual_inductance', dict(inductance=np.array([.02, .03], F)), 'inductance'),
    ('drive_notch_response', dict(enabled=np.array([1, 0, 1])), 'enabled'),
    ('drive_path_timing', dict(velocity_min=F(2)), 'velocity_min <= velocity_max'),
    ('drive_path_timing', dict(force_max=F(np.nan)), 'force_max'),
    ('drive_path_timing', dict(enabled=np.array([1, 1])), 'enabled'),
    ('drive_shared_cooling', dict(contact_resistance=F(0)), 'contact_resistance'),
    ('drive_shared_cooling', dict(sink_capacity=np.array([20, -1], F)), 'sink_capacity'),
    ('drive_shared_cooling', dict(force_limit=np.array([3, -2, 2.5], F)), 'force_limit'),
    ('drive_shared_cooling', dict(sink_onset=F(100)), 'sink_onset'),
    ('drive_shared_cooling', dict(ambient=F(np.inf)), 'ambient'),
    ('friction_brake_drive', dict(inertia=np.array([0, .02], F)), 'inertia'),
    ('friction_brake_drive', dict(max_torque=np.array([2, -3], F)), 'max_torque'),
    ('friction_brake_drive', dict(capacity=F(0)), 'capacity'),
    ('friction_brake_drive', dict(onset=F(300)), 'onset'),
    ('implicit_pd_antiwindup', dict(backcalc=F(-1)), 'backcalc'),
    ('implicit_pd_antiwindup', dict(force_min=F(4)), 'force_min <= force_max'),
    ('implicit_pd_antiwindup', dict(integral_min=F(.5)), 'integral_min <= 0 <= integral_max'),
    ('implicit_pd_antiwindup', dict(integral_max=F(np.inf)), 'integral_max'),
    ('pd_bimanual', dict(weight=np.array([1, -.5], F)), 'weight'),
    ('pd_bimanual', dict(force_min=np.full((2, 6), np.inf, F), force_max=np.full((2, 6), np.inf, F)),
     'finite feasible point'),
    ('pd_bimanual', dict(force_min=np.full((2, 6), 11, F)), 'force_min <= force_max'),
    ('pd_bimanual', dict(endpoint_enabled=np.array([1, 2])), 'endpoint_enabled'),
    ('pd_coupled_antiwindup', dict(weight=np.array([1, 0, .5], F)), 'weight'),
    ('pd_coupled_antiwindup', dict(backcalc=F(-1.5)), 'backcalc'),
    ('pd_coupled_antiwindup', dict(force_min=F(3)), 'force_min <= force_max'),
    ('pd_elastic_force', dict(gear=np.array([2, 0, 1.5], F)), 'gear'),
    ('pd_elastic_force', dict(rotor_inertia=np.array([.1, 0, .2], F)), 'rotor_inertia'),
    ('pd_elastic_force', dict(stiffness=np.array([50, -30, 40], F)), 'stiffness'),
    ('pd_elastic_force', dict(ki=F(-.5)), 'ki'),
    ('pd_elastic_force', dict(torque_min=F(4)), 'torque_min <= torque_max'),
    ('pd_elastic_force', dict(integral_max=F(-.5)), 'integral_min <= 0 <= integral_max'),
    ('pd_rank_adaptation', dict(cutoff=F(0)), 'cutoff'),
    ('pd_rank_adaptation', dict(damping_start=F(.05)), 'cutoff must be below damping_start'),
    ('pd_rank_adaptation', dict(extra_damping=F(-2)), 'extra_damping'),
    ('pd_rank_adaptation', dict(force_min=F(1)), 'force_min <= 0 <= force_max'),
    ('pd_rotation_slew', dict(velocity_max=F(-2)), 'velocity_max'),
    ('pd_rotation_slew', dict(acceleration_max=F(np.inf)), 'acceleration_max'),
    ('pd_rotation_slew', dict(force_min=F(7)), 'force_min <= force_max'),
    ('pd_voltage_envelope', dict(resistance=F(0)), 'resistance'),
    ('pd_voltage_envelope', dict(torque_constant=F(-.8)), 'torque_constant'),
    ('pd_voltage_envelope', dict(inductance=np.array([.001, -1], F)), 'inductance'),
    ('pd_voltage_envelope', dict(current_limit=F(np.nan)), 'current_limit'),
    ('pd_voltage_envelope', dict(rounds=0), 'rounds'),
]


@functools.cache
def model(kind):
    make = {'joint': case, 'arm': arm_case, 'ball': ball_case}[kind]
    return make(actuation.Options())._model


def check(name, constants):
    kind, _ = GOOD[name]
    importlib.import_module(f'neuron_sim.actuation.wiring.{name}').check(model(kind), constants)


@pytest.mark.parametrize('name', sorted(GOOD))
def test_accepts_the_constants_its_step_test_runs_with(name):
    check(name, GOOD[name][1])


@pytest.mark.parametrize(('name', 'change', 'words'), BAD, ids=[f'{name}-{"-".join(change)}' for name, change, _ in BAD])
def test_refuses_a_constant_out_of_range_at_attach(name, change, words):
    with pytest.raises(OptionsError, match=name) as error:
        check(name, {**GOOD[name][1], **change})
    assert words in str(error.value)


def test_attach_refuses_before_the_first_step():
    """Through ``Sim.attach``: the refusal comes from the declaration, so no step runs with the constant."""
    constants = {**GOOD['drive_mutual_inductance'][1], 'resistance': F(-1)}
    with pytest.raises(OptionsError, match='drive_mutual_inductance.*resistance'):
        case(actuation.Options(inserts=(ops.Use('drive_mutual_inductance', **constants),)))
