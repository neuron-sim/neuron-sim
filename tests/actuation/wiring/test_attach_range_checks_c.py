"""Attach-time range checks of chain inserts and PD laws, the cases left at step time by test_attach_range_checks.

Each member below refused a constant out of range only at the first step: in its NumPy reference, and for some in
its kernel's bind too, with a different message on each device. Its ``check`` now refuses the same constants when
the step is declared, on every device, with ``ns.errors.OptionsError`` naming the member and the constant. Each
case checks that the member accepts the constants its own step test runs with and refuses one changed constant.
"""

import functools
import importlib

import numpy as np
import pytest

from neuron_sim import actuation
from neuron_sim.actuation.wiring import chain
from neuron_sim.errors import OptionsError
from tests.actuation.wiring.test_drive_lag import case
from tests.actuation.wiring.test_implicit_pd import joint_inputs, law
from tests.actuation.wiring.test_implicit_pd_ball import ball_case
from tests.actuation.wiring.test_implicit_pd_energy_budget import GROUPS
from tests.actuation.wiring.test_pose_implicit_pd import HANDS, arm_case

F = np.float32

MAKERS = {'joint': case, 'arm': arm_case, 'ball': ball_case}

# the constants each member's step test runs with (tests/actuation/wiring/test_<member>.py)
GOOD = {
    'pd_encoder_unwrap': ('joint', dict(modulus=4096, direction=np.array([1, -1]), zero=100, speed_min=F(-2),
                                        speed_max=F(2), force_min=F(-3), force_max=F(3))),
    'pd_energy_tank': ('joint', dict(group_slots=GROUPS, capacity=F(1), recovery_ratio=F(.6))),
    'pd_gain_transition': ('joint', dict(force_min=F(-3), force_max=F(3))),
    'pd_hybrid_force': ('arm', dict(bodies=HANDS, force_min=F(-6), force_max=F(6))),
    'pd_inverse_feedforward': ('arm', dict(force_min=F(-4), force_max=F(4))),
    'pd_measurement_delay': ('joint', dict(capacity=4, delay=np.array([.005, .015], F), max_age=F(.05),
                                           force_min=F(-3), force_max=F(3))),
    'pd_modal_gain': ('arm', dict(bodies=HANDS, basis=np.random.default_rng(43).uniform(-1, 1, (6, 4)).astype(F),
                                  force_min=F(-6), force_max=F(6))),
    'pd_momentum_observer': ('arm', dict(time_constant=F(.05), compensation_limit=F(.5), force_min=F(-4),
                                         force_max=F(4))),
    'pd_motion_envelope': ('joint', dict(
        lower=F(-.25), upper=F(.25), velocity_min=F(-1), velocity_max=F(1), acceleration_min=F(-60),
        acceleration_max=F(60), position_rate=F(3), velocity_rate=F(50), force_min=F(-3), force_max=F(3))),
    'pd_moving_reference': ('arm', dict(body=int(HANDS[0]), force_min=F(-8), force_max=F(8))),
    'pd_multi_endpoint': ('arm', dict(bodies=HANDS, weight=np.array([1, .5], F), force_min=F(-8), force_max=F(8))),
    'pd_nullspace': ('arm', dict(bodies=HANDS[1:], force_min=F(-8), force_max=F(8))),
    'pd_observation_gap': ('joint', dict(max_age=3, recovery_frames=2, force_min=F(-3), force_max=F(3))),
    'pd_path_follow': ('arm', dict(body=int(HANDS[0]), points=4, force_min=F(-8), force_max=F(8))),
    'pd_payload': ('arm', dict(
        body=int(HANDS[1]), body_mass=np.array([.5, .2], F), body_ipos=np.array([[.05, 0, 0], [0, .02, .01]], F),
        body_inertia=np.array([np.diag([1e-3, 2e-3, 2e-3]), np.diag([5e-4, 5e-4, 1e-3])], F), feedforward=True,
        force_min=F(-4), force_max=F(4))),
    'pd_periodic_track': ('joint', dict(period=F(.25), force_min=F(-3), force_max=F(3))),
    'pd_relative_frame': ('arm', dict(body=int(HANDS[1]), reference=int(HANDS[0]), force_min=F(-8), force_max=F(8))),
    'pd_replan': ('arm', dict(force_min=F(-4), force_max=F(4))),
    'pd_rotation_curve': ('ball', dict(force_min=F(-6), force_max=F(6))),
    'pd_stopping_envelope': ('joint', dict(lower=F(-.25), upper=F(.25), brake_lower=F(4), brake_upper=F(6),
                                           velocity_min=F(-.8), velocity_max=F(.8), force_min=F(-3), force_max=F(3))),
    'pd_sync_graph': ('arm', dict(edges=np.array([[0, 1], [3, 4], [0, 3]]), ratio=np.array([2, -.5, 1], F),
                                  force_min=F(-4), force_max=F(4), torque_limit=F(5))),
    'pd_target_fusion': ('arm', dict(body=int(HANDS[0]), sources=3, force_min=F(-8), force_max=F(8))),
    'pd_target_region': ('arm', dict(body=int(HANDS[0]), force_min=F(-8), force_max=F(8))),
    'pd_task_priority': ('arm', dict(bodies=HANDS, priority=np.array([0, 0, 0, 1, 1, 1]), force_min=F(-4),
                                     force_max=F(4))),
    'pd_task_subspace': ('arm', dict(body=int(HANDS[0]), force_min=F(-8), force_max=F(8))),
    'pd_trajectory_clock': ('joint', dict(
        key_time=np.array([0, .5, 1], F), key_qpos=np.array([[0, 0], [.2, -.1], [.1, .3]], F),
        key_qvel=np.array([[0, 0], [.4, .2], [0, 0]], F), kp=np.array([30, 20], F), kd=np.array([3, 2], F),
        slew=F(50), force_min=F(-5), force_max=F(5))),
    'pd_voltage_envelope': ('joint', dict(resistance=F(2), inductance=np.array([.001, 0], F), torque_constant=F(.8),
                                          voltage_limit=F(6), current_limit=F(1.5))),
    'pose_implicit_pd': ('arm', dict(body=int(HANDS[1]), force_min=F(-8), force_max=F(8))),
    'power_group_batch': ('joint', dict(
        group_id=np.array([7, 3]), actuator_group=np.array([7, -1, 7]), initial_energy=F(.02), capacity=F(.05),
        open_voltage=F(12), resistance=F(.5), drive_budget=F(.3), regen_budget=F(.1), drive_efficiency=F(.9),
        regen_efficiency=F(.8))),
    'shared_current_limit': ('joint', dict(lower=F(-3), upper=F(3), torque_constant=np.array([.5, .4, .5], F),
                                           group_slots=np.array([[0, 2], [1, -1]]), budget=F(.5))),
    'trajectory_implicit_pd': ('joint', dict(
        key_time=np.array([0, .5, 1], F), key_qpos=np.array([[0, 0], [.2, -.1], [.1, .3]], F),
        key_qvel=np.array([[0, 0], [.4, .2], [0, 0]], F), kp=np.array([30, 20], F), kd=np.array([3, 2], F),
        force_min=F(-5), force_max=F(5))),
}

# one constant out of range per case, as (member, changes, the words the refusal must name)
BAD = [
    ('pd_encoder_unwrap', dict(modulus=1), 'modulus'),
    ('pd_encoder_unwrap', dict(modulus=2 ** 24), 'modulus'),
    ('pd_encoder_unwrap', dict(modulus=F(4096)), 'modulus'),
    ('pd_encoder_unwrap', dict(zero=4096), 'zero'),
    ('pd_encoder_unwrap', dict(zero=-1), 'zero'),
    ('pd_encoder_unwrap', dict(direction=np.array([1, 0])), 'direction'),
    ('pd_encoder_unwrap', dict(speed_max=F(np.inf)), 'speed_max'),
    ('pd_encoder_unwrap', dict(speed_min=F(3)), 'speed_min <= speed_max'),
    ('pd_encoder_unwrap', dict(force_min=F(4)), 'force_min must be at most force_max'),
    ('pd_energy_tank', dict(group_slots=np.array([[0, 1], [1, -1]])), 'more than once'),
    ('pd_energy_tank', dict(capacity=F(np.inf)), 'capacity'),
    ('pd_energy_tank', dict(capacity=F(-1)), 'capacity'),
    ('pd_energy_tank', dict(recovery_ratio=F(1.5)), 'recovery_ratio'),
    ('pd_energy_tank', dict(recovery_ratio=F(np.nan)), 'recovery_ratio'),
    ('pd_gain_transition', dict(force_min=F(4)), 'force_min <= force_max'),
    ('pd_gain_transition', dict(force_max=F(np.nan)), 'force_min <= force_max'),
    ('pd_hybrid_force', dict(force_min=F(7)), 'force_min <= force_max'),
    ('pd_hybrid_force', dict(force_min=F(np.inf), force_max=F(np.inf)), 'finite feasible point'),
    ('pd_inverse_feedforward', dict(force_min=F(5)), 'force_min must be at most force_max'),
    ('pd_measurement_delay', dict(delay=np.array([.005, -.015], F)), 'delay'),
    ('pd_measurement_delay', dict(delay=F(np.inf)), 'delay'),
    ('pd_measurement_delay', dict(max_age=F(-1)), 'max_age'),
    ('pd_measurement_delay', dict(max_age=F(np.nan)), 'max_age'),
    ('pd_measurement_delay', dict(force_min=F(4)), 'force_min must be at most force_max'),
    ('pd_modal_gain', dict(force_min=F(7)), 'force_min must be at most force_max'),
    ('pd_momentum_observer', dict(time_constant=F(-.05)), 'time_constant'),
    ('pd_momentum_observer', dict(time_constant=F(np.inf)), 'time_constant'),
    ('pd_momentum_observer', dict(compensation_limit=F(-.5)), 'compensation_limit'),
    ('pd_momentum_observer', dict(force_min=F(5)), 'force_min <= force_max'),
    ('pd_motion_envelope', dict(lower=F(np.nan)), 'lower'),
    ('pd_motion_envelope', dict(lower=F(.5)), 'lower must be at most upper'),
    ('pd_motion_envelope', dict(velocity_min=F(2)), 'velocity_min must be at most velocity_max'),
    ('pd_motion_envelope', dict(acceleration_max=F(-70)), 'acceleration_min must be at most acceleration_max'),
    ('pd_motion_envelope', dict(position_rate=F(-3)), 'position_rate'),
    ('pd_motion_envelope', dict(velocity_rate=F(np.inf)), 'velocity_rate'),
    ('pd_motion_envelope', dict(velocity_weight=F(-1)), 'velocity_weight'),
    ('pd_motion_envelope', dict(position_weight=F(0), velocity_weight=F(0)), 'must not both be zero'),
    ('pd_motion_envelope', dict(force_min=F(4)), 'force_min must be at most force_max'),
    ('pd_moving_reference', dict(force_min=F(9)), 'force_min must be at most force_max'),
    ('pd_multi_endpoint', dict(weight=np.array([1, -.5], F)), 'weight'),
    ('pd_multi_endpoint', dict(weight=np.array([1, np.nan], F)), 'weight'),
    ('pd_multi_endpoint', dict(force_min=F(9)), 'force_min <= force_max'),
    ('pd_multi_endpoint', dict(force_max=F(-np.inf)), 'finite feasible point'),
    ('pd_nullspace', dict(force_min=F(9)), 'force_min must be at most force_max'),
    ('pd_observation_gap', dict(max_age=-1), 'max_age must be at least 0'),
    ('pd_observation_gap', dict(recovery_frames=F(2)), 'recovery_frames must be an integer'),
    ('pd_observation_gap', dict(max_age=np.array([3, 3, 3])), 'max_age must be a scalar or broadcast'),
    ('pd_observation_gap', dict(force_max=F(-4)), 'force_min must be at most force_max'),
    ('pd_path_follow', dict(force_max=F(-9)), 'force_min must be at most force_max'),
    ('pd_payload', dict(body_mass=np.array([.5, -.2], F)), 'body_mass'),
    ('pd_payload', dict(body_mass=np.array([.5, np.nan], F)), 'body_mass'),
    ('pd_payload', dict(body_ipos=np.zeros((3, 3), F)), 'matching tool tables'),
    ('pd_payload', dict(force_min=F(5)), 'force_min must be at most force_max'),
    ('pd_periodic_track', dict(period=F(0)), 'period'),
    ('pd_periodic_track', dict(period=F(np.inf)), 'period'),
    ('pd_periodic_track', dict(force_min=F(4)), 'force_min must be at most force_max'),
    ('pd_relative_frame', dict(force_min=F(9)), 'force_min must be at most force_max'),
    ('pd_replan', dict(force_max=F(-5)), 'force_min must be at most force_max'),
    ('pd_rotation_curve', dict(force_min=F(7)), 'force_min must be at most force_max'),
    ('pd_stopping_envelope', dict(no_response=np.array([1, 0])), 'no_response'),
    ('pd_stopping_envelope', dict(lower=F(np.nan)), 'lower'),
    ('pd_stopping_envelope', dict(upper=np.array([.25, -.5], F)), 'lower must be at most upper'),
    ('pd_stopping_envelope', dict(brake_upper=F(-1)), 'brake_upper'),
    ('pd_stopping_envelope', dict(velocity_min=F(1)), 'velocity_min <= velocity_max'),
    ('pd_stopping_envelope', dict(velocity_max=F(np.nan)), 'velocity_max'),
    ('pd_stopping_envelope', dict(force_min=F(4)), 'force_min must be at most force_max'),
    ('pd_stopping_envelope', dict(lower=np.full(3, -.25, F)), 'constant lower must be a scalar or broadcast'),
    ('pd_sync_graph', dict(ratio=np.array([2, 0, 1], F)), 'ratio must be nonzero'),
    ('pd_sync_graph', dict(ratio=np.array([2, np.inf, 1], F)), 'ratio'),
    ('pd_sync_graph', dict(ratio=np.array([2, 1], F)), 'constant ratio must be a scalar or broadcast'),
    ('pd_sync_graph', dict(torque_limit=F(-1)), 'torque_limit'),
    ('pd_sync_graph', dict(force_min=F(5)), 'force_min must be at most force_max'),
    ('pd_target_fusion', dict(force_min=F(9)), 'force_min <= force_max'),
    ('pd_target_fusion', dict(force_max=F(-np.inf)), 'force_max'),
    ('pd_target_fusion', dict(force_min=F(np.nan)), 'force_min'),
    ('pd_target_region', dict(force_max=F(-9)), 'force_min <= force_max'),
    ('pd_target_region', dict(force_max=F(np.nan)), 'force_max'),
    ('pd_task_priority', dict(weight=np.array([1, 1, 1, -1, 1, 1], F)), 'weight'),
    ('pd_task_priority', dict(weight=F(np.inf)), 'weight'),
    ('pd_task_priority', dict(force_min=F(1)), 'force_min <= 0 <= force_max'),
    ('pd_task_priority', dict(force_max=F(np.nan)), 'force_max'),
    ('pd_task_subspace', dict(force_min=F(9)), 'force_min must be at most force_max'),
    ('pd_trajectory_clock', dict(key_time=np.array([0, 1, .5], F)), 'key_time must increase'),
    ('pd_trajectory_clock', dict(key_time=np.array([0, .5, np.inf], F)), 'key_time'),
    ('pd_trajectory_clock', dict(key_time=np.array([[0, .5, 1]], F)), 'key_time must be a vector'),
    ('pd_trajectory_clock', dict(key_qvel=np.zeros((2, 2), F)), 'key_qvel must have shape'),
    ('pd_trajectory_clock', dict(slew=F(0)), 'slew'),
    ('pd_trajectory_clock', dict(kd=np.array([3, -2], F)), 'kd must be nonnegative'),
    ('pd_trajectory_clock', dict(force_max=F(-6)), 'force_min must be at most force_max'),
    ('pd_voltage_envelope', dict(inductance=np.array([.001, 0, 0], F)),
     'constant inductance must be a scalar or broadcast'),
    ('pose_implicit_pd', dict(force_min=F(9)), 'force_min must be at most force_max'),
    ('power_group_batch', dict(capacity=F(-1)), 'capacity'),
    ('power_group_batch', dict(open_voltage=F(0)), 'open_voltage'),
    ('power_group_batch', dict(resistance=F(np.nan)), 'resistance'),
    ('power_group_batch', dict(drive_budget=np.array([.3, -1], F)), 'drive_budget'),
    ('power_group_batch', dict(regen_budget=np.full((2, 2), .1, F)), 'regen_budget has a leading environment axis'),
    ('power_group_batch', dict(initial_energy=F(.06)), 'initial_energy must be at most capacity'),
    ('power_group_batch', dict(drive_efficiency=F(1.5)), 'drive_efficiency'),
    ('power_group_batch', dict(regen_efficiency=np.array([.8, 0, .8], F)), 'regen_efficiency'),
    ('power_group_batch', dict(enabled=np.array([True, False])), 'enabled'),
    ('shared_current_limit', dict(enabled=np.array([True, False])), 'enabled'),
    ('trajectory_implicit_pd', dict(key_time=np.array([0, .5, .5], F)), 'key_time must increase'),
    ('trajectory_implicit_pd', dict(key_time=np.array([0, np.inf, 1], F)), 'key_time must be finite'),
    ('trajectory_implicit_pd', dict(key_time=np.array([[0, .5, 1]], F)), 'key_time must be a (nkey,)'),
    ('trajectory_implicit_pd', dict(key_qpos=np.array([[0, 0], [.2, -.1]], F)), 'key_qpos'),
    ('trajectory_implicit_pd', dict(key_qvel=np.zeros((3, 3), F)), 'key_qvel'),
    ('trajectory_implicit_pd', dict(kp=np.array([30, -20], F)), 'kp must not be negative'),
    ('trajectory_implicit_pd', dict(kd=F(-1)), 'kd must not be negative'),
    ('trajectory_implicit_pd', dict(kp=np.array([30, 20, 10], F)), 'kp must be a scalar or broadcast'),
    ('trajectory_implicit_pd', dict(force_min=F(6)), 'force_min must be at most force_max'),
    ('trajectory_implicit_pd', dict(enabled=np.array([True, False, True])), 'enabled'),
]


@functools.cache
def sim(kind):
    """The Sim of the member's step test, for its model, number of environments and dtype."""
    return MAKERS[kind](actuation.Options())


def check(name, constants):
    kind, _ = GOOD[name]
    module = importlib.import_module(f'neuron_sim.actuation.wiring.{name}')
    built = sim(kind)
    module.check(built._model, constants, **chain.check_arguments(module.check, built.nenv, built.dtype))


@pytest.mark.parametrize('name', sorted(GOOD))
def test_accepts_the_constants_its_step_test_runs_with(name):
    check(name, GOOD[name][1])


@pytest.mark.parametrize(('name', 'change', 'words'), BAD,
                         ids=[f'{name}-{"-".join(change)}' for name, change, _ in BAD])
def test_refuses_a_constant_out_of_range_at_attach(name, change, words):
    with pytest.raises(OptionsError, match=name) as error:
        check(name, {**GOOD[name][1], **change})
    assert words in str(error.value)


def test_attach_refuses_before_the_first_step():
    """Through ``Sim.attach``: a PD law's check gets the Sim's environments, and the refusal comes from the
    declaration, so no step runs with the constant (before, the cpu reference refused it at the first step and the
    kernel's bind on the simulator with another message)."""
    name = 'pd_gain_transition'
    with pytest.raises(OptionsError, match=f'{name} constants must satisfy force_min <= force_max'):
        case(law(name, joint_inputs(name), force_min=F(4), force_max=F(3)))
    name = 'pd_observation_gap'
    with pytest.raises(OptionsError, match=f'{name} constant max_age has a leading environment axis'):
        case(law(name, joint_inputs(name), max_age=np.full((2, 2), 3), recovery_frames=2))
