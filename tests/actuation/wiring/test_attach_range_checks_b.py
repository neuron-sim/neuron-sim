"""Attach-time checks of chain members and PD laws whose constants the reference and the kernel refuse at the step.

Each member below used to refuse a constant out of range (or of the wrong shape or type) only at its first step:
the NumPy reference on cpu and the kernel's bind on the simulator and trainium, each with its own message. Its
``check`` now refuses the same constants when the step is declared, on every device, with
``ns.errors.OptionsError`` naming the member and the constant. Each case checks that the member accepts the
constants its own step test runs with and refuses one changed constant; ``ACCEPT`` holds values the reference
accepts that a stricter check would wrongly refuse. Follows ``test_attach_range_checks.py``.
"""

import functools
import importlib

import numpy as np
import pytest

from neuron_sim import actuation, ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.errors import OptionsError
from tests.actuation.wiring import test_attach_range_checks as first
from tests.actuation.wiring.test_drive_lag import NENV, case
from tests.actuation.wiring.test_drive_notch_response import GEAR, ROTOR
from tests.actuation.wiring.test_drive_slider_crank import GEOMETRY
from tests.actuation.wiring.test_drive_slider_crank import NENV as CRANK_NENV
from tests.actuation.wiring.test_drive_slider_crank import _case as crank_case
from tests.actuation.wiring.test_implicit_pd_ball import BOUNDS as BALL_BOUNDS
from tests.actuation.wiring.test_implicit_pd_energy_budget import GROUPS

F = np.float32
SLOTS = np.array([[0, 2], [1, -1]])

# the constants each member's step test runs with (tests/actuation/wiring/test_<member>.py); the members of
# the first file keep its constants
GOOD = {
    'drive_power_efficiency': ('joint', dict(drive_efficiency=F(.8), regen_efficiency=F(.9))),
    'drive_power_priority': ('joint', dict(group_slots=SLOTS, drive_budget=F(.05), minimum_power=F(.01),
                                           priority=np.array([2, 1, 1]))),
    'drive_power_window': ('joint', dict(group_slots=SLOTS, capacity=4, window=F(.025), energy_limit=F(.002),
                                         regen_budget=F(.05))),
    'drive_relay': ('joint', dict(engage=np.array([.2, .1, .3], F), release=np.array([.1, .05, .1], F),
                                  min_dwell=np.array([0, .02, 0], F), tau=np.array([.05, 0, .1], F),
                                  gain=np.array([4, 2, 3], F))),
    'drive_slider_crank': ('crank', dict(actuators=np.array([0]), **GEOMETRY)),
    'drive_torsion_chain': ('joint', dict(inertia=np.array([.02, .01, .5], F),
                                          stiffness=np.array([[80, 60], [50, 40], [90, 70]], F),
                                          damping=np.array([.4, .3], F))),
    'drive_visco_link': ('joint', dict(stiffness=np.array([20, 10, 30], F),
                                       branch_stiffness=np.array([[40, 5], [30, 0], [50, 15]], F),
                                       relaxation_time=np.array([[.05, .5], [.1, 1], [.02, .2]], F))),
    'implicit_pd_ball': ('ball', dict(BALL_BOUNDS)),
    'implicit_pd_coupled': ('joint', dict(force_min=F(-3), force_max=F(3))),
    'implicit_pd_energy_budget': ('joint', dict(group_slots=GROUPS, capacity=F(1), regen_limit=F(.01))),
    'implicit_pd_sample_hold': ('joint', dict(capacity=3, period=2, phase=0, delay=np.array([0, 1, 0]),
                                              substep_ticks=2, force_min=F(-3), force_max=F(3))),
    'implicit_pd_soft_limits': ('joint', dict(lower=F(-.05), upper=F(.05), limit_kp=F(500), limit_kd=F(5),
                                              force_min=F(-4), force_max=F(4))),
    'overrunning_drive': ('joint', dict(gear=GEAR, rotor_inertia=ROTOR, direction=np.array([1, -1, 1], np.int8),
                                        torque_limit=np.array([2, 1.5, 3], F))),
    'pd_actuator_allocation': ('joint', dict(weight=np.array([1, 2, .5], F), force_min=F(-2), force_max=F(2))),
    'pd_async_measurement': ('joint', dict(sources=2, packets=2, position_max_age=F(.02), velocity_max_age=F(.05),
                                           force_min=F(-3), force_max=F(3))),
    **{name: first.GOOD[name] for name in ('drive_path_timing', 'drive_shared_cooling', 'friction_brake_drive',
                                           'implicit_pd_antiwindup', 'pd_elastic_force')},
}

# one constant out of range per new rule, as (member, changes, the words the refusal must name)
BAD = [
    ('drive_power_efficiency', dict(drive_efficiency=np.array([True, True, True])), 'drive_efficiency'),
    ('drive_power_efficiency', dict(regen_efficiency='0.9'), 'regen_efficiency'),
    ('drive_power_priority', dict(enabled=np.array([1, 0, 1])), 'enabled must be a boolean mask'),
    ('drive_power_priority', dict(enabled=np.ones(4, bool)), 'enabled'),
    ('drive_power_window', dict(group_slots=np.array([[0, 2], [2, -1]])), 'more than once'),
    ('drive_power_window', dict(window=F(0)), 'window'),
    ('drive_power_window', dict(window=F(np.inf)), 'window'),
    ('drive_power_window', dict(window=np.full(3, .025, F)), 'window'),
    ('drive_power_window', dict(energy_limit=F(-1)), 'energy_limit'),
    ('drive_power_window', dict(regen_budget=F(np.nan)), 'regen_budget'),
    ('drive_power_window', dict(enabled=np.ones(4, bool)), 'enabled'),
    ('drive_relay', dict(engage=np.array([.05, .1, .3], F)), 'release must be at most engage'),
    ('drive_relay', dict(release=np.array([-.1, .05, .1], F)), 'release'),
    ('drive_relay', dict(min_dwell=np.array([0, -.02, 0], F)), 'min_dwell'),
    ('drive_relay', dict(tau=np.array([.05, 0, -.1], F)), 'tau'),
    ('drive_relay', dict(gain=np.array([4, np.inf, 3], F)), 'gain'),
    ('drive_relay', dict(gain=np.array([4, 2], F)), 'gain'),
    ('drive_relay', dict(engage=np.full((NENV, 3), .2, F)), 'engage'),
    ('drive_slider_crank', dict(crank=F(0)), 'crank'),
    ('drive_slider_crank', dict(crank=np.array([.5, .5], F)), 'crank'),
    ('drive_slider_crank', dict(rod=F(-2)), 'rod'),
    ('drive_slider_crank', dict(offset=F(np.nan)), 'offset'),
    ('drive_slider_crank', dict(branch=F(.5)), 'branch'),
    ('drive_slider_crank', dict(stroke=np.array([2.3, 1.6], F)), 'stroke'),
    ('drive_slider_crank', dict(forcerange=np.array([1, 4], F)), 'forcerange'),
    ('drive_slider_crank', dict(forcerange=np.array([-3, np.inf], F)), 'forcerange'),
    ('drive_torsion_chain', dict(inertia=np.array([.02, 0, .5], F)), 'inertia'),
    ('drive_torsion_chain', dict(stiffness=np.array([[80, -60], [50, 40], [90, 70]], F)), 'stiffness'),
    ('drive_torsion_chain', dict(damping=np.array([.4, np.nan], F)), 'damping'),
    ('drive_torsion_chain', dict(damping=np.array([.4, .3, .2], F)), 'damping'),
    ('drive_torsion_chain', dict(connected=np.array([1, 0])), 'connected'),
    ('drive_torsion_chain', dict(connected=np.ones(3, bool)), 'connected'),
    ('drive_visco_link', dict(stiffness=np.array([20, -10, 30], F)), 'stiffness'),
    ('drive_visco_link', dict(branch_stiffness=np.array([[40, 5], [30, 0], [50, -15]], F)), 'branch_stiffness'),
    ('drive_visco_link', dict(relaxation_time=np.array([[.05, .5], [0, 1], [.02, .2]], F)), 'relaxation_time'),
    ('drive_visco_link', dict(relaxation_time=np.array([.05, .1, .02], F)), 'relaxation_time'),
    ('drive_visco_link', dict(enabled=np.array([[1, 1], [1, 0], [1, 1]])), 'enabled'),
    ('implicit_pd_ball', dict(force_min=F(7)), 'force_min must be at most force_max'),
    ('implicit_pd_ball', dict(force_min=np.full(2, -6, F)), 'force_min'),
    ('implicit_pd_coupled', dict(force_max=F(-4)), 'force_min must be at most force_max'),
    ('implicit_pd_coupled', dict(force_max=np.full(3, 3, F)), 'force_max'),
    ('implicit_pd_energy_budget', dict(group_slots=np.array([[0, 2], [2, -1]])), 'more than once'),
    ('implicit_pd_energy_budget', dict(capacity=F(-1)), 'capacity'),
    ('implicit_pd_energy_budget', dict(capacity=np.ones(3, F)), 'capacity'),
    ('implicit_pd_energy_budget', dict(regen_limit=F(np.nan)), 'regen_limit'),
    ('implicit_pd_sample_hold', dict(phase=2), 'phase must be below period'),
    ('implicit_pd_sample_hold', dict(delay=np.array([0, 1])), 'delay'),
    ('implicit_pd_sample_hold', dict(substep_ticks=np.array([2, 2, 2])), 'substep_ticks'),
    ('implicit_pd_sample_hold', dict(force_min=F(4)), 'force_min must be at most force_max'),
    ('implicit_pd_soft_limits', dict(iterations=0), 'iterations'),
    ('implicit_pd_soft_limits', dict(iterations=True), 'iterations'),
    ('implicit_pd_soft_limits', dict(limited=np.array([1, 0])), 'limited'),
    ('implicit_pd_soft_limits', dict(limit_kp=F(-500)), 'limit_kp'),
    ('implicit_pd_soft_limits', dict(limit_kd=F(np.nan)), 'limit_kd'),
    ('implicit_pd_soft_limits', dict(lower=F(.1)), 'lower <= upper'),
    ('implicit_pd_soft_limits', dict(upper=np.full(3, .05, F)), 'upper'),
    ('implicit_pd_soft_limits', dict(force_min=F(5)), 'force_min <= force_max'),
    ('overrunning_drive', dict(enabled=np.array([1, 0, 1])), 'enabled'),
    ('overrunning_drive', dict(enabled=np.ones(2, bool)), 'enabled'),
    ('pd_actuator_allocation', dict(weight=np.array([1, 2], F)), 'weight'),
    ('pd_actuator_allocation', dict(force_min=np.full(4, -2, F)), 'force_min'),
    ('pd_async_measurement', dict(position_max_age=F(-1)), 'position_max_age'),
    ('pd_async_measurement', dict(velocity_max_age=F(np.nan)), 'velocity_max_age'),
    ('pd_async_measurement', dict(position_available=np.ones(3, bool)), 'position_available'),
    ('pd_async_measurement', dict(force_min=F(4)), 'force_min must be at most force_max'),
    ('drive_path_timing', dict(velocity_min=np.full(3, -1, F)), 'velocity_min'),
    ('drive_path_timing', dict(enabled=np.ones(3, bool)), 'enabled'),
    ('drive_shared_cooling', dict(sink_capacity=np.array([20, 10, 5], F)), 'sink_capacity'),
    ('drive_shared_cooling', dict(winding_onset=np.array([80, 80], F)), 'winding_onset'),
    ('drive_shared_cooling', dict(torque_constant=np.full((NENV, 3), .5, F)), 'torque_constant'),
    ('friction_brake_drive', dict(inertia=np.array([.05, .02, .01], F)), 'inertia'),
    ('friction_brake_drive', dict(max_torque=np.array([2, 3, 1], F)), 'max_torque'),
    ('implicit_pd_antiwindup', dict(backcalc=np.full(3, 2, F)), 'backcalc'),
    ('implicit_pd_antiwindup', dict(conditional=np.ones(3, bool)), 'conditional'),
    ('pd_elastic_force', dict(gear=np.array([2, -1], F)), 'gear'),
    ('pd_elastic_force', dict(torque_max=np.full(2, 3, F)), 'torque_max'),
]

# values the reference accepts, that the checks must accept too
ACCEPT = [
    # an inactive branch (zero stiffness) may hold any relaxation time
    ('drive_visco_link', dict(relaxation_time=np.array([[.05, .5], [.1, np.nan], [.02, .2]], F))),
    # per environment and per actuator constants
    ('drive_power_window', dict(window=np.full((NENV, 1), .025, F), enabled=np.ones((NENV, 3), bool))),
    ('implicit_pd_sample_hold', dict(substep_ticks=np.int32(2), phase=np.zeros((NENV, 3), np.int64))),
    ('drive_slider_crank', dict(stroke=np.full((CRANK_NENV, 1, 2), [1.6, 2.3], F), forcerange=None)),
    # a NaN bound is not refused by implicit_pd_coupled (the clip passes it on)
    ('implicit_pd_coupled', dict(force_min=F(np.nan))),
    # pd_actuator_allocation checks weights and bounds on the available actuators only, at the step
    ('pd_actuator_allocation', dict(weight=np.array([1, 0, .5], F), force_min=F(3))),
    ('implicit_pd_soft_limits', dict(limit_kp=F(np.inf), lower=F(-np.inf), iterations=np.int64(2))),
]


@functools.cache
def _sim(kind):
    if kind == 'crank':
        return crank_case()
    return None


def model(kind):
    """The composed model of the case ``kind`` and its environment count."""
    sim = _sim(kind)
    if sim is not None:
        return sim._model, CRANK_NENV
    return first.model(kind), NENV


def check(name, constants):
    kind, _ = GOOD[name]
    module = importlib.import_module(f'neuron_sim.actuation.wiring.{name}')
    composed, nenv = model(kind)
    module.check(composed, constants, **chain.check_arguments(module.check, nenv, None))


@pytest.mark.parametrize('name', sorted(GOOD))
def test_accepts_the_constants_its_step_test_runs_with(name):
    check(name, GOOD[name][1])


@pytest.mark.parametrize(('name', 'change'), ACCEPT, ids=[f'{name}-{"-".join(change)}' for name, change in ACCEPT])
def test_accepts_what_the_reference_accepts(name, change):
    check(name, {**GOOD[name][1], **change})


@pytest.mark.parametrize(('name', 'change', 'words'), BAD,
                         ids=[f'{name}-{"-".join(change)}-{index}' for index, (name, change, _) in enumerate(BAD)])
def test_refuses_a_constant_out_of_range_at_attach(name, change, words):
    with pytest.raises(OptionsError, match=name) as error:
        check(name, {**GOOD[name][1], **change})
    assert words in str(error.value)


def test_attach_refuses_before_the_first_step():
    """Through ``Sim.attach``: the refusal comes from the declaration, so no step runs with the constant."""
    constants = {**GOOD['drive_relay'][1], 'tau': np.array([.05, 0, -.1], F)}
    with pytest.raises(OptionsError, match='drive_relay.*tau'):
        case(actuation.Options(drive=ops.Use('drive_relay', **constants)))
