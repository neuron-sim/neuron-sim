"""Attach-time shape checks of seven PD laws, the shapes test_attach_range_checks_c left at the step.

``pd_stopping_envelope``, ``pd_sync_graph``, ``pd_task_subspace``, ``pose_implicit_pd`` and ``pd_trajectory_clock``
checked their force limits for order only (NaN passes their references), and ``pd_bimanual`` and
``pd_coupled_antiwindup`` checked the values of their optional constants, not their shapes. A force limit, weight,
offset, mask or back-calculation rate of the wrong shape attached and the first step refused it: on cpu with numpy's
broadcast error in the reference, on the simulator and trainium in the kernel's bind. Their ``check`` now refuses
those shapes when the step is declared, on every device, with the ``ns.errors.OptionsError`` wording of the other
members (``chain.constant``: ``constant <key> must be a scalar or broadcast to <shape>`` or ``has a leading
environment axis``). The shapes the references take, a leading environment axis among them, still attach, and so
do NaN force limits where the references take them.
"""

import functools
import importlib

import numpy as np
import pytest

from neuron_sim import actuation
from neuron_sim.actuation.wiring import chain
from neuron_sim.errors import OptionsError
from tests.actuation.wiring import test_attach_range_checks as first
from tests.actuation.wiring import test_attach_range_checks_c as third
from tests.actuation.wiring.test_drive_lag import NENV, case
from tests.actuation.wiring.test_implicit_pd import joint_inputs, law

F = np.float32
MEMBERS = ('pd_stopping_envelope', 'pd_sync_graph', 'pd_task_subspace', 'pose_implicit_pd', 'pd_trajectory_clock',
           'pd_bimanual', 'pd_coupled_antiwindup')
# the constants each member's step test runs with
GOOD = {name: (first.GOOD | third.GOOD)[name] for name in MEMBERS}

# one constant of the wrong shape per case: (member, changes, the words the refusal must name). In the joint case
# nv = 2 and nu = 3, in the arm case nv = 6; both have three environments (NENV).
BROADCAST = 'must be a scalar or broadcast to'
BAD = [
    ('pd_stopping_envelope', dict(force_min=np.full(3, -3, F)), f'force_min {BROADCAST} (2,)'),
    ('pd_stopping_envelope', dict(force_max=np.full((2, 2, 2), 3, F)), f'force_max {BROADCAST} (2,)'),
    ('pd_sync_graph', dict(force_min=np.full(2, -4, F)), f'force_min {BROADCAST} (3,)'),
    ('pd_sync_graph', dict(force_max=np.full((4, 3), 4, F)), 'force_max has a leading environment axis of length 4'),
    ('pd_task_subspace', dict(force_min=np.full(5, -8, F)), f'force_min {BROADCAST} (6,)'),
    ('pd_task_subspace', dict(force_max=np.full((3, 2), 8, F)), f'force_max {BROADCAST} (6,)'),
    ('pose_implicit_pd', dict(force_min=np.full(5, -8, F)), f'force_min {BROADCAST} (6,)'),
    ('pose_implicit_pd', dict(force_max=np.full((2, 6), 8, F)), 'force_max has a leading environment axis of length 2'),
    ('pd_trajectory_clock', dict(force_min=np.full(3, -5, F)), f'force_min {BROADCAST} (2,)'),
    ('pd_bimanual', dict(weight=np.array([1, .5, .25], F)), f'weight {BROADCAST} (2,)'),
    ('pd_bimanual', dict(offset=np.zeros((3, 3), F)), f'offset {BROADCAST} (2, 3)'),
    ('pd_bimanual', dict(endpoint_enabled=np.array([1, 0, 1])), f'endpoint_enabled {BROADCAST} (2,)'),
    ('pd_bimanual', dict(force_min=np.full((3, 6), -10, F)), f'force_min {BROADCAST} (2, 6)'),
    ('pd_coupled_antiwindup', dict(weight=np.array([1, 2], F)), f'weight {BROADCAST} (3,)'),
    ('pd_coupled_antiwindup', dict(force_max=np.full(2, 2, F)), f'force_max {BROADCAST} (3,)'),
    ('pd_coupled_antiwindup', dict(backcalc=np.full(2, 1.5, F)), 'backcalc has a leading environment axis of length 2'),
]

# shapes the references take, still accepted: one environment axis, a broadcast axis, NaN force limits where the
# reference takes them (a kernel that refuses a NaN force limit at the step, as pd_stopping_envelope's does, is listed
# in docs/design/wiring-audit-actuation.md)
ACCEPTED = [
    ('pd_stopping_envelope', dict(force_min=np.full((NENV, 2), -3, F), force_max=np.array([3, np.nan], F))),
    ('pd_sync_graph', dict(force_min=np.full((1, 3), -4, F), force_max=np.full((NENV, 1), 4, F))),
    ('pd_task_subspace', dict(force_min=np.full((NENV, 6), -8, F), force_max=F(np.nan))),
    ('pose_implicit_pd', dict(force_max=np.full((NENV, 6), 8, F))),
    ('pd_trajectory_clock', dict(force_min=np.full((NENV, 1), -5, F))),
    ('pd_bimanual', dict(weight=np.full((NENV, 2), .5, F), offset=np.zeros((NENV, 2, 3), F),
                         endpoint_enabled=np.ones((1, 2)), force_max=np.full((NENV, 2, 6), 10, F))),
    ('pd_coupled_antiwindup', dict(backcalc=np.full(NENV, 1.5, F), weight=np.ones((NENV, 3), F),
                                   force_min=np.full((NENV, 3), -2, F))),
]


@functools.cache
def sim(kind):
    """The Sim of the member's step test, for its model, number of environments and dtype."""
    return third.MAKERS[kind](actuation.Options())


def check(name, constants):
    kind, _ = GOOD[name]
    module = importlib.import_module(f'neuron_sim.actuation.wiring.{name}')
    built = sim(kind)
    module.check(built._model, constants, **chain.check_arguments(module.check, built.nenv, built.dtype))


@pytest.mark.parametrize('name', MEMBERS)
def test_takes_the_environment_count(name):
    """Every one of the seven checks gets the Sim's number of environments, so an environment axis is checked."""
    module = importlib.import_module(f'neuron_sim.actuation.wiring.{name}')
    assert 'nenv' in chain.check_arguments(module.check, NENV, np.float32)


@pytest.mark.parametrize(('name', 'change', 'words'), BAD,
                         ids=[f'{name}-{"-".join(change)}' for name, change, _ in BAD])
def test_refuses_a_constant_of_the_wrong_shape_at_attach(name, change, words):
    with pytest.raises(OptionsError, match=name) as error:
        check(name, {**GOOD[name][1], **change})
    assert words in str(error.value)


@pytest.mark.parametrize(('name', 'change'), ACCEPTED, ids=[name for name, _ in ACCEPTED])
def test_accepts_the_shapes_its_reference_takes(name, change):
    check(name, {**GOOD[name][1], **change})


def stopping_envelope(device):
    """pd_stopping_envelope with one force limit too many, refused before at the step on every device."""
    name = 'pd_stopping_envelope'
    constants = {**GOOD[name][1], 'force_min': np.full(3, -3, F)}
    case(law(name, joint_inputs(name, enabled=True), **constants), device)


def coupled_antiwindup(device):
    """pd_coupled_antiwindup with two weights for three actuators, refused before at the step on every device."""
    name = 'pd_coupled_antiwindup'
    constants = {**GOOD[name][1], 'weight': np.array([1, 2], F)}
    case(law(name, joint_inputs(name), **constants), device)


CASES = {stopping_envelope: f'pd_stopping_envelope constant force_min {BROADCAST} (2,), got shape (3,)',
         coupled_antiwindup: f'pd_coupled_antiwindup constant weight {BROADCAST} (3,), got shape (2,)'}


def refusal(attach, device):
    with pytest.raises(OptionsError) as caught:
        attach(device)
    return str(caught.value)


@pytest.mark.parametrize('attach', CASES, ids=lambda attach: attach.__name__)
def test_refused_at_attach_on_cpu(attach):
    assert CASES[attach] in refusal(attach, 'cpu')


@pytest.mark.simulator
@pytest.mark.parametrize('attach', CASES, ids=lambda attach: attach.__name__)
def test_the_same_refusal_on_the_simulator_and_trainium(attach):
    from tests.support.simulated_trainium import trainium

    message = refusal(attach, 'cpu')
    assert refusal(attach, 'simulator') == message
    with trainium():
        assert refusal(attach, 'trn') == message
