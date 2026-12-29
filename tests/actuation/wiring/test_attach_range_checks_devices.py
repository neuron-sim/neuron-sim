"""The attach-time constant checks of the actuation members give one refusal on every device.

Before 2026-12-29 these constants attached and the first step refused them, on cpu in the NumPy reference and on the
simulator and trainium in the kernel's bind, each with its own message. Now ``Sim.attach`` refuses them with the
same ``OptionsError`` on cpu, the simulator and trainium (launches in the NKI simulator,
tests/support/simulated_trainium.py); tests/chip/actuation/test_attach_range_checks.py runs the trainium cases on
a NeuronCore.
"""

import numpy as np
import pytest

from neuron_sim import actuation, ops
from neuron_sim.errors import OptionsError
from tests.actuation.wiring.test_attach_range_checks_a import GOOD
from tests.actuation.wiring.test_drive_lag import case
from tests.actuation.wiring.test_implicit_pd import joint_inputs, law

F = np.float32


def drive_lag(device):
    """drive_lag with a negative rise time: the reference and the kernel's bind both refused it at the step."""
    constants = {**GOOD['drive_lag'][1], 'tau_rise': F(-.05)}
    case(actuation.Options(drive=ops.Use('drive_lag', **constants)), device)


def pd_gain_transition(device):
    """pd_gain_transition with force_min above force_max, refused at the step by the reference and the kernel."""
    name = 'pd_gain_transition'
    case(law(name, joint_inputs(name), force_min=F(4), force_max=F(3)), device)


CASES = {drive_lag: 'drive_lag constant tau_rise must be finite and nonnegative',
         pd_gain_transition: 'pd_gain_transition constants must satisfy force_min <= force_max'}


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
