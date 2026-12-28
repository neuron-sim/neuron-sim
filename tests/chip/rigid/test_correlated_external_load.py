"""Trainium: correlated random external loads with transported history, step by step against the NumPy reference with
the simulator test's bounds."""

import pytest

from tests.rigid.loads import test_correlated_external_load as simulated
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

RESTATED = 'restated below with the launch count of every frame'
globals().update(rerun(simulated, exclude={
    'test_unselected_history': RESTATED, 'test_kernel_silent_slots': RESTATED, 'test_switching_variable_steps': RESTATED,
    'test_partial_reset_invalid': RESTATED, 'test_mixed_tail': RESTATED, 'test_overlapping_eccentric_slots': RESTATED,
    'test_three_groups_and_wide_targets': RESTATED, 'test_tiny_and_long_intervals': RESTATED,
}))


@pytest.fixture
def counted():
    from neuron_sim.rigid.loads.correlated_external_load import kernel as device

    def on_chip(**case):
        model, data = device.bind(**case)
        kernel = device.build(model)
        with launched() as block:
            result = kernel.simulate(data)
        assert block.launches == (data.nenv + 127) // 128
        return result.load, device.LoadHistory(result.common, result.independent)

    return on_chip


def test_unselected_history(counted):
    simulated.test_unselected_history(counted)


@pytest.mark.parametrize('target', [None, 0, -3, 4])
def test_kernel_silent_slots(counted, target):
    simulated.test_kernel_silent_slots(counted, target)


def test_switching_variable_steps(counted):
    simulated.test_switching_variable_steps(counted)


@pytest.mark.parametrize('paused', [False, True])
def test_partial_reset_invalid(counted, paused):
    simulated.test_partial_reset_invalid(counted, paused)


def test_mixed_tail(counted):
    simulated.test_mixed_tail(counted)


def test_overlapping_eccentric_slots(counted):
    simulated.test_overlapping_eccentric_slots(counted)


def test_three_groups_and_wide_targets(counted):
    simulated.test_three_groups_and_wide_targets(counted)


def test_tiny_and_long_intervals(counted):
    simulated.test_tiny_and_long_intervals(counted)


def test_load_term_on_chip():
    """The simulator test of the rigid load term (kernel entry and the kernel's LoadHistory, no NumPy reference,
    the cpu term's load and history within 16 float32 eps of 1 + |value|) with every launch on the NeuronCore."""
    from tests.rigid.wiring import test_correlated_external_load as term

    with launched() as block:
        term.test_correlated_external_load_term_on_simulator()
    assert block.launches >= 1, block.launches
