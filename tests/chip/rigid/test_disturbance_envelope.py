"""Trainium: shaped disturbance envelopes in moving frames over step sequences, pulses, inactive slots and cancellation,
against the NumPy reference with the simulator test's checks."""

import pytest

from tests.rigid.loads import test_disturbance_envelope as simulated
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

RESTATED = 'restated below with the launch count of every frame'
globals().update(rerun(simulated, exclude={
    'test_sequence': RESTATED, 'test_grouped_tail': RESTATED, 'test_pulse': RESTATED, 'test_inactive': RESTATED,
    'test_cancel_large_load': RESTATED,
}))


def _on_chip(kernel, data):
    with launched() as block:
        result = kernel.simulate(data)
    assert block.launches == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    return result


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('linear', [False, True])
def test_sequence(nenv, linear):
    simulated.sequence(_on_chip, nenv, linear)


def test_grouped_tail():
    simulated.sequence(_on_chip, 257, True, 2)


@pytest.mark.parametrize(('gains', 'expected'), simulated.PULSES)
def test_pulse(gains, expected):
    simulated.pulse(_on_chip, gains, expected)


@pytest.mark.parametrize('slots', [0, 7])
def test_inactive(slots):
    simulated.inactive(_on_chip, slots)


def test_cancel_large_load():
    simulated.cancel(_on_chip)


def test_load_term_on_chip():
    """The simulator test of the rigid load term (kernel entry and the kernel's DisturbanceHistory, no NumPy
    reference, the cpu term's load within 16 float32 eps of 1 + |value|) with every launch on the NeuronCore."""
    from tests.rigid.wiring import test_disturbance_envelope as term

    with launched() as block:
        term.test_disturbance_envelope_term_on_simulator()
    assert block.launches >= 1, block.launches
