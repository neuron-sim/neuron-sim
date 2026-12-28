"""Trainium: scheduled disturbance events in moving body frames, frame by frame against the NumPy reference with the
simulator test's checks."""

import pytest

from tests.rigid.loads import test_disturbance_event as simulated
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

RESTATED = 'restated below with one launch on the core per frame'
globals().update(rerun(simulated, exclude={
    'test_events': RESTATED, 'test_feedback': RESTATED, 'test_grouped_tail': RESTATED,
}))


def _on_chip(kernel, args):
    with launched() as block:
        outputs = kernel.simulate_batch(*args)
    assert block.launches == 1
    return outputs


@pytest.mark.parametrize('scenario', simulated.SCENARIOS)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_events(nenv, scenario):
    simulated._run(_on_chip, nenv, scenario)


def test_feedback():
    simulated._sequence(_on_chip)


def test_grouped_tail():
    simulated._run(_on_chip, 257, 'moving', group=2)


def test_term_on_chip():
    """The simulator test of the before term (one kernel build, no NumPy reference, three steps matching cpu, the
    load within 16 float32 eps of 1 + |value| of the reference on the entry state) with every launch on the
    NeuronCore."""
    from tests.rigid.wiring import test_disturbance_event as term

    with launched() as block:
        term.test_disturbance_event_term_on_simulator()
    assert block.launches >= 4, block.launches
