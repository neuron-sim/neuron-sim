"""loop_sleep_transition on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the
core; and the solver topic's wiring of the operator (tests.solver.wiring.test_loop_sleep_transition) with its launches
there."""

import pytest

from tests.solver.wiring import test_loop_sleep_transition as wiring
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.sleep.test_loop_sleep_transition', exclude={
    'test_invalid_input': 'the inputs are refused before any launch',
}))


def test_wiring_on_chip():
    """The wiring's simulator test (the kernel built on a simulator Sim, no NumPy reference call, the cpu
    Sim's values within 16 float32 eps of 1 + |value|, integers and flags equal) with every launch on the
    NeuronCore."""
    with launched() as block:
        wiring.test_loop_sleep_transition_on_simulator()
    assert block.launches >= 1, block.launches
