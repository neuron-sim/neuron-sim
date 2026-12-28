"""sleep_after_noslip on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core,
and Sleep(source="noslip") of a simulator Sim with its kernel launch there."""

import pytest

from tests.solver.wiring import test_sleep_after_noslip as variant
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.sleep.test_sleep_after_noslip'))


def test_variant_on_chip():
    """The simulator test of Sleep(source="noslip") (one build and launch of the sleep_after_noslip kernel per step,
    never its NumPy reference, the kernel tests' checks against the reference on the same ports) with every launch
    on the NeuronCore."""
    with launched() as block:
        variant.test_sleep_after_noslip_on_simulator()
    assert block.launches >= 1, block.launches
