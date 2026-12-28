"""tgs_polynomial_joint on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.wiring import test_tgs_polynomial_joint as wiring
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.tgs.test_tgs_polynomial_joint'))


def test_tgs_polynomial_joint_on_simulator_on_chip():
    """The simulator test of the before term tgs_polynomial_joint in a TGS Sim, every launch on the NeuronCore: its
    kernels build and launch, no NumPy reference runs, and the steps match the cpu Sim within the bound of the
    kernel tests."""
    with launched() as block:
        wiring.test_tgs_polynomial_joint_on_simulator()
    assert block.launches >= 1, block.launches
