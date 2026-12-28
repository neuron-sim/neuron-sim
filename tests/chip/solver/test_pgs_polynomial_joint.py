"""pgs_polynomial_joint on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.wiring import test_pgs_polynomial_joint as glue
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.pgs.test_pgs_polynomial_joint'))


def test_rows_on_chip():
    """The simulator test of the row-family hook (the pgs_polynomial_joint kernel built and launched, its NumPy
    reference never run, the result the reference's within the kernel tests' bound) with every launch on the
    NeuronCore."""
    with launched() as block:
        glue.test_pgs_polynomial_joint_rows_on_simulator()
    assert block.launches >= 1, block.launches
