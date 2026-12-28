"""pgs_coupled_sweep on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.wiring import test_pgs_coupled_sweep as glue
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.pgs.test_pgs_coupled_sweep', exclude={
    'test_kernel_invalid_schedule': 'build refuses the schedule before any launch',
}))


def test_rows_on_chip():
    """The simulator test of the row-family hook (the pgs_coupled_sweep kernel built and launched, its NumPy
    reference never run, the result the reference's within the kernel tests' bound) with every launch on the
    NeuronCore."""
    with launched() as block:
        glue.test_pgs_coupled_sweep_rows_on_simulator()
    assert block.launches >= 1, block.launches
