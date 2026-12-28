"""pgs_patch_transfer on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.wiring import test_pgs_patch_transfer as wiring
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.pgs.test_pgs_patch_transfer'))


def test_variant_on_chip():
    """The simulator test of the PGS solve variant (kernels of pgs_patch_transfer built and launched, no NumPy
    reference, every launch within the kernel tests' bounds of the references on the same inputs) with every launch
    on the NeuronCore."""
    with launched() as block:
        wiring.test_pgs_patch_transfer_on_simulator()
    assert block.launches >= 2, block.launches
