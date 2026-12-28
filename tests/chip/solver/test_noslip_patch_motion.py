"""noslip_patch_motion on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core,
and the NoSlip variant Options(noslip="patch_motion") of a simulator Sim with its kernel launches there."""

import pytest

from tests.solver.wiring import test_noslip_patch_motion as variant
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.solver.noslip.test_noslip_patch_motion'))


def test_variant_on_chip():
    """The simulator test of the variant (the kernel entry of noslip_patch_motion per step, never its NumPy reference, every
    output within 16 float32 eps of 1 + |reference| on the same inputs) with every launch on the NeuronCore."""
    with launched() as block:
        variant.test_noslip_patch_motion_on_simulator()
    assert block.launches >= 1, block.launches
