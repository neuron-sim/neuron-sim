"""The simulator kernel cases of mpm_affine_transfer, launched on the NeuronCore, and the kernels the transfer
``Options(transfer='mpm_affine_transfer')`` launches from the host advance.

Includes the subnormal cases of 2026-12-28 (``mpm_grid_update.static.held``): test_transfer case 'subnormal' (a node
of mass below 2**-131 kg).
"""

import pytest

from tests.mpm.wiring import test_mpm_affine_transfer as transfer
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.core.test_mpm_affine_transfer'))


def test_advance_launches_on_chip():
    """The host advance with the transfer's deposit and fit kernels launched on the NeuronCore
    (``tests.mpm.wiring.test_mpm_affine_transfer.launch_advance('trn')``; attach takes the host advance on cpu and
    simulator only): two builds, no NumPy reference, results within 16 float32 eps of 1 + |value| of the
    references."""
    with launched() as block:
        transfer.launch_advance('trn')
    assert block.launches >= 2, block.launches
