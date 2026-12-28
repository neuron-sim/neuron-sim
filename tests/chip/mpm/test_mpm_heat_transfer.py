"""The simulator kernel cases of mpm_heat_transfer, launched on the NeuronCore, and the mpm topic's after term
(``Options(terms=(ops.Use('mpm_heat_transfer', ...),))``) with its launch there.

test_transfer's 'subnormal' case included: a capacity at or below the smallest normal float32 is empty
(mpm_grid_update.static.held).
"""

import pytest

from tests.mpm.wiring import test_mpm_heat_transfer as term
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.thermal.test_mpm_heat_transfer'))


def test_after_term_on_chip():
    """The simulator test of the after term (one kernel build per step, no NumPy reference, the particle
    temperature of the reference on the same stencil within 16 float32 eps of 1 + |value|) with every launch on the
    NeuronCore."""
    with launched() as block:
        term.test_mpm_heat_transfer_after_term_on_simulator()
    assert block.launches >= 1, block.launches
