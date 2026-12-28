"""The simulator kernel cases of mpm_directional_heat, launched on the NeuronCore, and the mpm topic's after term
(``Options(terms=(ops.Use('mpm_directional_heat', ...),))``) with its launches there.

test_nki_subnormal_node_capacity included: a capacity at or below the smallest normal float32 is empty
(mpm_grid_update.static.held) and left out of the conduction stencil of the conducting particle that
reaches it.
"""

import pytest

from tests.mpm.wiring import test_mpm_directional_heat as term
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.thermal.test_mpm_directional_heat'))


def test_after_term_on_chip():
    """The simulator test of the after term (one build each of the mpm_heat_transfer and mpm_directional_heat
    kernels per step, no NumPy reference, the particle temperature of the references on the same stencil within 16
    float32 eps of 1 + |value|) with every launch on the NeuronCore: both kernels launch."""
    with launched() as block:
        term.test_mpm_directional_heat_after_term_on_simulator()
    assert block.launches >= 2, block.launches
