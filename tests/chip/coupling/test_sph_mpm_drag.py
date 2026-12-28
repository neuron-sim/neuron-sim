"""sph_mpm_drag on a NeuronCore: the simulator cases of test_sph_mpm_drag.py launched there, and the
coupled step of the joined mpm-sph link with the term.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator tests; see
tests/support/chip_rerun.py for how the launches reach the device.

Includes the subnormal cases of 2026-12-28 (``mpm_grid_update.static.held``): test_drag cases 'subnormal' and
'subnormal_particle' (a particle mass at or below the smallest normal float32).
"""

import pytest

from tests.coupling.wiring import test_sph_mpm_drag as coupled
from tests.support.chip_rerun import launched, rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.coupling.deformable.test_sph_mpm_drag'))


def test_coupled_step():
    """The simulator test of the joined mpm-sph link (one call of the row, then the coupled steps, against the same
    scene on cpu) with every launch, the term's and the topics', on the NeuronCore."""
    with launched():
        coupled.test_sph_mpm_drag_on_simulator()
