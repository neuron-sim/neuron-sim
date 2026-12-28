"""sph_enthalpy_phase on Trainium: the simulator kernel cases of tests/sph/transport/test_sph_enthalpy_phase.py, launched on the chip.

Each case checks the downloaded outputs against the reference with the simulator case's own assertions and
tolerances; see tests/support/chip_rerun.py. Includes test_nki case 'subnormal' (2026-12-28,
``mpm_grid_update.static.held``): a heat capacity at or below the smallest normal float32 has no reciprocal.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sph.transport.test_sph_enthalpy_phase'))
