"""sph_viscoelastic_history on Trainium: the simulator kernel cases of tests/sph/core/test_sph_viscoelastic_history.py, launched on the chip.

Each case checks the downloaded outputs against the reference with the simulator case's own assertions and
tolerances; see tests/support/chip_rerun.py.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sph.core.test_sph_viscoelastic_history'))
