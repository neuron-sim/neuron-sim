"""surface_triangle_deformation on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_rerun.py).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.cloth.core.test_surface_triangle_deformation'))
