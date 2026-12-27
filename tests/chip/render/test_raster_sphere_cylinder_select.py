"""Select the nearest sphere or cylinder hit on one world-space pixel ray per lane, on Trainium.

The simulator cases of tests/render/core/test_raster_sphere_cylinder_select.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.core.test_raster_sphere_cylinder_select'))
