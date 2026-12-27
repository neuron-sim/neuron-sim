"""Per-camera conservative bounding box culling with stable packing of visible instances on Trainium.

The simulator cases of tests/render/export/test_render_visibility.py, launched on a NeuronCore. Its ``run`` fixture
counts its ``nki.simulate`` calls, which on the chip are the launches on the core.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.export.test_render_visibility'))
