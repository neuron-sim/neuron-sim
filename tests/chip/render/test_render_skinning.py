"""Linear blend skinning of an external bind mesh from current rigid body poses on Trainium.

The simulator cases of tests/render/export/test_render_skinning.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.export.test_render_skinning'))
