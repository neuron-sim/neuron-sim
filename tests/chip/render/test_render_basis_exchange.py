"""Exchange the world units and axes of a batched external-renderer frame on Trainium.

The simulator cases of tests/render/export/test_render_basis_exchange.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.export.test_render_basis_exchange'))
