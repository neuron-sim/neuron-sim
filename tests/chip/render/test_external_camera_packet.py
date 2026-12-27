"""Batched, column-vector camera transforms for external renderers on Trainium.

The simulator cases of tests/render/export/test_external_camera_packet.py, launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.export.test_external_camera_packet'))
