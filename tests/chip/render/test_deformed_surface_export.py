"""Expand deformed nodes into a triangle list with smooth normals and split tangent frames, on Trainium.

The simulator cases of tests/render/export/test_deformed_surface_export.py, launched on a NeuronCore.
``test_export`` counts its ``nki.simulate`` calls, which on the chip are the launches on the core.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.export.test_deformed_surface_export'))
