"""Calibrated cameras (two focal lengths, a principal point) in the camera lens model, on Trainium.

The simulator cases of tests/render/core/test_camera_lens_calibrated.py (the kernel's rays and projections against
the reference and MuJoCo's frustum, the closed sensor edges of an off-centre axis) launched on a NeuronCore.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.core.test_camera_lens_calibrated'))
