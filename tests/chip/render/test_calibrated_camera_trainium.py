"""The reviewer's calibrated-camera scene drawn by a ``device="trainium"`` Sim on a NeuronCore.

With ``focalpixel="60 60"`` and ``"120 60"`` the ``camprojection`` pixel of the sphere's centre is the middle of
the drawn sphere on the full 128 x 96 image, and the image is the cpu device's (tests/render/core/
test_raster_calibrated_camera.py checks the same on cpu, the simulator and the simulated trainium runtime).
"""

import numpy as np
import pytest

from tests.render.core.test_raster_calibrated_camera import check_keypoints_on_the_sphere

pytestmark = pytest.mark.chip


def test_reviewed_scene_on_trainium():
    masks = check_keypoints_on_the_sphere('trainium')
    expected = check_keypoints_on_the_sphere('cpu')
    for fx, mask in masks.items():
        np.testing.assert_array_equal(mask, expected[fx])
