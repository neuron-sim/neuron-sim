"""Calibrated cameras (two focal lengths, a principal point) in the raster camera, the path tracer and
screen_occlusion, on Trainium.

The simulator cases of tests/render/core/test_raster_calibrated_camera.py launched on a NeuronCore. The reviewer's
scene drawn by a ``device="trainium"`` Sim is tests/chip/render/test_calibrated_camera_trainium.py.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.core.test_raster_calibrated_camera', exclude={
    'test_projected_centre_lands_on_the_sphere_on_trainium':
        'runs the trainium Sim in the NKI simulator (tests/support/simulated_trainium.py); '
        'tests/chip/render/test_calibrated_camera_trainium.py draws that scene on the NeuronCore',
    'test_path_tracer_and_occlusion_on_trainium':
        'runs the trainium Sim in the NKI simulator (tests/support/simulated_trainium.py); '
        'tests/chip/render/test_calibrated_camera_trainium.py path traces and occludes on the NeuronCore',
}))
