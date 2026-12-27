"""pbd_vector_angle_limits on Trainium: its simulator tests with every kernel launch on the chip."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.pbd.shape.test_pbd_vector_angle_limits'))
