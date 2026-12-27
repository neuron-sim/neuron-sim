"""pbd_material_anchor_path on Trainium: its simulator tests with every kernel launch on the chip."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.pbd.boundary.test_pbd_material_anchor_path'))
