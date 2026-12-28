"""Trainium: per-environment body centre-of-mass overrides in the com_pos segment, against MuJoCo C and the NumPy
reference as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.rigid.core.test_body_override_com_pos'))
