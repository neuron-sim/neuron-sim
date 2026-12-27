"""Trainium: RK4 midpoint positions of the third stage, against MuJoCo C as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.rigid.integrators.test_rk4_stage3_position'))
