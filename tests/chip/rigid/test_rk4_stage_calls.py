"""Trainium: the RK4 stage reads and increments of one stage call, against MuJoCo C as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.rigid.integrators.test_rk4_stage_calls'))
