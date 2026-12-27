"""Trainium: body wrenches of two tendons sharing a path, against MuJoCo C as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.rigid.tendons.test_two_tendon_wrenches'))
