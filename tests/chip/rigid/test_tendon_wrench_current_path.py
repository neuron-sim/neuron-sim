"""Trainium: tendon body wrenches along the current path, forward and reverse, checked as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.rigid.tendons.test_current_path'))
