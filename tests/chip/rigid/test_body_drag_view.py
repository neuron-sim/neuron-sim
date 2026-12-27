"""Trainium: per-body drag, torque and power from body-fixed flow points, checked as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.rigid.loads.test_body_drag_view'))
