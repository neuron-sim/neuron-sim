"""Trainium: task-space effective mass and generalized response from the factored mass matrix, against the NumPy
reference with the simulator test's bounds."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.rigid.loads.test_task_effective_mass'))
