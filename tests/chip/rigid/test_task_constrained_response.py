"""Trainium: free and constrained task-space response through active constraint rows, against the NumPy reference with
the simulator test's bounds."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.rigid.loads.test_task_constrained_response'))
