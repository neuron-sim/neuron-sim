"""Trainium: the RK4 step with contact commits qpos, qvel and the fourth-stage acceleration as the next warmstart,
checked against MuJoCo C and the NumPy reference with the simulator test's tolerances."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.rigid.integrators.test_rk4_warmstart_commit'))
