"""Fifty steps of synchronous PBD constraint operators on Trainium: tests/pbd/core/test_pbd_term_trajectory.py's
simulator test with every kernel launch of the operators on the chip (the averaged distance advance between them
stays on the cpu)."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.pbd.core.test_pbd_term_trajectory'))
