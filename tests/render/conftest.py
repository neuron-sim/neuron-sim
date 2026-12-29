"""Every render test traces its kernels with ``tests.support.ordered_regions``: a compiled loop or branch inside
``nl.no_reorder()``, which the simulator runs but the trn2 compiler refuses, fails the test on the host (the
raster's run-time overflow-replay branch, chip day r2, 2026-12-29)."""
import pytest

from tests.support.ordered_regions import refuse_dynamic_control_flow


@pytest.fixture(autouse=True)
def _ordered_regions():
    with refuse_dynamic_control_flow():
        yield
