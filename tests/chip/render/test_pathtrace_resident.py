"""The resident path tracer on a NeuronCore: the simulator cases of tests/render/pathtrace/test_pathtrace_resident.py
launched there.

Scenes, settings and comparisons (tolerances included) are those of the simulator tests; see
tests/support/chip_rerun.py for how the launches reach the device.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.pathtrace.test_pathtrace_resident'))
