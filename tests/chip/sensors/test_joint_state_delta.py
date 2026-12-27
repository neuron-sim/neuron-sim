"""joint_state_delta on a NeuronCore: the simulator cases, each kernel launch on the device.

The velocity divides by the duration with the correctly rounded reciprocal and one residual correction
(``emit_div_rounded``), so ``test_nki_single_hinge``'s -14 / 2 reads -7 exactly on trn2, as in the simulator.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.observation.test_joint_state_delta'))
