"""joint_state_delta on a NeuronCore: the simulator cases, each kernel launch on the device.

The operator stays at status simulator: ``test_nki_single_hinge`` asks for -14 / 2 == -7 exactly, and on trn2 the
velocity comes out -6.9999995 (1 ulp; the divide is a refined reciprocal, and a second refinement step gave the same
value). The cases below, with the simulator tests' float32 bounds, pass on the chip.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.observation.test_joint_state_delta', exclude={
    'test_nki_single_hinge': 'asks for -14 / 2 == -7 exactly; trn2 gives -6.9999995 (1 ulp, refined reciprocal)',
}))
