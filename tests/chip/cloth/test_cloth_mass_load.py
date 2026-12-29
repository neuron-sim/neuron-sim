"""cloth_mass_load on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_rerun.py).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

# The host-side checks below count compiles, device copies and the records of wiring_device.routed through the
# in-memory trainium runtime (tests/support/simulated_trainium.py); on the chip its launches would be routed to the
# core and the counts would not be the ones they assert. The term's real launch on the core is
# tests/chip/api/test_trainium_materials.py::test_cloth_with_weight_on_trainium.
HOST_SIDE = 'counts the host side of the in-memory trainium runtime; the chip launch is test_trainium_materials'
globals().update(rerun('tests.cloth.loads.test_cloth_mass_load', exclude={
    'test_weight_term_compiles_once_on_trainium': HOST_SIDE,
    'test_routed_sees_the_device_launch_of_a_kept_kernel': HOST_SIDE,
    'test_a_cloth_field_read_copies_that_field_only_on_trainium': HOST_SIDE,
}))
