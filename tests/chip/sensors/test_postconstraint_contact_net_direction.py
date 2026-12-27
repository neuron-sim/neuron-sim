"""postconstraint_contact_net_direction on a NeuronCore: the simulator cases, each kernel launch on the device."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.contact.test_postconstraint_contact_net_direction'))
