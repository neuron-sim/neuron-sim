"""contact_geometry_unreduced on a NeuronCore: the simulator cases, each kernel launch on the device."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sensors.contact.test_contact_geometry_unreduced'))
