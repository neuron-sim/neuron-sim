"""drive_mutual_inductance on a NeuronCore: the simulator cases of tests/actuation/drives/test_drive_mutual_inductance.py with every kernel
launch on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.actuation.drives.test_drive_mutual_inductance'))
