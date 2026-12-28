"""The cloth terms and step variants that run their operators on the Sim's device (2026-12-28 wiring audit), with
every launch on the NeuronCore: the simulator cases of ``tests.cloth.wiring.test_wiring_on_device`` (39 operators
through ``ops.run``: the kernel builds, no NumPy reference call, the result is the kernel's and agrees with the
reference; ``cloth_seam_vent`` built per slot topology and launched with ``ops.launch``).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.cloth.wiring.test_wiring_on_device'))
