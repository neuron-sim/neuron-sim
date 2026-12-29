"""The cable glue that ran ``cable_frame_transport``'s reference at run time (2026-12-28 wiring audit), with every
launch on the NeuronCore: the simulator case of ``tests.cable.wiring.test_wiring_on_device`` (the directors of
``sim.query('cable_bend_twist', ...)`` on a cable without ``cable_material``).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.cable.wiring.test_wiring_on_device'))
