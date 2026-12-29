"""The PBD glue that built its input records from the reference role (2026-12-28 wiring audit), with every launch on
the NeuronCore: the simulator cases of ``tests.pbd.wiring.test_wiring_on_device`` (ten terms and advance variants
through ``ops.run``, and the port-only ``pbd_multirate`` advance launched with ``ops.launch``).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.pbd.wiring.test_wiring_on_device'))
