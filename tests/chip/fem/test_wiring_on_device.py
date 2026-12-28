"""The FEM wiring that launches its operators on the Sim's device (2026-12-28 wiring audit), with every launch on the
NeuronCore: the simulator cases of ``tests.fem.wiring.test_wiring_on_device`` (``fem_stress_recovery``'s
``fem_green_strain`` and ``fem_stvk_stress``, and the port-only ``fem_linear_implicit`` advance option launched with
``ops.launch``).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.fem.wiring.test_wiring_on_device'))
