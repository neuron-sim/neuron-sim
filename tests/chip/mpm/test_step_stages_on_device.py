"""The host-advance stages that launch their operator on the Sim's device (2026-12-28), with every launch on the
NeuronCore: the simulator cases of ``tests.mpm.wiring.test_step_stages_on_device`` (the kernel builds, no NumPy
reference call, a finite frame). Attach takes the host advance on cpu and simulator only, so the Sim is the
simulator's and only the launches move to the chip.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.wiring.test_step_stages_on_device'))
