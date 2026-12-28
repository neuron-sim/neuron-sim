"""The SPH terms, queries and tools that run their operators on the Sim's device (2026-12-28), with every launch on
the NeuronCore: the simulator cases of ``tests.sph.wiring.test_wiring_on_device`` (the glue's operators build or
launch their kernels, never call their NumPy references, and their results are the kernels' and agree with the
references within the operators' kernel-test bounds).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.sph.wiring.test_wiring_on_device'))
