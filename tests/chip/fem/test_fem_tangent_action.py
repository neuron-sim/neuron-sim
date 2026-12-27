"""fem_tangent_action on the NeuronCore: the simulator cases against the reference, with the simulator tolerances.

The simulator tests count their launches through ``nki.simulate``; here those are the launches on the core.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.fem.material.test_fem_tangent_action'))
