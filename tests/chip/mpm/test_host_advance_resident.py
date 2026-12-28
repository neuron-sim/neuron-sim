"""Trainium: the host MPM advance (a stage selected in ``ns.mpm.Options``) on a NeuronCore, with the state resident.

Each stage of tests/mpm/wiring/test_host_advance_trainium.py steps on device "trainium" next to the same scene on
cpu (``compare`` with ``reference='cpu'``): the advance runs on the host between the resident segments, its stages
launch their kernels on the core, the frame goes through the resident batch, and after the first step it matches cpu
within the bounds of the simulator tests; the default sub-stages never call their references.

Written before a chip run: none of these cases has run on a NeuronCore yet.
"""

import pytest

from tests.mpm.wiring.test_host_advance_trainium import STAGES, compare

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('name', STAGES)
def test_host_advance_on_trainium(name):
    compare(name, 'trainium', reference='cpu')
