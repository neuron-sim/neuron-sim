"""Trainium: the render selections a host pass composes (lighting inserts, texture lookups, clip, multisampling, the
environment_light term) on a NeuronCore, with the state resident.

Each case of tests/render/wiring/test_host_passes_trainium.py steps on device "trainium" (``compare`` with
``exact=False``): the pass with the selection runs on the host between the resident passes, the operators inside
launch their kernels on the core and match their references within the operators' kernel-test bound, and the
published images match the simulator's within the same bound.

Written before a chip run: none of these cases has run on a NeuronCore yet.
"""

import pytest

from tests.render.wiring.test_host_passes_trainium import CASES, compare

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case', CASES)
def test_host_pass_on_trainium(case):
    compare(case, 'trn', exact=False)
