"""The attach-time shape checks of seven PD laws on device "trainium": the cases of
tests/actuation/wiring/test_attach_shape_checks.py, refused at ``Sim.attach`` with the cpu message.

Written before a chip run: these cases have not run on a NeuronCore yet.
"""

import pytest

from tests.actuation.wiring.test_attach_shape_checks import CASES, refusal

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('attach', CASES, ids=lambda attach: attach.__name__)
def test_the_same_refusal_on_trainium(attach):
    assert refusal(attach, 'trainium') == refusal(attach, 'cpu')
