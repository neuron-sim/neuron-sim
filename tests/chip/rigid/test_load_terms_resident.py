"""Trainium: the rigid load terms on a NeuronCore, with the state resident on the device.

Each term of tests/rigid/wiring/test_load_terms_trainium.py steps on device "trainium" next to the same Sim on cpu
(``compare``): the term takes the bodies from the kinematics, centre-of-mass and com_vel passes of the step run on
the resident batch into scratch storage, and after every step its history and the stepped state are those of cpu
within the bounds of the simulator test. ``noninertial_frame_load`` also runs next to body records.

Written before a chip run: none of these cases has run on a NeuronCore yet.
"""

import pytest

from tests.rigid.wiring.test_load_terms_trainium import CASES, compare

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('name', sorted(CASES))
def test_load_term_on_trainium(name):
    compare(name, 'trainium')


def test_load_term_with_body_records_on_trainium():
    compare('noninertial_frame_load', 'trainium', records=True)
