"""Trainium: the capsule-ellipsoid distance and contact frame, emitted into the seven-family dispatch, against MuJoCo C
and the NumPy reference as in the dispatch's simulator test. Only the capsule-ellipsoid family emits it; the other
families run in tests/chip/contact/test_seven_family_dispatch.py."""

import pytest

from tests.contact.narrowphase.test_seven_family_dispatch import CASES
from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

OTHER = 'another family: it does not emit capsule_ellipsoid_frame; it runs in test_seven_family_dispatch'

globals().update(rerun('tests.contact.narrowphase.test_seven_family_dispatch', exclude={
    'test_legacy': OTHER,
    'test_lost_candidate': 'the capsule-cylinder family with a dropped candidate; it runs in test_seven_family_dispatch',
    **{f'test_native[nki-{nenv}-{family}]': OTHER for nenv in (1, 3, 129) for family in CASES
       if family != 'capsule_ellipsoid'},
}))
