"""Trainium: the face-pair manifold geometry of two convex faces, checked as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.convex_ccd.test_convex_face_pair'))
