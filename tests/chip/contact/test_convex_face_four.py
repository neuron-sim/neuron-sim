"""Trainium: the four-point face manifold selected from a contour, checked against the source records and the face
reference as in the simulator test."""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.contact.convex_ccd.test_convex_face_four'))
