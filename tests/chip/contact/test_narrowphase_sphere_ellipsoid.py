"""Trainium: the ellipsoid pair margins (sphere-ellipsoid near-surface EPA, capsule-ellipsoid margin, refused
ellipsoid pair margin) against the NumPy reference and MuJoCo C, with the simulator tests' checks, every launch on
the NeuronCore.

Known failure on trn2 (2026-12-27), so the operator stays 'simulator': at both margins the EPA contact of the
second environment comes back with cand_frame[1, 0, 1] (normal, y) = -0.0106071 and cand_frame[1, 1, 2] =
-0.0106068 against the reference's -0.0106277 and -0.0106274: 2.0644e-5 off where the check allows 2e-5. The
first environment's frame agrees to 2e-6; depth and position pass in both. Both margin cases are skipped here with
this reason.

Known failure on trn2 (2026-12-27), so narrowphase_capsule_ellipsoid is at 'simulator' too: the capsule-ellipsoid
margin case gives cand_pos[1, 1] = 0.0049659 against the reference's 0.0049947, 2.88e-5 off where the check allows
2e-5 (same on a second run). The case is skipped here with this reason.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

_EPA_FRAME = ('known trn2 failure, operator stays simulator: the second environment\'s EPA contact frame is '
              '2.0644e-5 off the reference (cand_frame[1, 0, 1] -0.0106071 against -0.0106277) where the check '
              'allows 2e-5')

_CAPSULE_POS = ('known trn2 failure, narrowphase_capsule_ellipsoid stays simulator: cand_pos[1, 1] 0.0049659 against '
                '0.0049947, 2.88e-5 off where the check allows 2e-5')

globals().update(rerun('tests.contact.narrowphase.test_ellipsoid_pair_margin', exclude={
    'test_sphere_center_near_ellipsoid_surface_on_the_simulator[0.0]': _EPA_FRAME,
    'test_sphere_center_near_ellipsoid_surface_on_the_simulator[0.02]': _EPA_FRAME,
    'test_capsule_ellipsoid_margin_on_the_simulator': _CAPSULE_POS,
}))
