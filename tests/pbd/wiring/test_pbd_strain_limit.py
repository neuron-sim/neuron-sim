"""pbd_strain_limit as an after term: edges 0-2 and 2-3 limited to 10 percent compression and stretch.

After the plain step the edges are about 1.06 and 2.13 long: rest lengths 1.25 and 1.75 put the first
below its compression limit and the second above its stretch limit."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants

CONSTANTS = dict(rest_length=np.tile([[1.25, 1.75]], (2, 1)), compression=np.full((2, 2), .1),
                 stretch=np.full((2, 2), .1), endpoints=np.array([[0, 2], [2, 3]]),
                 constraint_valid=np.ones((2, 2), bool), iterations=3)


def test_pbd_strain_limit_term():
    check_continued('pbd_strain_limit', CONSTANTS)


def test_pbd_strain_limit_constants():
    check_missing_constants('pbd_strain_limit', CONSTANTS)
