"""The simulator kernel cases of mpm_periodic_transfer, launched on the NeuronCore.

A particle that ends within rounding of a periodic seam may land on either side of it on the chip and in the
reference; the unit's comparison reads it at the reference's image (``_seam_shift`` there has the numbers measured
on trn2), and its ``seams`` case puts particles at rest on, one ulp beside and several periods out of every face, where
the chip, the NKI simulator and the reference wrap bit for bit alike, with crossing counts alike, also with spacings
that are not float32 numbers (``tenths`` 0.1, 0.3, 0.7 and ``odd`` 0.2, 0.6, 1.3).

The ``subnormal_node_mass`` cases give nodes subnormal masses, below the node floor (velocity 0 on every device),
and the ``seam_fold`` cases are those of the mixed-boundary unit.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.mpm.domain.test_mpm_periodic_transfer'))
