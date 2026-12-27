"""The simulator kernel cases of mpm_periodic_transfer, launched on the NeuronCore.

Known failure on trn2 (2026-12-27), so the operator stays 'simulator': in the first step of the 129-environment
'history' case, environment 17 recovers a z velocity of -0.68750006 where the reference and the NKI simulator give
-0.68749994 (x and y are 1 to 2 ulp off as well). Its particle starts 2 ulp above the periodic seam at z = -0.5, so
the advected position falls just below it: the chip wraps it to 0.49999988 with one more crossing (-3), the
reference keeps -0.49999988 with -2. Both name the same point of the periodic domain, but the position check
reads a whole period (ratio 349525) and the crossing counts differ. The second step agrees again (crossings -4,
positions within 7e-7). The other cases pass on the chip.
"""

from tests.mpm.domain.test_mpm_periodic_transfer import *  # noqa: F401,F403
from tests.support.chip_rerun_cases import trainium_module  # noqa: F401

CHIP_RERUN = True
