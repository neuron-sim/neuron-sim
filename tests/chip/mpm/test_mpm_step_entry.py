"""The subnormal-node-mass cases of mpm_step_entry, launched on the NeuronCore.

Light particles (2**-100 and 2**-60 kg) whose stencils reach nodes with subnormal masses, with and without fibers
and a boundary plane: a node at or below the smallest normal float32 is empty on every device
(``mpm_grid_update.static.held``), where the kernel used to multiply its momentum by a reciprocal that overflows.
Only the unit's subnormal cases are taken; its other simulator tests have no chip file yet.
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update({name: value for name, value in rerun('tests.mpm.core.test_mpm_step_entry').items()
                  if not name.startswith('test') or 'subnormal' in name})
